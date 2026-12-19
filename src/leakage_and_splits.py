import hashlib
import json
import os
import re
import shutil
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
AUDIT_JSON = ROOT / "reports" / "env_and_data_audit.json"
REPORTS_DIR = ROOT / "reports"
SPLITS_DIR = ROOT / "splits"
CLEAN_DS_DIR = ROOT / "dataset_clean"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
RF_PATTERN = re.compile(r"^(.*)\.rf\.[0-9a-fA-F]+$")
POPCNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
SEED = 42


def d4_transforms(gray64: np.ndarray):
    fl = np.fliplr(gray64)
    return [
        gray64, np.rot90(gray64, 1), np.rot90(gray64, 2), np.rot90(gray64, 3),
        fl, np.rot90(fl, 1), np.rot90(fl, 2), np.rot90(fl, 3),
    ]


def dhash64_bytes(gray64: np.ndarray) -> np.ndarray:
    small = cv2.resize(gray64, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).reshape(-1)
    return np.packbits(bits)


def border_black_ratio(gray64: np.ndarray) -> float:
    ring = np.concatenate([gray64[0, :], gray64[-1, :], gray64[:, 0], gray64[:, -1]])
    return float(np.mean(ring <= 5))


def parse_yolo_label(lbl_path: Path, num_classes: int):
    boxes = []
    poly_converted = 0
    dropped_invalid = 0
    if lbl_path is None or not lbl_path.exists():
        return boxes, poly_converted, dropped_invalid
    for ln in lbl_path.read_text().splitlines():
        ln = ln.strip()
        if not ln:
            continue
        toks = ln.split()
        if len(toks) < 5:
            dropped_invalid += 1
            continue
        try:
            cid = int(float(toks[0]))
            vals = [float(x) for x in toks[1:]]
        except ValueError:
            dropped_invalid += 1
            continue
        if cid < 0 or cid >= num_classes:
            dropped_invalid += 1
            continue
        if len(toks) == 5:
            cx, cy, w, h = vals
            x1 = max(0.0, min(1.0, cx - w / 2.0))
            y1 = max(0.0, min(1.0, cy - h / 2.0))
            x2 = max(0.0, min(1.0, cx + w / 2.0))
            y2 = max(0.0, min(1.0, cy + h / 2.0))
        else:
            xs = vals[0::2]
            ys = vals[1::2]
            if len(xs) < 3 or len(ys) < 3 or len(xs) != len(ys):
                dropped_invalid += 1
                continue
            x1 = max(0.0, min(1.0, min(xs)))
            y1 = max(0.0, min(1.0, min(ys)))
            x2 = max(0.0, min(1.0, max(xs)))
            y2 = max(0.0, min(1.0, max(ys)))
            poly_converted += 1
        nw, nh = x2 - x1, y2 - y1
        if nw <= 1e-4 or nh <= 1e-4:
            dropped_invalid += 1
            continue
        boxes.append((cid, x1 + nw / 2.0, y1 + nh / 2.0, nw, nh))
    return boxes, poly_converted, dropped_invalid


def collect_split_records(split_name: str, src_dir_str: str):
    if not src_dir_str:
        return []
    src = Path(src_dir_str)
    if not src.exists():
        return []
    lbl_map = {}
    lbl_dir = src.parent / "labels" if src.name == "images" and (src.parent / "labels").is_dir() else None
    if lbl_dir is not None:
        for dp, _, fns in os.walk(lbl_dir):
            dpp = Path(dp)
            for fn in fns:
                if fn.lower().endswith(".txt"):
                    lbl_map[os.path.splitext(fn)[0]] = dpp / fn
    recs = []
    for dp, _, fns in os.walk(src):
        dpp = Path(dp)
        for fn in sorted(fns):
            if os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                p = dpp / fn
                stem = p.stem
                m = RF_PATTERN.match(stem)
                recs.append({
                    "orig_split": split_name,
                    "img_path": p,
                    "lbl_path": lbl_map.get(stem),
                    "stem": stem,
                    "rf_base": m.group(1) if m else None,
                })
    return recs


def load_image_features(args):
    idx, rec, num_classes = args
    raw_bytes = rec["img_path"].read_bytes()
    md5 = hashlib.md5(raw_bytes).hexdigest()
    gray = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None
    g64 = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    d4_hashes = np.stack([dhash64_bytes(t) for t in d4_transforms(g64)], axis=0)
    boxes, poly_conv, bad_cnt = parse_yolo_label(rec["lbl_path"], num_classes)
    return {
        "idx": idx, "md5": md5, "g64": g64, "d4_hashes": d4_hashes,
        "border_black": border_black_ratio(g64), "boxes": boxes,
        "poly_conv": poly_conv, "bad_cnt": bad_cnt,
    }


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra

    def clusters(self):
        groups = defaultdict(list)
        for i in range(len(self.parent)):
            groups[self.find(i)].append(i)
        return list(groups.values())


def pixel_distance(a_u8: np.ndarray, b_u8: np.ndarray):
    a = a_u8.astype(np.float32)
    b = b_u8.astype(np.float32)
    raw_l1 = float(np.mean(np.abs(a - b)))
    sa, sb = float(a.std()), float(b.std())
    if sa >= 3.0 and sb >= 3.0:
        z_l1 = float(np.mean(np.abs((a - float(a.mean())) / (sa + 1e-6) - (b - float(b.mean())) / (sb + 1e-6))))
    else:
        z_l1 = 99.0
    return raw_l1, z_l1


def find_visual_pairs(g64_list, orig_hashes, all_d4_hashes, max_hamming: int, check_d4: bool, batch_size: int = 256):
    n = len(g64_list)
    pairs = []
    n_tf = 8 if check_d4 else 1
    for i0 in range(0, n, batch_size):
        i1 = min(n, i0 + batch_size)
        h_a = orig_hashes[i0:i1]
        best_dist = np.full((i1 - i0, n), 65, dtype=np.uint8)
        best_tf = np.zeros((i1 - i0, n), dtype=np.uint8)
        for tf in range(n_tf):
            h_b = all_d4_hashes[:, tf, :] if check_d4 else orig_hashes
            d = POPCNT[h_a[:, None, :] ^ h_b[None, :, :]].sum(axis=2, dtype=np.uint8)
            better = d < best_dist
            best_dist = np.where(better, d, best_dist)
            best_tf = np.where(better, tf, best_tf)
        rows, cols = np.where(best_dist <= max_hamming)
        for r, c in zip(rows.tolist(), cols.tolist()):
            gi = i0 + r
            if c > gi:
                pairs.append((gi, c, int(best_dist[r, c]), int(best_tf[r, c])))
    return pairs


def count_cross_split_clusters(clusters, splits):
    cross = {"train_val": 0, "train_test": 0, "val_test": 0, "any_cross_split_clusters": 0, "images_in_cross_split_clusters": 0}
    for cl in clusters:
        if len(cl) < 2:
            continue
        sp_set = {splits[i] for i in cl}
        if len(sp_set) > 1:
            cross["any_cross_split_clusters"] += 1
            cross["images_in_cross_split_clusters"] += len(cl)
            if "train" in sp_set and "val" in sp_set:
                cross["train_val"] += 1
            if "train" in sp_set and "test" in sp_set:
                cross["train_test"] += 1
            if "val" in sp_set and "test" in sp_set:
                cross["val_test"] += 1
    return cross


def choose_representative(cluster_idxs, records, feats):
    split_priority = {"val": 0, "test": 1, "train": 2}
    return min(
        cluster_idxs,
        key=lambda i: (
            split_priority[records[i]["orig_split"]],
            round(feats[i]["border_black"], 3),
            -len(feats[i]["boxes"]),
            records[i]["stem"],
        ),
    )


def link_or_copy(src: Path, dst: Path):
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.symlink(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    audit = json.loads(AUDIT_JSON.read_text())
    ds_info = audit["dataset"]
    class_names = {int(k): v for k, v in ds_info["class_names"].items()}
    num_classes = len(class_names)

    records = []
    for sp in ("train", "val", "test"):
        records.extend(collect_split_records(sp, ds_info["resolved_split_paths"].get(sp)))

    rf_matched = sum(1 for r in records if r["rf_base"] is not None)
    with ThreadPoolExecutor(max_workers=16) as ex:
        raw_feats = list(ex.map(load_image_features, [(i, r, num_classes) for i, r in enumerate(records)]))

    valid_pairs = [(r, f) for r, f in zip(records, raw_feats) if f is not None]
    records = [r for r, _ in valid_pairs]
    feats = [f for _, f in valid_pairs]
    n = len(records)
    orig_splits = [r["orig_split"] for r in records]

    md5_groups = defaultdict(list)
    for i, f in enumerate(feats):
        md5_groups[f["md5"]].append(i)
    md5_dup_clusters = [g for g in md5_groups.values() if len(g) > 1]
    md5_cross = count_cross_split_clusters(md5_dup_clusters, orig_splits)

    rf_groups = defaultdict(list)
    for i, r in enumerate(records):
        if r["rf_base"] is not None:
            rf_groups[r["rf_base"]].append(i)
    rf_multi_clusters = [g for g in rf_groups.values() if len(g) > 1]
    rf_cross = count_cross_split_clusters(rf_multi_clusters, orig_splits)

    g64_list = [f["g64"] for f in feats]
    all_d4_hashes = np.stack([f["d4_hashes"] for f in feats], axis=0)
    orig_hashes = all_d4_hashes[:, 0, :]
    cand_pairs = find_visual_pairs(g64_list, orig_hashes, all_d4_hashes, max_hamming=4, check_d4=True)

    uf_dedup = UnionFind(n)
    for grp in md5_dup_clusters:
        for j in grp[1:]:
            uf_dedup.union(grp[0], j)
    for grp in rf_multi_clusters:
        for j in grp[1:]:
            uf_dedup.union(grp[0], j)

    visual_verified_pairs = 0
    for i, j, dist, tf in cand_pairs:
        if uf_dedup.find(i) == uf_dedup.find(j):
            continue
        raw_l1, z_l1 = pixel_distance(g64_list[i], d4_transforms(g64_list[j])[tf])
        if raw_l1 <= 10.0 or z_l1 <= 0.25:
            uf_dedup.union(i, j)
            visual_verified_pairs += 1

    dedup_clusters = uf_dedup.clusters()
    dedup_cross = count_cross_split_clusters(dedup_clusters, orig_splits)
    kept_indices = sorted(choose_representative(cl, records, feats) for cl in dedup_clusters)
    cluster_id_by_kept = {choose_representative(cl, records, feats): cid for cid, cl in enumerate(dedup_clusters)}

    kept_g64 = [feats[i]["g64"] for i in kept_indices]
    kept_d4 = np.stack([feats[i]["d4_hashes"] for i in kept_indices], axis=0)
    kept_orig_h = kept_d4[:, 0, :]
    loose_cands = find_visual_pairs(kept_g64, kept_orig_h, kept_d4, max_hamming=7, check_d4=False)
    uf_group = UnionFind(len(kept_indices))
    for a, b, dist, _ in loose_cands:
        if uf_group.find(a) == uf_group.find(b):
            continue
        raw_l1, z_l1 = pixel_distance(kept_g64[a], kept_g64[b])
        if raw_l1 <= 18.0 or z_l1 <= 0.45:
            uf_group.union(a, b)

    group_clusters = uf_group.clusters()
    group_id_for_pos = {m: gid for gid, members in enumerate(group_clusters) for m in members}

    global_cls_counts = Counter()
    for orig_idx in kept_indices:
        for cid, *_ in feats[orig_idx]["boxes"]:
            global_cls_counts[cid] += 1

    rows = []
    for pos, orig_idx in enumerate(kept_indices):
        boxes = feats[orig_idx]["boxes"]
        strat_cls = min({b[0] for b in boxes}, key=lambda c: (global_cls_counts[c], c)) if boxes else -1
        rows.append({
            "pos": pos,
            "orig_idx": orig_idx,
            "orig_split": records[orig_idx]["orig_split"],
            "img_path": str(records[orig_idx]["img_path"]),
            "stem": records[orig_idx]["stem"],
            "rf_base": records[orig_idx]["rf_base"] or "",
            "md5": feats[orig_idx]["md5"],
            "dedup_cluster_id": cluster_id_by_kept[orig_idx],
            "group_id": group_id_for_pos[pos],
            "num_boxes": len(boxes),
            "poly_converted": feats[orig_idx]["poly_conv"],
            "strat_cls": strat_cls,
        })

    df = pd.DataFrame(rows)
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
    folds = np.zeros(len(df), dtype=int)
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(df, df["strat_cls"], df["group_id"])):
        folds[val_idx] = fold_idx

    fold_to_split = {0: "test", 1: "val", 2: "train", 3: "train", 4: "train", 5: "train", 6: "train"}
    df["new_split"] = [fold_to_split[f] for f in folds]

    tr_g = set(df[df["new_split"] == "train"]["group_id"])
    va_g = set(df[df["new_split"] == "val"]["group_id"])
    te_g = set(df[df["new_split"] == "test"]["group_id"])
    assert len(tr_g & va_g) == 0 and len(tr_g & te_g) == 0 and len(va_g & te_g) == 0

    if CLEAN_DS_DIR.exists():
        shutil.rmtree(CLEAN_DS_DIR)
    for sp in ("train", "val", "test"):
        (CLEAN_DS_DIR / sp / "images").mkdir(parents=True, exist_ok=True)
        (CLEAN_DS_DIR / sp / "labels").mkdir(parents=True, exist_ok=True)

    split_cls_inst = {sp: Counter() for sp in ("train", "val", "test")}
    split_cls_imgs = {sp: Counter() for sp in ("train", "val", "test")}
    total_polys_converted = 0
    clean_img_paths = []
    for row in df.itertuples(index=False):
        sp = row.new_split
        src_img = Path(row.img_path)
        unique_name = f"{row.orig_split}_{row.orig_idx:05d}{src_img.suffix.lower()}"
        dst_img = CLEAN_DS_DIR / sp / "images" / unique_name
        dst_lbl = CLEAN_DS_DIR / sp / "labels" / f"{Path(unique_name).stem}.txt"
        link_or_copy(src_img, dst_img)
        boxes = feats[row.orig_idx]["boxes"]
        total_polys_converted += int(row.poly_converted)
        lines = [f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for cid, cx, cy, w, h in boxes]
        dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""))
        seen_cids = set()
        for cid, *_ in boxes:
            split_cls_inst[sp][cid] += 1
            seen_cids.add(cid)
        for cid in seen_cids:
            split_cls_imgs[sp][cid] += 1
        clean_img_paths.append(str(dst_img))

    df["clean_img_path"] = clean_img_paths
    clean_yaml = {
        "path": str(CLEAN_DS_DIR),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": num_classes,
        "names": {cid: class_names[cid] for cid in sorted(class_names)},
    }
    clean_yaml_path = CLEAN_DS_DIR / "data.yaml"
    clean_yaml_path.write_text(yaml.safe_dump(clean_yaml, sort_keys=False))

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(SPLITS_DIR / "splits.csv", index=False)
    test_df = df[df["new_split"] == "test"].sort_values("clean_img_path")
    test_df.to_csv(SPLITS_DIR / "frozen_test.csv", index=False)
    test_sha256 = hashlib.sha256((SPLITS_DIR / "frozen_test.csv").read_bytes()).hexdigest()

    per_class_report = {}
    for cid in sorted(class_names):
        cname = class_names[cid]
        tr_i, tr_m = split_cls_inst["train"][cid], split_cls_imgs["train"][cid]
        va_i, va_m = split_cls_inst["val"][cid], split_cls_imgs["val"][cid]
        te_i, te_m = split_cls_inst["test"][cid], split_cls_imgs["test"][cid]
        per_class_report[cname] = {
            "class_id": cid,
            "train_instances": tr_i, "train_images": tr_m,
            "val_instances": va_i, "val_images": va_m,
            "test_instances": te_i, "test_images": te_m,
            "total_instances": tr_i + va_i + te_i, "total_images": tr_m + va_m + te_m,
            "rare_in_test": te_i < 15,
        }

    out_report = {
        "seed": SEED,
        "original_counts": {
            "total_images": n,
            "rf_pattern_matched": rf_matched,
            "md5_dup_clusters": len(md5_dup_clusters),
            "md5_cross_split": md5_cross,
            "rf_multi_clusters": len(rf_multi_clusters),
            "rf_cross_split": rf_cross,
            "additional_visual_merges": visual_verified_pairs,
            "combined_cross_split_leakage": dedup_cross,
        },
        "clean_dataset": {
            "data_yaml": str(clean_yaml_path),
            "kept_images": len(df),
            "removed_duplicates_or_augmented": n - len(df),
            "scene_groups": len(group_clusters),
            "polygons_converted_to_bbox": total_polys_converted,
            "split_image_counts": {sp: int((df["new_split"] == sp).sum()) for sp in ("train", "val", "test")},
            "split_group_counts": {sp: int(df[df["new_split"] == sp]["group_id"].nunique()) for sp in ("train", "val", "test")},
            "zero_group_overlap_verified": True,
            "frozen_test_csv": str(SPLITS_DIR / "frozen_test.csv"),
            "frozen_test_sha256": test_sha256,
            "per_class": per_class_report,
        },
    }
    (REPORTS_DIR / "leakage_and_splits.json").write_text(json.dumps(out_report, indent=2))
    print(f"Restored splits: {out_report['clean_dataset']['split_image_counts']} | SHA-256: {test_sha256}")


if __name__ == "__main__":
    main()
