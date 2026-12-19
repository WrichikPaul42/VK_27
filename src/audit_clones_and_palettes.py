"""Task 1a (Clone & Cross-Split Leakage Audit) and Task 1b (Palette Audit).

Rules enforced per PROTOCOL_ADDENDUM.md:
- Requires PROTOCOL_ADDENDUM.md to be committed before running.
- Task 1a reads test hashes/pixels strictly for duplicate hygiene (zero inference, zero metrics).
- If any train-to-test near-copy is found, executes pre-registered remediation (removes from test
  only, logs evidence, updates frozen_test.csv SHA-256, records old & new hashes in addendum).
- Task 1b inspects train and val ONLY (never test).
"""
import hashlib
import json
import os
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"
SPLITS_DIR = ROOT / "splits"
ADDENDUM_PATH = ROOT / "PROTOCOL_ADDENDUM.md"
AUDIT_JSON = REPORTS_DIR / "env_and_data_audit.json"
SPLIT_JSON = REPORTS_DIR / "leakage_and_splits.json"
PAIRS_DIR = REPORTS_DIR / "audit_clone_pairs"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
RF_PATTERN = re.compile(r"^(.*)\.rf\.[0-9a-fA-F]+$")
POPCNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def d4_transforms(gray64: np.ndarray):
    fl = np.fliplr(gray64)
    return [
        gray64,
        np.rot90(gray64, 1),
        np.rot90(gray64, 2),
        np.rot90(gray64, 3),
        fl,
        np.rot90(fl, 1),
        np.rot90(fl, 2),
        np.rot90(fl, 3),
    ]


def dhash64_bytes(gray64: np.ndarray) -> np.ndarray:
    small = cv2.resize(gray64, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).reshape(-1)
    return np.packbits(bits)


def pixel_distance(a_u8: np.ndarray, b_u8: np.ndarray):
    a = a_u8.astype(np.float32)
    b = b_u8.astype(np.float32)
    raw_l1 = float(np.mean(np.abs(a - b)))
    sa, sb = float(a.std()), float(b.std())
    if sa >= 3.0 and sb >= 3.0:
        za = (a - float(a.mean())) / (sa + 1e-6)
        zb = (b - float(b.mean())) / (sb + 1e-6)
        z_l1 = float(np.mean(np.abs(za - zb)))
    else:
        z_l1 = 99.0
    return raw_l1, z_l1


def extract_gray_and_d4(path_str: str):
    im = cv2.imread(path_str, cv2.IMREAD_GRAYSCALE)
    if im is None:
        return None
    g64 = cv2.resize(im, (64, 64), interpolation=cv2.INTER_AREA)
    d4_h = np.stack([dhash64_bytes(t) for t in d4_transforms(g64)], axis=0)
    return g64, d4_h


def collect_all_original_images(audit_data: dict):
    all_recs = []
    for sp in ("train", "val", "test"):
        src_str = audit_data["dataset"]["resolved_split_paths"].get(sp)
        if not src_str:
            continue
        src = Path(src_str)
        if not src.exists():
            continue
        for dp, _, fns in os.walk(src):
            dpp = Path(dp)
            for fn in sorted(fns):
                if os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                    p = dpp / fn
                    m = RF_PATTERN.match(p.stem)
                    all_recs.append({
                        "orig_split": sp,
                        "img_path": str(p),
                        "stem": p.stem,
                        "rf_base": m.group(1) if m else "",
                    })
    return all_recs


def cross_split_near_dup_scan(g64_a, orig_h_a, d4_h_b, g64_b, max_hamming: int = 6, batch_size: int = 256):
    na, nb = len(g64_a), len(g64_b)
    hits = []
    for i0 in range(0, na, batch_size):
        i1 = min(na, i0 + batch_size)
        ha = orig_h_a[i0:i1]
        best_dist = np.full((i1 - i0, nb), 65, dtype=np.uint8)
        best_tf = np.zeros((i1 - i0, nb), dtype=np.uint8)
        for tf in range(8):
            hb = d4_h_b[:, tf, :]
            d = POPCNT[ha[:, None, :] ^ hb[None, :, :]].sum(axis=2, dtype=np.uint8)
            better = d < best_dist
            best_dist = np.where(better, d, best_dist)
            best_tf = np.where(better, tf, best_tf)
        rows, cols = np.where(best_dist <= max_hamming)
        for r, c in zip(rows.tolist(), cols.tolist()):
            ai = i0 + r
            dist = int(best_dist[r, c])
            tf = int(best_tf[r, c])
            b_tf = d4_transforms(g64_b[c])[tf]
            raw_l1, z_l1 = pixel_distance(g64_a[ai], b_tf)
            hits.append((ai, c, dist, tf, raw_l1, z_l1))
    return hits


def save_pair_image(kept_path: str, removed_path: str, meta_text: str, out_png: Path):
    im_a = cv2.imread(kept_path)
    im_b = cv2.imread(removed_path)
    if im_a is None or im_b is None:
        return False
    im_a = cv2.cvtColor(cv2.resize(im_a, (320, 320)), cv2.COLOR_BGR2RGB)
    im_b = cv2.cvtColor(cv2.resize(im_b, (320, 320)), cv2.COLOR_BGR2RGB)
    diff = np.abs(im_a.astype(np.int16) - im_b.astype(np.int16)).astype(np.uint8)

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6))
    axes[0].imshow(im_a)
    axes[0].set_title("Kept Representative", fontsize=9)
    axes[1].imshow(im_b)
    axes[1].set_title("Removed Clone", fontsize=9)
    axes[2].imshow(diff)
    axes[2].set_title("Pixel Abs Diff (Unaligned)", fontsize=9)
    for ax in axes:
        ax.axis("off")
    fig.suptitle(meta_text, fontsize=8.5)
    plt.tight_layout()
    plt.savefig(out_png, dpi=120)
    plt.close(fig)
    return True


def classify_image_palette(path_str: str):
    bgr = cv2.imread(path_str, cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    spread = rgb.max(axis=2).astype(np.float32) - rgb.min(axis=2).astype(np.float32)
    mean_spread = float(spread.mean())
    p95_spread = float(np.percentile(spread, 95))

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1].astype(np.float32) / 255.0
    v = hsv[:, :, 2].astype(np.float32) / 255.0

    sat_mask = (s >= 0.20) & (v >= 0.15)
    sat_frac = float(sat_mask.mean())

    if mean_spread < 5.0 and p95_spread < 15.0:
        category = "grayscale"
        green_cyan_frac = 0.0
        warm_purple_frac = 0.0
    else:
        h_sat = h[sat_mask] if np.any(sat_mask) else h.reshape(-1)
        green_cyan_frac = float(np.mean((h_sat >= 35) & (h_sat <= 95)))
        blue_frac = float(np.mean((h_sat > 95) & (h_sat <= 130)))
        warm_purple_frac = float(np.mean((h_sat < 35) | (h_sat > 130)))
        if green_cyan_frac >= 0.10:
            category = "rainbow_or_jet"
        elif warm_purple_frac >= 0.55 or (warm_purple_frac + blue_frac >= 0.85):
            category = "ironbow_or_warm"
        else:
            category = "other_pseudocolor"

    return {
        "path": path_str,
        "category": category,
        "mean_rgb_spread": round(mean_spread, 2),
        "p95_rgb_spread": round(p95_spread, 2),
        "sat_frac": round(sat_frac, 4),
        "mean_val": round(float(v.mean()), 4),
        "std_val": round(float(v.std()), 4),
        "green_cyan_frac": round(green_cyan_frac, 4),
        "warm_purple_frac": round(warm_purple_frac, 4),
    }


def save_palette_montage(val_palette_rows: list, out_png: Path):
    by_cat = defaultdict(list)
    for r in val_palette_rows:
        by_cat[r["category"]].append(r)

    cats = sorted(by_cat.keys(), key=lambda c: -len(by_cat[c]))
    n_rows, n_cols = len(cats), 4
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 3.0 * max(n_rows, 1)))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for ri, cat in enumerate(cats):
        samples = by_cat[cat][:n_cols]
        for ci in range(n_cols):
            ax = axes[ri, ci]
            if ci < len(samples):
                im = cv2.cvtColor(cv2.imread(samples[ci]["path"]), cv2.COLOR_BGR2RGB)
                ax.imshow(cv2.resize(im, (256, 256)))
                ax.set_title(
                    f"{cat}\nspread={samples[ci]['mean_rgb_spread']:.1f}, gc={samples[ci]['green_cyan_frac']:.2f}",
                    fontsize=8,
                )
            ax.axis("off")
    plt.suptitle("Task 1b Palette Audit Samples (val split only)", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_png, dpi=120)
    plt.close(fig)


def main():
    if not ADDENDUM_PATH.exists():
        raise FileNotFoundError(
            f"Missing {ADDENDUM_PATH}. Commit Item 1 (PROTOCOL_ADDENDUM.md) before running audits."
        )
    t0 = time.time()
    audit_data = json.loads(AUDIT_JSON.read_text())
    split_meta = json.loads(SPLIT_JSON.read_text())
    splits_df = pd.read_csv(SPLITS_DIR / "splits.csv")

    print("=== TASK 1a: CLONE & CROSS-SPLIT LEAKAGE AUDIT ===", flush=True)
    all_orig = collect_all_original_images(audit_data)
    kept_set = set(splits_df["img_path"].tolist())
    kept_by_rf = {
        row.rf_base: row.img_path
        for row in splits_df.itertuples(index=False)
        if isinstance(row.rf_base, str) and row.rf_base
    }

    removed_recs = [r for r in all_orig if r["img_path"] not in kept_set]
    print(f"Original images: {len(all_orig)} | Kept: {len(kept_set)} | Removed: {len(removed_recs)}", flush=True)

    rf_matched_pairs, non_rf_removed = [], []
    for r in removed_recs:
        if r["rf_base"] and r["rf_base"] in kept_by_rf:
            rf_matched_pairs.append((kept_by_rf[r["rf_base"]], r["img_path"], r["rf_base"]))
        else:
            non_rf_removed.append(r)

    print(f"Removed clones sharing exact Roboflow base stem with a kept image: {len(rf_matched_pairs)}", flush=True)
    print(f"Removed clones without exact rf_base match (checking visually):    {len(non_rf_removed)}", flush=True)

    kept_paths = splits_df["img_path"].tolist()
    with ThreadPoolExecutor(max_workers=16) as ex:
        kept_feats = list(ex.map(extract_gray_and_d4, kept_paths))
    kept_g64 = [f[0] for f in kept_feats]
    kept_d4 = np.stack([f[1] for f in kept_feats], axis=0)
    kept_orig_h = kept_d4[:, 0, :]

    visual_matched_pairs, unmatched_removed = [], []
    if non_rf_removed:
        with ThreadPoolExecutor(max_workers=16) as ex:
            rem_feats = list(ex.map(extract_gray_and_d4, [r["img_path"] for r in non_rf_removed]))
        rem_g64 = [f[0] for f in rem_feats]
        rem_orig_h = np.stack([f[1][0] for f in rem_feats], axis=0)
        hits = cross_split_near_dup_scan(rem_g64, rem_orig_h, kept_d4, kept_g64, max_hamming=6)
        best_by_rem = {}
        for ri, ki, dist, tf, raw_l1, z_l1 in hits:
            prev = best_by_rem.get(ri)
            if prev is None or (dist, raw_l1) < (prev[1], prev[3]):
                best_by_rem[ri] = (ki, dist, tf, raw_l1, z_l1)
        for ri, r in enumerate(non_rf_removed):
            if ri in best_by_rem:
                ki, dist, tf, raw_l1, z_l1 = best_by_rem[ri]
                visual_matched_pairs.append((kept_paths[ki], r["img_path"], dist, raw_l1, z_l1))
            else:
                unmatched_removed.append(r["img_path"])

    print(
        f"Non-rf_base removed matched visually: {len(visual_matched_pairs)} | Unmatched: {len(unmatched_removed)}",
        flush=True,
    )

    PAIRS_DIR.mkdir(parents=True, exist_ok=True)
    selected_examples = []
    n_vis = min(3, len(visual_matched_pairs))
    n_rf = 10 - n_vis
    if rf_matched_pairs and n_rf > 0:
        for idx in np.linspace(0, len(rf_matched_pairs) - 1, n_rf, dtype=int):
            kp, rp, rfb = rf_matched_pairs[int(idx)]
            fk, fr = extract_gray_and_d4(kp), extract_gray_and_d4(rp)
            dists = [int(POPCNT[fk[1][0] ^ fr[1][tf]].sum()) for tf in range(8)]
            btf = int(np.argmin(dists))
            rl1, zl1 = pixel_distance(fk[0], d4_transforms(fr[0])[btf])
            selected_examples.append(("rf_base_clone", kp, rp, dists[btf], rl1, zl1))
    for kp, rp, dist, rl1, zl1 in visual_matched_pairs[:n_vis]:
        selected_examples.append(("visual_merge", kp, rp, dist, rl1, zl1))

    saved_pair_files = []
    for idx, (kind, kp, rp, dist, rl1, zl1) in enumerate(selected_examples[:10], 1):
        out_png = PAIRS_DIR / f"clone_pair_{idx:02d}_{kind}.png"
        title = f"[{kind}] D4_dHash={dist}, raw_L1={rl1:.1f}, z_L1={zl1:.2f} | {Path(kp).name} vs {Path(rp).name}"
        if save_pair_image(kp, rp, title, out_png):
            saved_pair_files.append(str(out_png))
    print(f"Saved {len(saved_pair_files)} duplicate verification pair PNGs to {PAIRS_DIR}", flush=True)

    split_indices = {sp: splits_df.index[splits_df["new_split"] == sp].tolist() for sp in ("train", "val", "test")}

    def audit_pair_splits(sp_a: str, sp_b: str):
        idx_a, idx_b = split_indices[sp_a], split_indices[sp_b]
        ga, ha = [kept_g64[i] for i in idx_a], kept_orig_h[idx_a]
        gb, d4b = [kept_g64[i] for i in idx_b], kept_d4[idx_b]
        raw_hits = cross_split_near_dup_scan(ga, ha, d4b, gb, max_hamming=6)

        rf_b_set = {
            splits_df.at[i, "rf_base"]
            for i in idx_b
            if isinstance(splits_df.at[i, "rf_base"], str) and splits_df.at[i, "rf_base"]
        }
        rf_leaks = [
            splits_df.at[i, "clean_img_path"]
            for i in idx_a
            if isinstance(splits_df.at[i, "rf_base"], str) and splits_df.at[i, "rf_base"] in rf_b_set
        ]

        strict_leaks, borderline_hits = [], []
        for ai, bi, dist, tf, rl1, zl1 in raw_hits:
            row_a, row_b = splits_df.iloc[idx_a[ai]], splits_df.iloc[idx_b[bi]]
            rec = {
                f"{sp_a}_clean": row_a["clean_img_path"],
                f"{sp_b}_clean": row_b["clean_img_path"],
                f"{sp_a}_orig": row_a["img_path"],
                f"{sp_b}_orig": row_b["img_path"],
                "d4_hamming": dist,
                "raw_l1": round(rl1, 2),
                "z_l1": round(zl1, 3),
            }
            if dist <= 4 and (rl1 <= 10.0 or zl1 <= 0.25):
                strict_leaks.append(rec)
            elif dist <= 6 and (rl1 <= 12.0 or zl1 <= 0.30):
                borderline_hits.append(rec)
        return {
            "rf_base_overlap_count": len(rf_leaks),
            "rf_base_leaks": rf_leaks,
            "strict_near_copy_count": len(strict_leaks),
            "borderline_similar_count": len(borderline_hits),
            "strict_leaks": strict_leaks,
            "borderline_hits": borderline_hits[:20],
        }

    val_vs_train = audit_pair_splits("val", "train")
    test_vs_train = audit_pair_splits("test", "train")
    test_vs_val = audit_pair_splits("test", "val")

    print("\n--- Clean Split Cross-Leakage Verification ---")
    for label, res in [("val vs train", val_vs_train), ("test vs train", test_vs_train), ("test vs val", test_vs_val)]:
        print(
            f"  {label:14s}: rf_base_overlap={res['rf_base_overlap_count']} | "
            f"strict_near_copies={res['strict_near_copy_count']} | "
            f"borderline_similar={res['borderline_similar_count']}"
        )

    frozen_csv = SPLITS_DIR / "frozen_test.csv"
    old_test_sha = split_meta["clean_dataset"]["frozen_test_sha256"]
    curr_test_sha = hashlib.sha256(frozen_csv.read_bytes()).hexdigest()
    remediation_applied = False
    removed_test_files = []
    new_test_sha = curr_test_sha

    if test_vs_train["strict_near_copy_count"] > 0 or test_vs_train["rf_base_overlap_count"] > 0:
        leak_clean_paths = set(test_vs_train["rf_base_leaks"]) | {x["test_clean"] for x in test_vs_train["strict_leaks"]}
        test_df = pd.read_csv(frozen_csv)
        mask_drop = test_df["clean_img_path"].isin(leak_clean_paths)
        removed_test_files = test_df.loc[mask_drop, "clean_img_path"].tolist()
        for cp in removed_test_files:
            p = Path(cp)
            lbl = p.parent.parent / "labels" / f"{p.stem}.txt"
            if p.exists() or p.is_symlink():
                p.unlink()
            if lbl.exists():
                lbl.unlink()
        test_df = test_df.loc[~mask_drop].reset_index(drop=True)
        test_df.to_csv(frozen_csv, index=False)
        new_test_sha = hashlib.sha256(frozen_csv.read_bytes()).hexdigest()
        remediation_applied = True
        with open(ADDENDUM_PATH, "a") as f:
            f.write(
                f"\n- **Task 1a Remediation Executed:** Removed {len(removed_test_files)} leaking test images. "
                f"Old SHA-256: `{old_test_sha}` -> New SHA-256: `{new_test_sha}`.\n"
            )
        print(f"REMEDIATION EXECUTED: Removed {len(removed_test_files)} test leaks. New SHA-256: {new_test_sha}")
    else:
        assert curr_test_sha == old_test_sha, f"frozen_test.csv hash mismatch: {curr_test_sha} != {old_test_sha}"
        print(f"Zero train-to-test near-copy leakage confirmed. frozen_test.csv untouched (SHA-256: {curr_test_sha}).")

    print("\n=== TASK 1b: PALETTE AUDIT (train + val ONLY; test excluded) ===", flush=True)
    tv_df = splits_df[splits_df["new_split"].isin(["train", "val"])].reset_index(drop=True)
    with ThreadPoolExecutor(max_workers=16) as ex:
        pal_rows = [r for r in ex.map(classify_image_palette, tv_df["clean_img_path"].tolist()) if r is not None]

    path_to_sp = dict(zip(tv_df["clean_img_path"], tv_df["new_split"]))
    for r in pal_rows:
        r["split"] = path_to_sp[r["path"]]

    counts_all = Counter(r["category"] for r in pal_rows)
    counts_val = Counter(r["category"] for r in pal_rows if r["split"] == "val")
    n_tv, n_val = len(pal_rows), sum(counts_val.values())

    print(f"Inspected {n_tv} images ({n_tv - n_val} train, {n_val} val):")
    palette_summary = {}
    for cat in ("grayscale", "ironbow_or_warm", "rainbow_or_jet", "other_pseudocolor"):
        c_all, c_v = counts_all.get(cat, 0), counts_val.get(cat, 0)
        pct_all, pct_v = 100.0 * c_all / max(n_tv, 1), 100.0 * c_v / max(n_val, 1)
        print(f"  {cat:20s}: {c_all:4d}/{n_tv} ({pct_all:5.1f}%) | val: {c_v:3d}/{n_val} ({pct_v:5.1f}%)")
        palette_summary[cat] = {
            "train_plus_val_count": c_all,
            "train_plus_val_pct": round(pct_all, 2),
            "val_count": c_v,
            "val_pct": round(pct_v, 2),
        }

    spreads = np.array([r["mean_rgb_spread"] for r in pal_rows])
    vals_mean = np.array([r["mean_val"] for r in pal_rows])
    vals_std = np.array([r["std_val"] for r in pal_rows])
    print(
        f"Mean RGB channel spread: median={np.median(spreads):.1f}, p90={np.percentile(spreads, 90):.1f} | "
        f"Brightness V mean={vals_mean.mean():.3f} (std={vals_std.mean():.3f})"
    )

    val_pal_rows = [r for r in pal_rows if r["split"] == "val"]
    montage_png = REPORTS_DIR / "audit_palette_samples_val.png"
    save_palette_montage(val_pal_rows, montage_png)
    print(f"Saved val palette sample montage to: {montage_png}")

    clone_report = {
        "total_original_images": len(all_orig),
        "kept_images": len(kept_set),
        "removed_images": len(removed_recs),
        "removed_matched_by_rf_base": len(rf_matched_pairs),
        "removed_matched_visually_d4_dhash": len(visual_matched_pairs),
        "removed_unmatched": len(unmatched_removed),
        "saved_pair_grids": saved_pair_files,
        "cross_split_clean_audit": {
            "val_vs_train": val_vs_train,
            "test_vs_train": test_vs_train,
            "test_vs_val": test_vs_val,
        },
        "test_remediation_applied": remediation_applied,
        "removed_test_files": removed_test_files,
        "old_frozen_test_sha256": old_test_sha,
        "new_frozen_test_sha256": new_test_sha,
    }
    (REPORTS_DIR / "audit_clones.json").write_text(json.dumps(clone_report, indent=2))

    out_report = {
        "elapsed_sec": round(time.time() - t0, 1),
        "task_1a_clone_audit": clone_report,
        "task_1b_palette_audit": {
            "splits_inspected": ["train", "val"],
            "test_excluded": True,
            "total_inspected": n_tv,
            "palette_breakdown": palette_summary,
            "rgb_spread_median": round(float(np.median(spreads)), 2),
            "rgb_spread_p90": round(float(np.percentile(spreads, 90)), 2),
            "brightness_v_mean": round(float(vals_mean.mean()), 4),
            "brightness_v_std_mean": round(float(vals_std.mean()), 4),
            "val_montage_png": str(montage_png),
        },
    }
    out_json = REPORTS_DIR / "audit_clones_and_palettes.json"
    out_json.write_text(json.dumps(out_report, indent=2))
    print(f"\nSaved Task 1a + 1b audit reports to: {out_json} and {REPORTS_DIR / 'audit_clones.json'}")


if __name__ == "__main__":
    main()
