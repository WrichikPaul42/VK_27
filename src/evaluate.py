"""Evaluation, validation threshold selection, and 1,000-image bootstrap CIs for Track A."""
import argparse
import hashlib
import json
import platform
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import ultralytics
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DATA_YAML = ROOT / "dataset_clean" / "data.yaml"
REPORTS_DIR = ROOT / "reports"
SPLITS_DIR = ROOT / "splits"
AUDIT_JSON = REPORTS_DIR / "env_and_data_audit.json"
SPLIT_JSON = REPORTS_DIR / "leakage_and_splits.json"
RUNS_JSONL = REPORTS_DIR / "train_runs.jsonl"
VAL_THRESH_JSON = REPORTS_DIR / "val_thresholds.json"

IOU_THRESHOLDS = np.round(np.arange(0.50, 0.96, 0.05), 2)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def box_iou_matrix(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)
    area1 = np.maximum(0.0, boxes1[:, 2] - boxes1[:, 0]) * np.maximum(0.0, boxes1[:, 3] - boxes1[:, 1])
    area2 = np.maximum(0.0, boxes2[:, 2] - boxes2[:, 0]) * np.maximum(0.0, boxes2[:, 3] - boxes2[:, 1])
    lt = np.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = np.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = np.maximum(0.0, rb - lt)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2[None, :] - inter
    return inter / np.maximum(union, 1e-9)


def load_gt_boxes(img_path: Path, w: int, h: int):
    lbl_path = img_path.parent.parent / "labels" / f"{img_path.stem}.txt"
    if not lbl_path.exists():
        return np.zeros((0,), dtype=np.int32), np.zeros((0, 4), dtype=np.float32)
    cids, boxes = [], []
    for ln in lbl_path.read_text().splitlines():
        toks = ln.strip().split()
        if len(toks) != 5:
            continue
        cid = int(float(toks[0]))
        cx, cy, bw, bh = [float(x) for x in toks[1:]]
        cids.append(cid)
        boxes.append([(cx - bw / 2.0) * w, (cy - bh / 2.0) * h, (cx + bw / 2.0) * w, (cy + bh / 2.0) * h])
    if not cids:
        return np.zeros((0,), dtype=np.int32), np.zeros((0, 4), dtype=np.float32)
    return np.array(cids, dtype=np.int32), np.array(boxes, dtype=np.float32)


def match_predictions_single_image(pred_boxes, pred_confs, gt_boxes, iou_thresholds):
    n_p, n_t = len(pred_boxes), len(iou_thresholds)
    tp = np.zeros((n_p, n_t), dtype=bool)
    if n_p == 0 or len(gt_boxes) == 0:
        return tp
    order = np.argsort(-pred_confs)
    ious = box_iou_matrix(pred_boxes[order], gt_boxes)
    for ti, thr in enumerate(iou_thresholds):
        matched_gt = set()
        for pi in range(n_p):
            row = ious[pi]
            cand = np.where(row >= thr)[0]
            if len(cand) > 0:
                cand = cand[np.argsort(-row[cand])]
                for g_idx in cand.tolist():
                    if g_idx not in matched_gt:
                        matched_gt.add(g_idx)
                        tp[order[pi], ti] = True
                        break
    return tp


def compute_ap_101(tp_sorted: np.ndarray, n_gt: int) -> float:
    if n_gt == 0:
        return float("nan")
    if len(tp_sorted) == 0:
        return 0.0
    tp_cum = np.cumsum(tp_sorted, dtype=np.float64)
    fp_cum = np.cumsum(~tp_sorted, dtype=np.float64)
    rec = tp_cum / float(n_gt)
    prec = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([1.0], prec, [0.0]))
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    x = np.linspace(0.0, 1.0, 101)
    return float(np.trapezoid(np.interp(x, mrec, mpre), x))


def aggregate_metrics(img_records, indices, num_classes: int, conf_thr: float):
    ap50 = np.full(num_classes, np.nan, dtype=np.float64)
    ap50_95 = np.full(num_classes, np.nan, dtype=np.float64)
    prec = np.full(num_classes, np.nan, dtype=np.float64)
    rec = np.full(num_classes, np.nan, dtype=np.float64)
    f1 = np.full(num_classes, np.nan, dtype=np.float64)
    gt_counts = np.zeros(num_classes, dtype=np.int64)
    pred_counts = np.zeros(num_classes, dtype=np.int64)
    tp50_counts = np.zeros(num_classes, dtype=np.int64)

    for c in range(num_classes):
        confs_list, tp_list = [], []
        n_gt = 0
        for idx in indices:
            r = img_records[idx]
            n_gt += r["n_gt"][c]
            if len(r["pred_confs"][c]) > 0:
                confs_list.append(r["pred_confs"][c])
                tp_list.append(r["pred_tp"][c])
        gt_counts[c] = n_gt
        if confs_list:
            confs = np.concatenate(confs_list)
            tps = np.concatenate(tp_list, axis=0)
            order = np.argsort(-confs)
            confs_s, tps_s = confs[order], tps[order]
            if n_gt > 0:
                aps = [compute_ap_101(tps_s[:, ti], n_gt) for ti in range(len(IOU_THRESHOLDS))]
                ap50[c], ap50_95[c] = aps[0], float(np.mean(aps))
            keep = confs_s >= conf_thr
            n_pred, n_tp = int(np.sum(keep)), int(np.sum(tps_s[keep, 0]))
            pred_counts[c], tp50_counts[c] = n_pred, n_tp
            if n_gt > 0:
                p_val = n_tp / n_pred if n_pred > 0 else 0.0
                r_val = n_tp / n_gt
                prec[c], rec[c] = p_val, r_val
                f1[c] = (2.0 * p_val * r_val / (p_val + r_val)) if (p_val + r_val) > 0 else 0.0
        elif n_gt > 0:
            ap50[c] = ap50_95[c] = prec[c] = rec[c] = f1[c] = 0.0

    valid_mask = gt_counts > 0
    tot_gt, tot_pred, tot_tp = int(gt_counts.sum()), int(pred_counts.sum()), int(tp50_counts.sum())
    micro_p = tot_tp / tot_pred if tot_pred > 0 else 0.0
    micro_r = tot_tp / tot_gt if tot_gt > 0 else 0.0
    micro_f1 = (2.0 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0
    return {
        "mAP50": float(np.nanmean(ap50[valid_mask])) if np.any(valid_mask) else 0.0,
        "mAP50_95": float(np.nanmean(ap50_95[valid_mask])) if np.any(valid_mask) else 0.0,
        "macro_P": float(np.nanmean(prec[valid_mask])) if np.any(valid_mask) else 0.0,
        "macro_R": float(np.nanmean(rec[valid_mask])) if np.any(valid_mask) else 0.0,
        "macro_F1": float(np.nanmean(f1[valid_mask])) if np.any(valid_mask) else 0.0,
        "micro_P": micro_p, "micro_R": micro_r, "micro_F1": micro_f1,
        "per_class_ap50": ap50, "per_class_ap50_95": ap50_95,
        "per_class_P": prec, "per_class_R": rec, "per_class_F1": f1,
        "gt_counts": gt_counts, "pred_counts": pred_counts, "tp50_counts": tp50_counts,
    }


def build_confusion_matrix(raw_records, num_classes: int, conf_thr: float, iou_thr: float = 0.50) -> np.ndarray:
    bg = num_classes
    cm = np.zeros((num_classes + 1, num_classes + 1), dtype=np.int64)
    for r in raw_records:
        gt_cls, gt_boxes = r["gt_cls"], r["gt_boxes"]
        keep = r["pred_conf"] >= conf_thr
        p_cls, p_conf, p_boxes = r["pred_cls"][keep], r["pred_conf"][keep], r["pred_boxes"][keep]
        order = np.argsort(-p_conf)
        p_cls, p_boxes = p_cls[order], p_boxes[order]
        matched_gt = set()
        if len(p_boxes) > 0 and len(gt_boxes) > 0:
            ious = box_iou_matrix(p_boxes, gt_boxes)
            for pi in range(len(p_boxes)):
                row = ious[pi]
                cand = np.where(row >= iou_thr)[0]
                cand = cand[np.argsort(-row[cand])]
                hit = next((gi for gi in cand.tolist() if gi not in matched_gt), None)
                if hit is not None:
                    matched_gt.add(hit)
                    cm[gt_cls[hit], p_cls[pi]] += 1
                else:
                    cm[bg, p_cls[pi]] += 1
        else:
            for pc in p_cls.tolist():
                cm[bg, pc] += 1
        for gi in range(len(gt_cls)):
            if gi not in matched_gt:
                cm[gt_cls[gi], bg] += 1
    return cm


def save_confusion_matrix_plot(cm: np.ndarray, class_names: dict, out_png: Path, title: str):
    labels = [class_names[i] for i in sorted(class_names)] + ["Background"]
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j] > 0:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm_norm[i, j] > 0.5 else "black", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


def select_val_thresholds(img_records, num_classes: int):
    all_idx = np.arange(len(img_records))
    sweep = []
    for thr in np.round(np.arange(0.05, 0.86, 0.02), 2):
        m = aggregate_metrics(img_records, all_idx, num_classes, float(thr))
        sweep.append({
            "conf": float(thr), "macro_F1": m["macro_F1"],
            "micro_P": m["micro_P"], "micro_R": m["micro_R"], "micro_F1": m["micro_F1"],
        })
    valid_action = [s for s in sweep if 0.15 <= s["conf"] <= 0.75]
    best_action = max(valid_action, key=lambda s: (s["macro_F1"], s["micro_F1"]))
    conf_action = best_action["conf"]
    lower_cands = [s for s in sweep if 0.05 <= s["conf"] <= max(0.05, conf_action - 0.05) and s["micro_P"] >= 0.25]
    if lower_cands:
        best_unc = max(lower_cands, key=lambda s: (s["micro_R"], s["micro_F1"]))
        conf_uncertain = best_unc["conf"]
    else:
        conf_uncertain = round(max(0.08, conf_action * 0.5), 2)
        best_unc = min(sweep, key=lambda s: abs(s["conf"] - conf_uncertain))
    return {
        "conf_action": conf_action,
        "conf_uncertain": conf_uncertain,
        "val_at_conf_action": best_action,
        "val_at_conf_uncertain": best_unc,
        "selection_rule": {
            "conf_action": "Maximizes val macro-F1 at IoU=0.50 within [0.15, 0.75].",
            "conf_uncertain": "Maximizes val micro-recall below conf_action while keeping val micro-precision >= 0.25.",
        },
    }


def run_image_bootstrap(img_records, num_classes: int, conf_thr: float, n_boot: int = 1000, seed: int = 42):
    rng = np.random.default_rng(seed)
    n_imgs = len(img_records)
    keys = ["mAP50", "mAP50_95", "macro_P", "macro_R", "macro_F1", "micro_P", "micro_R", "micro_F1"]
    overall_samples = {k: np.zeros(n_boot, dtype=np.float64) for k in keys}
    cls_ap50 = np.full((n_boot, num_classes), np.nan, dtype=np.float64)
    cls_ap50_95 = np.full((n_boot, num_classes), np.nan, dtype=np.float64)
    cls_p = np.full((n_boot, num_classes), np.nan, dtype=np.float64)
    cls_r = np.full((n_boot, num_classes), np.nan, dtype=np.float64)
    for b in range(n_boot):
        sample_idx = rng.integers(0, n_imgs, size=n_imgs)
        m = aggregate_metrics(img_records, sample_idx, num_classes, conf_thr)
        for k in keys:
            overall_samples[k][b] = m[k]
        cls_ap50[b], cls_ap50_95[b], cls_p[b], cls_r[b] = (
            m["per_class_ap50"], m["per_class_ap50_95"], m["per_class_P"], m["per_class_R"]
        )

    def ci95(arr):
        valid = arr[~np.isnan(arr)]
        if len(valid) == 0:
            return [None, None]
        lo, hi = np.percentile(valid, [2.5, 97.5])
        return [round(float(lo), 4), round(float(hi), 4)]

    overall_ci = {k: ci95(overall_samples[k]) for k in keys}
    per_class_ci = {
        c: {
            "AP50_ci95": ci95(cls_ap50[:, c]),
            "AP50_95_ci95": ci95(cls_ap50_95[:, c]),
            "P_ci95": ci95(cls_p[:, c]),
            "R_ci95": ci95(cls_r[:, c]),
            "valid_bootstrap_draws": int(np.sum(~np.isnan(cls_ap50[:, c]))),
        }
        for c in range(num_classes)
    }
    return overall_ci, per_class_ci


def run_selection_summary():
    if not RUNS_JSONL.exists():
        print(f"No training runs logged yet at {RUNS_JSONL}. Run train.py first.")
        return
    rows = [json.loads(ln) for ln in RUNS_JSONL.read_text().splitlines() if ln.strip()]
    latest_by_key = {(r["preset"], r["model"], int(r["seed"])): r for r in rows}
    grouped = defaultdict(list)
    for (preset, model, seed), r in sorted(latest_by_key.items()):
        grouped[(preset, model)].append((seed, r))
    print("=== MODEL SELECTION SUMMARY (Metric: mean val mAP50-95 over seeds [42, 100, 2026]) ===")
    header = f"{'Preset':20s} | {'Model':12s} | {'Seeds':16s} | {'Mean val mAP50-95':>17s} | {'Std':>7s} | Best Seed Weights"
    print(header)
    print("-" * len(header))
    ranked = []
    for (preset, model), items in sorted(grouped.items()):
        seeds = [s for s, _ in items]
        vals = [r["val_metrics"].get("best_val_mAP50_95", float("nan")) for _, r in items]
        valid_vals = [v for v in vals if not np.isnan(v)]
        mean_v = float(np.mean(valid_vals)) if valid_vals else float("nan")
        std_v = float(np.std(valid_vals)) if len(valid_vals) > 1 else 0.0
        best_item = max(items, key=lambda x: x[1]["val_metrics"].get("best_val_mAP50_95", -1.0))
        ranked.append((len(seeds) >= 3, mean_v, preset, model, seeds, std_v, best_item[1].get("best_weights")))
        print(f"{preset:20s} | {Path(model).stem:12s} | {str(seeds):16s} | {mean_v:17.4f} | {std_v:7.4f} | {best_item[1].get('best_weights')}")
    full_3seed = [x for x in ranked if x[0] and not np.isnan(x[1])]
    if full_3seed:
        w = max(full_3seed, key=lambda x: x[1])
        print(f"\nPre-registered 3-seed winner: {w[2]} ({w[3]}) | mean val mAP50-95 = {w[1]:.4f} +/- {w[5]:.4f}")
        print(f"Best checkpoint for val threshold tuning: {w[6]}")
    else:
        print("\nNote: No preset has all 3 seeds [42, 100, 2026] logged yet. Complete Stage 2 before running --mode test.")


def verify_frozen_test_hash():
    expected = json.loads(SPLIT_JSON.read_text())["clean_dataset"]["frozen_test_sha256"]
    actual = hashlib.sha256((SPLITS_DIR / "frozen_test.csv").read_bytes()).hexdigest()
    if actual != expected:
        raise RuntimeError(f"Frozen test manifest SHA-256 mismatch! expected={expected}, actual={actual}")
    return actual


def collect_predictions(weights_path: Path, split_dir: Path, num_classes: int, imgsz: int, device: str, conf_floor: float = 0.01):
    images = sorted(p for p in split_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    model = YOLO(str(weights_path))
    img_records, raw_records = [], []
    for idx, img_path in enumerate(images):
        im = cv2.imread(str(img_path))
        h, w = im.shape[:2]
        gt_cls, gt_boxes = load_gt_boxes(img_path, w, h)
        res = model.predict(str(img_path), imgsz=imgsz, conf=conf_floor, iou=0.60, max_det=150, device=device, verbose=False)[0]
        if res.boxes is not None and len(res.boxes) > 0:
            p_boxes = res.boxes.xyxy.cpu().numpy().astype(np.float32)
            p_confs = res.boxes.conf.cpu().numpy().astype(np.float32)
            p_cls = res.boxes.cls.cpu().numpy().astype(np.int32)
        else:
            p_boxes = np.zeros((0, 4), dtype=np.float32)
            p_confs = np.zeros((0,), dtype=np.float32)
            p_cls = np.zeros((0,), dtype=np.int32)
        raw_records.append({"image": str(img_path), "gt_cls": gt_cls, "gt_boxes": gt_boxes, "pred_cls": p_cls, "pred_conf": p_confs, "pred_boxes": p_boxes})
        n_gt_arr = np.zeros(num_classes, dtype=np.int64)
        pred_confs_by_c, pred_tp_by_c = [], []
        for c in range(num_classes):
            gc_boxes = gt_boxes[gt_cls == c]
            pc_boxes, pc_confs = p_boxes[p_cls == c], p_confs[p_cls == c]
            n_gt_arr[c] = len(gc_boxes)
            pred_confs_by_c.append(pc_confs)
            pred_tp_by_c.append(match_predictions_single_image(pc_boxes, pc_confs, gc_boxes, IOU_THRESHOLDS))
        img_records.append({"image": str(img_path), "n_gt": n_gt_arr, "pred_confs": pred_confs_by_c, "pred_tp": pred_tp_by_c})
        if (idx + 1) % 100 == 0 or (idx + 1) == len(images):
            print(f"  Predicted {idx + 1}/{len(images)} images...", flush=True)
    return img_records, raw_records


def main():
    ap = argparse.ArgumentParser(description="Evaluate Track A detector with image-level bootstrap 95% CIs.")
    ap.add_argument("--mode", choices=["select", "val", "test"], required=True)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--allow-retest", action="store_true")
    args = ap.parse_args()

    if args.mode == "select":
        run_selection_summary()
        return
    if not args.weights:
        raise ValueError("--weights is required for --mode val or --mode test.")
    weights_path = Path(args.weights)
    out_json = REPORTS_DIR / f"eval_{args.mode}.json"
    if args.mode == "test" and out_json.exists() and not args.allow_retest:
        raise RuntimeError(f"{out_json} already exists! Test is evaluated ONCE at the end.")

    cfg = yaml.safe_load(DATA_YAML.read_text())
    class_names = {int(k): str(v) for k, v in sorted(cfg["names"].items(), key=lambda kv: int(kv[0]))}
    num_classes = len(class_names)

    frozen_sha = None
    if args.mode == "test":
        frozen_sha = verify_frozen_test_hash()
        val_thr_cfg = json.loads(VAL_THRESH_JSON.read_text())
        conf_action, conf_uncertain = float(val_thr_cfg["conf_action"]), float(val_thr_cfg["conf_uncertain"])

    split_dir = Path(cfg["path"]) / cfg[args.mode]
    img_records, raw_records = collect_predictions(weights_path, split_dir, num_classes, args.imgsz, args.device)
    if args.mode == "val":
        val_thr_cfg = select_val_thresholds(img_records, num_classes)
        val_thr_cfg["weights"], val_thr_cfg["imgsz"] = str(weights_path), args.imgsz
        VAL_THRESH_JSON.write_text(json.dumps(val_thr_cfg, indent=2))
        conf_action, conf_uncertain = float(val_thr_cfg["conf_action"]), float(val_thr_cfg["conf_uncertain"])

    point = aggregate_metrics(img_records, np.arange(len(img_records)), num_classes, conf_action)
    overall_ci, per_class_ci = run_image_bootstrap(img_records, num_classes, conf_action, n_boot=args.n_boot, seed=args.seed)
    cm = build_confusion_matrix(raw_records, num_classes, conf_action, iou_thr=0.50)
    cm_png = REPORTS_DIR / f"confusion_matrix_{args.mode}.png"
    save_confusion_matrix_plot(cm, class_names, cm_png, f"Confusion Matrix ({args.mode}, conf>={conf_action}, IoU>=0.50)")

    per_class_out = {}
    for c in sorted(class_names):
        cname = class_names[c]
        gt_n = int(point["gt_counts"][c])
        per_class_out[cname] = {
            "class_id": c,
            "gt_instances": gt_n,
            "pred_instances_at_conf_action": int(point["pred_counts"][c]),
            "tp50_at_conf_action": int(point["tp50_counts"][c]),
            "precision": None if np.isnan(point["per_class_P"][c]) else round(float(point["per_class_P"][c]), 4),
            "recall": None if np.isnan(point["per_class_R"][c]) else round(float(point["per_class_R"][c]), 4),
            "AP50": None if np.isnan(point["per_class_ap50"][c]) else round(float(point["per_class_ap50"][c]), 4),
            "AP50_95": None if np.isnan(point["per_class_ap50_95"][c]) else round(float(point["per_class_ap50_95"][c]), 4),
            "rare_class_warning": gt_n < 15,
            **per_class_ci[c],
        }

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "split": args.mode, "weights": str(weights_path), "imgsz": args.imgsz,
        "conf_action": conf_action, "conf_uncertain": conf_uncertain,
        "n_images": len(img_records), "n_bootstrap_resamples": args.n_boot,
        "bootstrap_unit": "images (not boxes)", "bootstrap_seed": args.seed,
        "frozen_test_sha256": frozen_sha,
        "overall": {k: {"point": round(float(point[k]), 4), "ci95": overall_ci[k]} for k in overall_ci},
        "per_class": per_class_out,
        "confusion_matrix_labels": [class_names[i] for i in sorted(class_names)] + ["Background"],
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_png": str(cm_png),
    }
    out_json.write_text(json.dumps(report, indent=2))
    print(f"Saved {args.mode} evaluation report to: {out_json} and plot to: {cm_png}")


if __name__ == "__main__":
    main()
