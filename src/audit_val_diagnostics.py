"""Task 1c (Failure Gallery), Task 1d (False-Alarm Test), and Task 1e (Scale Proxy Test).

STRICT RULE: Uses val split ONLY (and optional external RGB images for 1d-iii).
NEVER reads or evaluates test/images.
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evaluate import (  # noqa: E402
    IOU_THRESHOLDS,
    aggregate_metrics,
    box_iou_matrix,
    load_gt_boxes,
    match_predictions_single_image,
)

DATA_YAML = ROOT / "dataset_clean" / "data.yaml"
REPORTS_DIR = ROOT / "reports"
VAL_THRESH_JSON = REPORTS_DIR / "val_thresholds.json"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def load_val_dataset():
    cfg = yaml.safe_load(DATA_YAML.read_text())
    class_names = {int(k): str(v) for k, v in sorted(cfg["names"].items(), key=lambda kv: int(kv[0]))}
    val_dir = Path(cfg["path"]) / cfg["val"]
    val_imgs = sorted(p for p in val_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    return val_imgs, class_names


def load_thresholds(conf_action_arg, conf_uncertain_arg):
    source = "cli_or_default"
    conf_action = 0.25 if conf_action_arg is None else float(conf_action_arg)
    conf_uncertain = 0.10 if conf_uncertain_arg is None else float(conf_uncertain_arg)
    if conf_action_arg is None and VAL_THRESH_JSON.exists():
        d = json.loads(VAL_THRESH_JSON.read_text())
        conf_action = float(d["conf_action"])
        conf_uncertain = float(d["conf_uncertain"])
        source = str(VAL_THRESH_JSON)
    return conf_action, conf_uncertain, source


def predict_array(model: YOLO, bgr_img: np.ndarray, imgsz: int, device: str, conf_floor: float = 0.01):
    res = model.predict(bgr_img, imgsz=imgsz, conf=conf_floor, iou=0.60, max_det=150, device=device, verbose=False)[0]
    if res.boxes is not None and len(res.boxes) > 0:
        return (
            res.boxes.xyxy.cpu().numpy().astype(np.float32),
            res.boxes.conf.cpu().numpy().astype(np.float32),
            res.boxes.cls.cpu().numpy().astype(np.int32),
        )
    return (
        np.zeros((0, 4), dtype=np.float32),
        np.zeros((0,), dtype=np.float32),
        np.zeros((0,), dtype=np.int32),
    )


def draw_gt_and_preds(bgr_img, gt_cls, gt_boxes, p_cls, p_conf, p_boxes, class_names, conf_thr):
    vis = bgr_img.copy()
    for cid, (x1, y1, x2, y2) in zip(gt_cls.tolist(), gt_boxes.tolist()):
        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 220, 0), 2)
        cv2.putText(vis, f"GT:{class_names[cid][:10]}", (int(x1), max(12, int(y1) - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 220, 0), 1)
    keep = p_conf >= conf_thr
    for cid, cf, (x1, y1, x2, y2) in zip(p_cls[keep].tolist(), p_conf[keep].tolist(), p_boxes[keep].tolist()):
        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 60, 255), 2)
        cv2.putText(vis, f"P:{class_names[cid][:10]} {cf:.2f}", (int(x1), min(vis.shape[0] - 4, int(y2) + 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 60, 255), 1)
    return vis


def analyze_image_errors(gt_cls, gt_boxes, p_cls, p_conf, p_boxes, conf_thr: float, iou_thr: float = 0.50):
    keep = p_conf >= conf_thr
    pc, pf, pb = p_cls[keep], p_conf[keep], p_boxes[keep]
    order = np.argsort(-pf)
    pc, pf, pb = pc[order], pf[order], pb[order]

    matched_gt = set()
    fps, wrong_cls, tps = [], [], []
    if len(pb) > 0 and len(gt_boxes) > 0:
        ious = box_iou_matrix(pb, gt_boxes)
        for pi in range(len(pb)):
            row = ious[pi]
            cand = np.where(row >= iou_thr)[0]
            cand = cand[np.argsort(-row[cand])]
            hit = next((gi for gi in cand.tolist() if gi not in matched_gt), None)
            if hit is not None:
                matched_gt.add(hit)
                if pc[pi] == gt_cls[hit]:
                    tps.append((int(pc[pi]), float(pf[pi]), pb[pi]))
                else:
                    wrong_cls.append((int(gt_cls[hit]), int(pc[pi]), float(pf[pi]), pb[pi]))
            else:
                fps.append((int(pc[pi]), float(pf[pi]), pb[pi]))
    else:
        for pi in range(len(pb)):
            fps.append((int(pc[pi]), float(pf[pi]), pb[pi]))

    fns = [(int(gt_cls[gi]), gt_boxes[gi]) for gi in range(len(gt_cls)) if gi not in matched_gt]
    return tps, fps, fns, wrong_cls


def run_task_1c_failure_gallery(model, val_imgs, class_names, imgsz, device, conf_action):
    print("\n=== TASK 1c: FAILURE GALLERY (val split only) ===", flush=True)
    out_dir = REPORTS_DIR / "audit_1c_failure_gallery"
    out_dir.mkdir(parents=True, exist_ok=True)

    per_img_summary = []
    fp_cls_cnt, fn_cls_cnt, wc_pair_cnt = Counter(), Counter(), Counter()
    edge_fp_cnt, total_fp_cnt = 0, 0
    val_cache = []

    for img_path in val_imgs:
        im = cv2.imread(str(img_path))
        h, w = im.shape[:2]
        gt_cls, gt_boxes = load_gt_boxes(img_path, w, h)
        p_boxes, p_conf, p_cls = predict_array(model, im, imgsz, device, conf_floor=0.01)
        tps, fps, fns, wrong_cls = analyze_image_errors(gt_cls, gt_boxes, p_cls, p_conf, p_boxes, conf_action)

        for cid, cf, box in fps:
            fp_cls_cnt[class_names[cid]] += 1
            total_fp_cnt += 1
            if box[0] < 20 or box[1] < 20 or box[2] > (w - 20) or box[3] > (h - 20):
                edge_fp_cnt += 1
        for cid, _ in fns:
            fn_cls_cnt[class_names[cid]] += 1
        for true_c, pred_c, _, _ in wrong_cls:
            wc_pair_cnt[f"{class_names[true_c]} -> {class_names[pred_c]}"] += 1

        err_score = len(fps) + len(fns) + 1.5 * len(wrong_cls)
        per_img_summary.append({
            "image": str(img_path),
            "n_gt": len(gt_cls),
            "n_tp": len(tps),
            "n_fp": len(fps),
            "n_fn": len(fns),
            "n_wrong_cls": len(wrong_cls),
            "error_score": err_score,
            "max_fp_conf": max((x[1] for x in fps), default=0.0),
        })
        val_cache.append((img_path, im, gt_cls, gt_boxes, p_cls, p_conf, p_boxes, len(fps), len(fns), len(wrong_cls), err_score))

    # Render 30 worst val images individually
    ranked = sorted(val_cache, key=lambda x: (-x[10], -x[7], -x[8]))
    saved_30 = []
    for rank_i, item in enumerate(ranked[:30], 1):
        img_path, im, gt_cls, gt_boxes, p_cls, p_conf, p_boxes, n_fp, n_fn, n_wc, _ = item
        vis = draw_gt_and_preds(im, gt_cls, gt_boxes, p_cls, p_conf, p_boxes, class_names, conf_action)
        out_p = out_dir / f"val_err_{rank_i:02d}_{img_path.stem}_fp{n_fp}_fn{n_fn}_wc{n_wc}.jpg"
        cv2.imwrite(str(out_p), vis)
        saved_30.append(str(out_p))

    # Render 3x4 grid of the 12 biggest mistakes
    grid_png = REPORTS_DIR / "audit_1c_top12_mistakes_grid.png"
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    for ax, item in zip(axes.flat, ranked[:12]):
        img_path, im, gt_cls, gt_boxes, p_cls, p_conf, p_boxes, n_fp, n_fn, n_wc, _ = item
        vis = draw_gt_and_preds(im, gt_cls, gt_boxes, p_cls, p_conf, p_boxes, class_names, conf_action)
        ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{img_path.stem}\nFP={n_fp} FN={n_fn} WrongCls={n_wc}", fontsize=8.5)
        ax.axis("off")
    plt.suptitle(f"Task 1c: Top 12 Val Mistakes (Green=GT, Red=Pred >= {conf_action})", fontsize=12)
    plt.tight_layout()
    plt.savefig(grid_png, dpi=130)
    plt.close(fig)

    print(f"Saved 30 annotated val error images to: {out_dir}")
    print(f"Saved top-12 mistakes grid to: {grid_png}")
    print(f"Total FPs: {total_fp_cnt} (near 20px image border: {edge_fp_cnt}) | Top FP classes: {fp_cls_cnt.most_common(5)}")
    print(f"Top Missed (FN) classes: {fn_cls_cnt.most_common(5)}")
    print(f"Top Wrong-Class pairs:   {wc_pair_cnt.most_common(5)}")

    return {
        "rendered_30_dir": str(out_dir),
        "top12_grid_png": str(grid_png),
        "total_fp": total_fp_cnt,
        "border_20px_fp": edge_fp_cnt,
        "fp_by_class": dict(fp_cls_cnt),
        "fn_by_class": dict(fn_cls_cnt),
        "wrong_class_pairs": dict(wc_pair_cnt),
        "top_10_worst_images": sorted(per_img_summary, key=lambda x: -x["error_score"])[:10],
    }


def extract_no_gt_val_crops(val_imgs, crop_size: int = 256, margin_px: int = 20, max_crops: int = 80, seed: int = 42):
    """Extract native-resolution crops from val images with ZERO GT overlap + 20 px safety margin."""
    rng = np.random.default_rng(seed)
    empty_imgs = []
    crops = []
    img_order = list(val_imgs)
    rng.shuffle(img_order)

    for img_path in img_order:
        im = cv2.imread(str(img_path))
        h, w = im.shape[:2]
        gt_cls, gt_boxes = load_gt_boxes(img_path, w, h)
        if len(gt_boxes) == 0:
            empty_imgs.append((img_path, im))
            continue
        if len(crops) >= max_crops or w < crop_size or h < crop_size:
            continue
        # Expand GT boxes by margin_px on all sides
        exp = gt_boxes.copy()
        exp[:, 0] = np.maximum(0, exp[:, 0] - margin_px)
        exp[:, 1] = np.maximum(0, exp[:, 1] - margin_px)
        exp[:, 2] = np.minimum(w, exp[:, 2] + margin_px)
        exp[:, 3] = np.minimum(h, exp[:, 3] + margin_px)

        found_for_img = 0
        for _ in range(30):
            if len(crops) >= max_crops or found_for_img >= 1:
                break
            x0 = int(rng.integers(0, w - crop_size + 1))
            y0 = int(rng.integers(0, h - crop_size + 1))
            x1, y1 = x0 + crop_size, y0 + crop_size
            # Check intersection with any expanded GT box
            ix1 = np.maximum(x0, exp[:, 0])
            iy1 = np.maximum(y0, exp[:, 1])
            ix2 = np.minimum(x1, exp[:, 2])
            iy2 = np.minimum(y1, exp[:, 3])
            if np.all((ix2 <= ix1) | (iy2 <= iy1)):
                crops.append((img_path.stem, (x0, y0, x1, y1), im[y0:y1, x0:x1].copy()))
                found_for_img += 1
    return empty_imgs, crops


def find_rgb_sample_images(rgb_dir_arg, max_imgs: int = 30):
    candidates = []
    if rgb_dir_arg:
        candidates.append(Path(rgb_dir_arg))
    else:
        for base in [Path("/kaggle/input/solar-panel-images"), Path("/kaggle/input/datasets/pythonafroz/solar-panel-images")]:
            if base.exists():
                candidates.append(base)
    found = []
    for root in candidates:
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                found.append(p)
                if len(found) >= max_imgs:
                    return found
    return found


def summarize_confs(confs_list, n_images: int, conf_action: float, conf_uncertain: float):
    all_c = np.concatenate(confs_list) if confs_list else np.zeros((0,), dtype=np.float32)
    n_act = int(np.sum(all_c >= conf_action))
    n_unc = int(np.sum((all_c >= conf_uncertain) & (all_c < conf_action)))
    bins = [0.05, 0.15, 0.25, 0.35, 0.50, 0.70, 1.01]
    hist, _ = np.histogram(all_c, bins=bins)
    return {
        "n_images": n_images,
        "detections_ge_conf_action": n_act,
        "detections_per_image_ge_conf_action": round(n_act / max(n_images, 1), 4),
        "detections_in_uncertain_band": n_unc,
        "detections_per_image_uncertain_band": round(n_unc / max(n_images, 1), 4),
        "conf_hist_bins": ["0.05-0.15", "0.15-0.25", "0.25-0.35", "0.35-0.50", "0.50-0.70", "0.70-1.00"],
        "conf_hist_counts": [int(x) for x in hist.tolist()],
    }


def run_task_1d_false_alarms(model, val_imgs, class_names, imgsz, device, conf_action, conf_uncertain, rgb_dir_arg):
    print("\n=== TASK 1d: FALSE-ALARM & PALETTE-SHIFT TEST (val split only) ===", flush=True)
    print(
        "CAVEAT: conf_action and conf_uncertain were tuned on val; val false-alarm rates are "
        "in-sample/optimistic for these thresholds. 'no-GT val crops' are an upper bound (annotator misses possible).",
        flush=True,
    )

    # (i) Empty val image(s) + native-resolution 256x256 no-GT val crops (20 px safety margin)
    empty_imgs, no_gt_crops = extract_no_gt_val_crops(val_imgs, crop_size=256, margin_px=20, max_crops=80, seed=42)
    empty_confs = []
    for _, im in empty_imgs:
        _, cf, _ = predict_array(model, im, imgsz, device, conf_floor=0.05)
        empty_confs.append(cf)

    crop_confs = []
    flagged_crops = []
    for stem, coords, crop_im in no_gt_crops:
        pb, cf, pc = predict_array(model, crop_im, imgsz=256, device=device, conf_floor=0.05)
        crop_confs.append(cf)
        if np.any(cf >= conf_action):
            flagged_crops.append((stem, coords, crop_im, pb, cf, pc))

    # Save visual contact sheet of up to 12 flagged no-GT val crops for human eyeballing
    eyeball_png = REPORTS_DIR / "audit_1d_nogt_crops_flagged.png"
    if flagged_crops:
        n_show = min(12, len(flagged_crops))
        cols = 4
        rows = int(np.ceil(n_show / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(12, 3.2 * rows))
        axes_flat = np.atleast_1d(axes).flat
        for ax in axes_flat:
            ax.axis("off")
        for ax, (stem, coords, crop_im, pb, cf, pc) in zip(axes_flat, flagged_crops[:n_show]):
            vis = crop_im.copy()
            for cid, cval, (x1, y1, x2, y2) in zip(pc.tolist(), cf.tolist(), pb.tolist()):
                if cval >= conf_action:
                    cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 60, 255), 2)
                    cv2.putText(vis, f"{class_names[cid][:9]} {cval:.2f}", (int(x1), max(12, int(y1) - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 60, 255), 1)
            ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
            ax.set_title(f"{stem} (native 256px)", fontsize=8)
        plt.suptitle("Task 1d(i): Flagged 'no-GT val crops' (Eyeball for annotator misses vs true FPs)", fontsize=10)
        plt.tight_layout()
        plt.savefig(eyeball_png, dpi=120)
        plt.close(fig)

    # (ii) Same val images converted to grayscale + re-colourised with INFERNO and TURBO
    confs_gray, confs_inferno, confs_turbo = [], [], []
    for img_path in val_imgs:
        gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        im_gray3 = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        im_inf = cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)
        im_trb = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
        _, c0, _ = predict_array(model, im_gray3, imgsz, device, conf_floor=0.05)
        _, c1, _ = predict_array(model, im_inf, imgsz, device, conf_floor=0.05)
        _, c2, _ = predict_array(model, im_trb, imgsz, device, conf_floor=0.05)
        confs_gray.append(c0)
        confs_inferno.append(c1)
        confs_turbo.append(c2)

    # (iii) Optional RGB dataset images (out-of-domain check)
    rgb_imgs = find_rgb_sample_images(rgb_dir_arg, max_imgs=30)
    rgb_confs = []
    for p in rgb_imgs:
        im = cv2.imread(str(p))
        if im is not None:
            _, cf, _ = predict_array(model, im, imgsz, device, conf_floor=0.05)
            rgb_confs.append(cf)

    res_1d = {
        "in_sample_threshold_caveat": "conf_action and conf_uncertain were tuned on val; val false-alarm metrics are optimistic/in-sample.",
        "empty_val_images": summarize_confs(empty_confs, len(empty_imgs), conf_action, conf_uncertain),
        "no_gt_val_crops_native_256px": {
            **summarize_confs(crop_confs, len(no_gt_crops), conf_action, conf_uncertain),
            "crop_size_px": 256,
            "gt_safety_margin_px": 20,
            "native_resolution_preserved": True,
            "flagged_crop_count": len(flagged_crops),
            "eyeball_contact_sheet_png": str(eyeball_png) if flagged_crops else None,
            "label_caveat": "Labeled 'no-GT val crops' (not guaranteed healthy); upper bound on false alarms.",
        },
        "val_canonical_grayscale": summarize_confs(confs_gray, len(val_imgs), conf_action, conf_uncertain),
        "val_recolorized_inferno": summarize_confs(confs_inferno, len(val_imgs), conf_action, conf_uncertain),
        "val_recolorized_turbo": summarize_confs(confs_turbo, len(val_imgs), conf_action, conf_uncertain),
        "rgb_images_check": (
            summarize_confs(rgb_confs, len(rgb_confs), conf_action, conf_uncertain)
            if rgb_confs
            else {"n_images": 0, "note": "No RGB dataset attached yet; pass --rgb-dir once pythonafroz/solar-panel-images is available."}
        ),
    }

    # Confidence histogram comparison PNG
    hist_png = REPORTS_DIR / "audit_1d_confidence_histograms.png"
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.0))
    panels = [
        ("no-GT val crops (native 256px)", crop_confs),
        ("val re-colorized INFERNO", confs_inferno),
        ("val re-colorized TURBO", confs_turbo),
    ]
    for ax, (title, clist) in zip(axes, panels):
        arr = np.concatenate(clist) if clist else np.zeros((0,))
        ax.hist(arr, bins=np.linspace(0.05, 1.0, 20), color="#3b82f6", edgecolor="black", alpha=0.8)
        ax.axvline(conf_action, color="red", linestyle="--", label=f"conf_action={conf_action}")
        ax.axvline(conf_uncertain, color="orange", linestyle=":", label=f"conf_unc={conf_uncertain}")
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel("Confidence")
        ax.set_ylabel("Detections")
        ax.legend(fontsize=8)
    plt.suptitle("Task 1d: Confidence Histograms (val split only; thresholds are val in-sample)", fontsize=11)
    plt.tight_layout()
    plt.savefig(hist_png, dpi=120)
    plt.close(fig)
    res_1d["confidence_histogram_png"] = str(hist_png)

    for k in ("empty_val_images", "no_gt_val_crops_native_256px", "val_canonical_grayscale", "val_recolorized_inferno", "val_recolorized_turbo"):
        v = res_1d[k]
        print(f"  {k:30s}: n={v['n_images']:3d} | det/img (>={conf_action})={v['detections_per_image_ge_conf_action']:.3f} | total={v['detections_ge_conf_action']}")
    print(f"Saved confidence histograms to: {hist_png}")
    return res_1d


def apply_scale_proxy(im: np.ndarray, gt_cls: np.ndarray, gt_boxes: np.ndarray, scale: float):
    """Scale image by `scale`, keeping output fixed at (W, H) via center pad (<1) or center crop (>1)."""
    h, w = im.shape[:2]
    if abs(scale - 1.0) < 1e-6:
        return im.copy(), gt_cls.copy(), gt_boxes.copy()

    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(im, (nw, nh), interpolation=interp)

    if scale < 1.0:
        canvas = np.full((h, w, 3), 114, dtype=np.uint8)
        px = (w - nw) // 2
        py = (h - nh) // 2
        canvas[py:py + nh, px:px + nw] = resized
        if len(gt_boxes) == 0:
            return canvas, gt_cls.copy(), gt_boxes.copy()
        nb = gt_boxes.copy()
        nb[:, [0, 2]] = nb[:, [0, 2]] * (nw / w) + px
        nb[:, [1, 3]] = nb[:, [1, 3]] * (nh / h) + py
        return canvas, gt_cls.copy(), nb

    # scale > 1.0: center-crop back to (w, h), keeping GT boxes with >= 50% area preserved
    cx0 = (nw - w) // 2
    cy0 = (nh - h) // 2
    cropped = resized[cy0:cy0 + h, cx0:cx0 + w].copy()
    if len(gt_boxes) == 0:
        return cropped, gt_cls.copy(), gt_boxes.copy()
    nb = gt_boxes.copy()
    nb[:, [0, 2]] = nb[:, [0, 2]] * (nw / w) - cx0
    nb[:, [1, 3]] = nb[:, [1, 3]] * (nh / h) - cy0
    orig_area = np.maximum(1e-6, (nb[:, 2] - nb[:, 0]) * (nb[:, 3] - nb[:, 1]))
    clipped = nb.copy()
    clipped[:, [0, 2]] = np.clip(clipped[:, [0, 2]], 0.0, float(w))
    clipped[:, [1, 3]] = np.clip(clipped[:, [1, 3]], 0.0, float(h))
    new_area = np.maximum(0.0, clipped[:, 2] - clipped[:, 0]) * np.maximum(0.0, clipped[:, 3] - clipped[:, 1])
    keep = (new_area / orig_area) >= 0.50
    return cropped, gt_cls[keep], clipped[keep]


def run_task_1e_scale_proxy(model, val_imgs, class_names, imgsz, device, conf_action):
    print("\n=== TASK 1e: SCALE PROXY TEST (val only; proxy for altitude, NOT an altitude measurement) ===", flush=True)
    scales = [0.5, 0.7, 1.0, 1.3]
    num_classes = len(class_names)
    scale_rows = []

    for sc in scales:
        img_records = []
        min_sides = []
        for img_path in val_imgs:
            im = cv2.imread(str(img_path))
            h, w = im.shape[:2]
            gt_cls, gt_boxes = load_gt_boxes(img_path, w, h)
            s_im, s_cls, s_boxes = apply_scale_proxy(im, gt_cls, gt_boxes, sc)
            if len(s_boxes) > 0:
                min_sides.extend(np.minimum(s_boxes[:, 2] - s_boxes[:, 0], s_boxes[:, 3] - s_boxes[:, 1]).tolist())

            p_boxes, p_conf, p_cls = predict_array(model, s_im, imgsz, device, conf_floor=0.01)
            n_gt_arr = np.zeros(num_classes, dtype=np.int64)
            pred_confs_by_c, pred_tp_by_c = [], []
            for c in range(num_classes):
                gc_boxes = s_boxes[s_cls == c]
                pc_boxes, pc_confs = p_boxes[p_cls == c], p_conf[p_cls == c]
                n_gt_arr[c] = len(gc_boxes)
                pred_confs_by_c.append(pc_confs)
                pred_tp_by_c.append(match_predictions_single_image(pc_boxes, pc_confs, gc_boxes, IOU_THRESHOLDS))
            img_records.append({"n_gt": n_gt_arr, "pred_confs": pred_confs_by_c, "pred_tp": pred_tp_by_c})

        m = aggregate_metrics(img_records, np.arange(len(img_records)), num_classes, conf_action)
        med_px = float(np.median(min_sides)) if min_sides else 0.0
        p10_px = float(np.percentile(min_sides, 10)) if min_sides else 0.0
        row = {
            "scale_factor": sc,
            "mAP50_95": round(m["mAP50_95"], 4),
            "mAP50": round(m["mAP50"], 4),
            "micro_P": round(m["micro_P"], 4),
            "micro_R": round(m["micro_R"], 4),
            "median_gt_min_side_px": round(med_px, 2),
            "p10_gt_min_side_px": round(p10_px, 2),
        }
        scale_rows.append(row)
        print(
            f"  scale={sc:3.1f} | mAP50-95={row['mAP50_95']:.4f} | mAP50={row['mAP50']:.4f} | "
            f"micro_R={row['micro_R']:.4f} | median_min_side={row['median_gt_min_side_px']:.1f}px (p10={row['p10_gt_min_side_px']:.1f}px)",
            flush=True,
        )

    plot_png = REPORTS_DIR / "audit_1e_scale_proxy_val.png"
    xs = [r["scale_factor"] for r in scale_rows]
    ys_95 = [r["mAP50_95"] for r in scale_rows]
    ys_50 = [r["mAP50"] for r in scale_rows]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(xs, ys_95, marker="o", linewidth=2, label="val mAP50-95")
    ax.plot(xs, ys_50, marker="s", linewidth=2, linestyle="--", label="val mAP50")
    for r in scale_rows:
        ax.annotate(f"{r['mAP50_95']:.3f}\n({r['p10_gt_min_side_px']:.0f}px p10)", (r["scale_factor"], r["mAP50_95"]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax.set_xlabel("Image Scale Factor (Proxy for Altitude; NOT an Altitude Measurement)")
    ax.set_ylabel("Validation mAP")
    ax.set_title("Task 1e: Val Scale-Proxy Curve (Dataset Has No Altitude Metadata)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(plot_png, dpi=130)
    plt.close(fig)
    print(f"Saved scale-proxy curve to: {plot_png}")

    base_map = next(r["mAP50_95"] for r in scale_rows if abs(r["scale_factor"] - 1.0) < 1e-6)
    degraded = [r for r in scale_rows if r["scale_factor"] < 1.0 and (base_map - r["mAP50_95"]) >= 0.05]
    return {
        "proxy_disclaimer": "Scale factors are a pixel-size proxy for altitude, NOT a measurement of altitude (dataset has no altitude metadata).",
        "results": scale_rows,
        "degradation_ge_0.05_mAP50_95_at_scales": [r["scale_factor"] for r in degraded],
        "plot_png": str(plot_png),
    }


def main():
    ap = argparse.ArgumentParser(description="Run Tasks 1c, 1d, 1e strictly on val split.")
    ap.add_argument("--weights", default=None, help="Path to trained best.pt checkpoint.")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--conf-action", type=float, default=None)
    ap.add_argument("--conf-uncertain", type=float, default=None)
    ap.add_argument("--rgb-dir", default=None, help="Optional directory of RGB solar images for Task 1d(iii).")
    ap.add_argument("--dry-run", action="store_true", help="Verify val split & no-GT crop extraction without model inference.")
    args = ap.parse_args()

    val_imgs, class_names = load_val_dataset()
    conf_action, conf_uncertain, thr_src = load_thresholds(args.conf_action, args.conf_uncertain)

    if args.dry_run:
        empty_imgs, crops = extract_no_gt_val_crops(val_imgs, crop_size=256, margin_px=20, max_crops=80, seed=42)
        rgb_imgs = find_rgb_sample_images(args.rgb_dir, max_imgs=30)
        print("=== TASK 1c/1d/1e DRY-RUN VERIFICATION ===")
        print(f"val images found:         {len(val_imgs)} (test untouched)")
        print(f"empty (0-GT) val images:  {len(empty_imgs)}")
        print(f"no-GT 256px val crops:    {len(crops)} (20 px GT safety margin verified)")
        print(f"RGB images found:         {len(rgb_imgs)}")
        print(f"thresholds ({thr_src}): conf_action={conf_action}, conf_uncertain={conf_uncertain}")
        print("Dry run complete.")
        return

    if not args.weights or not Path(args.weights).exists():
        raise FileNotFoundError(f"Valid --weights checkpoint required (got: {args.weights}).")

    t0 = time.time()
    model = YOLO(str(args.weights))
    r1c = run_task_1c_failure_gallery(model, val_imgs, class_names, args.imgsz, args.device, conf_action)
    r1d = run_task_1d_false_alarms(model, val_imgs, class_names, args.imgsz, args.device, conf_action, conf_uncertain, args.rgb_dir)
    r1e = run_task_1e_scale_proxy(model, val_imgs, class_names, args.imgsz, args.device, conf_action)

    out_report = {
        "split_used": "val_only",
        "test_touched": False,
        "weights": str(args.weights),
        "imgsz": args.imgsz,
        "conf_action": conf_action,
        "conf_uncertain": conf_uncertain,
        "threshold_source": thr_src,
        "elapsed_sec": round(time.time() - t0, 1),
        "task_1c_failure_gallery": r1c,
        "task_1d_false_alarms": r1d,
        "task_1e_scale_proxy": r1e,
    }
    out_json = REPORTS_DIR / "audit_val_diagnostics.json"
    out_json.write_text(json.dumps(out_report, indent=2))
    print(f"\nSaved full Task 1c/1d/1e report to: {out_json}")


if __name__ == "__main__":
    main()
