"""Phase 2 Validation-Only Diagnostics (strictly val split; test untouched).

Produces reports/phase2_val_diagnostics.json covering:
1. Diagnostic A (val-degraded): p4_palette_robust vs p1_baseline_640 on clean val,
   C13-degraded val (AGC gain/gamma drift + JPEG compression + blur), and false-color palette val.
   Strictly diagnostic only — NOT a model selection criterion.
2. Diagnostic B (SAHI vs larger imgsz): 2x2 val-grid 0.5x scale proxy (640x640 frames)
   comparing imgsz=640, imgsz=800, imgsz=960, and SAHI (320x320 slices, 0.25 overlap)
   on mAP@50, class-agnostic F1, small-box (<16 px) recall, and inference latency.
3. Diagnostic C (Operational Metrics on val): class-agnostic fault P/R/F1 (IoU=0.50) and
   image-level "any fault present?" P/R/F1/specificity using val + 80 no-GT val crops.
"""
import argparse
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import yaml
from sahi.auto_model import AutoDetectionModel
from sahi.predict import get_sliced_prediction
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DATA_YAML = ROOT / "dataset_clean" / "data.yaml"
VAL_IMG_DIR = ROOT / "dataset_clean" / "val" / "images"
VAL_LBL_DIR = ROOT / "dataset_clean" / "val" / "labels"
REPORTS_DIR = ROOT / "reports"
TMP_BASE = Path("/tmp/solar_phase2_val_diag")


def load_class_names() -> Dict[int, str]:
    cfg = yaml.safe_load(DATA_YAML.read_text())
    return {int(k): str(v) for k, v in cfg["names"].items()}


def read_yolo_labels_xyxy(lbl_path: Path, w: int, h: int) -> List[Tuple[int, List[float]]]:
    if not lbl_path.exists():
        return []
    out = []
    for ln in lbl_path.read_text().splitlines():
        parts = ln.strip().split()
        if len(parts) < 5:
            continue
        cid = int(float(parts[0]))
        xc, yc, bw, bh = [float(x) for x in parts[1:5]]
        x1 = max(0.0, (xc - 0.5 * bw) * w)
        y1 = max(0.0, (yc - 0.5 * bh) * h)
        x2 = min(float(w), (xc + 0.5 * bw) * w)
        y2 = min(float(h), (yc + 0.5 * bh) * h)
        if x2 > x1 and y2 > y1:
            out.append((cid, [x1, y1, x2, y2]))
    return out


def box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    xa1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    ya1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    xa2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    ya2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.maximum(0.0, xa2 - xa1) * np.maximum(0.0, ya2 - ya1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def compute_ap50_and_operational(
    gt_by_img: Dict[str, List[Tuple[int, List[float]]]],
    pred_by_img: Dict[str, List[Tuple[int, float, List[float]]]],
    num_classes: int,
    conf_op: float = 0.25,
    iou_thr: float = 0.50,
    small_px_thr: float = 16.0,
) -> dict:
    # 1. Per-class AP@50 (VOC/all-point interpolation)
    aps = []
    for cid in range(num_classes):
        preds_c = []
        n_gt_c = 0
        gt_map_c = {}
        for img_id, gts in gt_by_img.items():
            boxes_c = [b for c, b in gts if c == cid]
            gt_map_c[img_id] = (np.array(boxes_c, dtype=np.float32) if boxes_c else np.zeros((0, 4), dtype=np.float32),
                                np.zeros(len(boxes_c), dtype=bool))
            n_gt_c += len(boxes_c)
        for img_id, preds in pred_by_img.items():
            for c, cf, b in preds:
                if c == cid:
                    preds_c.append((cf, img_id, b))
        if n_gt_c == 0:
            continue
        preds_c.sort(key=lambda x: -x[0])
        tp = np.zeros(len(preds_c), dtype=np.float32)
        fp = np.zeros(len(preds_c), dtype=np.float32)
        for idx, (_, img_id, pb) in enumerate(preds_c):
            gboxes, matched = gt_map_c[img_id]
            if len(gboxes) == 0:
                fp[idx] = 1.0
                continue
            ious = box_iou_matrix(np.array([pb], dtype=np.float32), gboxes)[0]
            best_j = int(np.argmax(ious))
            if ious[best_j] >= iou_thr and not matched[best_j]:
                matched[best_j] = True
                tp[idx] = 1.0
            else:
                fp[idx] = 1.0
        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)
        rec = tp_cum / max(n_gt_c, 1)
        prec = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
        mrec = np.concatenate(([0.0], rec, [1.0]))
        mpre = np.concatenate(([1.0], prec, [0.0]))
        for i in range(len(mpre) - 2, -1, -1):
            mpre[i] = max(mpre[i], mpre[i + 1])
        idx_chg = np.where(mrec[1:] != mrec[:-1])[0]
        ap = float(np.sum((mrec[idx_chg + 1] - mrec[idx_chg]) * mpre[idx_chg + 1]))
        aps.append(ap)

    # 2. Class-agnostic fault detection P/R/F1 + small-box recall at conf_op
    ag_tp, ag_fp, ag_fn = 0, 0, 0
    small_gt_total, small_gt_hit = 0, 0
    for img_id, gts in gt_by_img.items():
        gboxes = np.array([b for _, b in gts], dtype=np.float32) if gts else np.zeros((0, 4), dtype=np.float32)
        p_filt = sorted([(cf, b) for _, cf, b in pred_by_img.get(img_id, []) if cf >= conf_op], key=lambda x: -x[0])
        matched = np.zeros(len(gboxes), dtype=bool)
        for _, pb in p_filt:
            if len(gboxes) == 0:
                ag_fp += 1
                continue
            ious = box_iou_matrix(np.array([pb], dtype=np.float32), gboxes)[0]
            best_j = int(np.argmax(ious))
            if ious[best_j] >= iou_thr and not matched[best_j]:
                matched[best_j] = True
                ag_tp += 1
            else:
                ag_fp += 1
        ag_fn += int((~matched).sum())
        for j, gb in enumerate(gboxes):
            min_side = min(float(gb[2] - gb[0]), float(gb[3] - gb[1]))
            if min_side < small_px_thr:
                small_gt_total += 1
                if matched[j]:
                    small_gt_hit += 1

    ag_p = ag_tp / max(ag_tp + ag_fp, 1)
    ag_r = ag_tp / max(ag_tp + ag_fn, 1)
    ag_f1 = 2 * ag_p * ag_r / max(ag_p + ag_r, 1e-9)

    return {
        "mAP50_macro": round(float(np.mean(aps)) if aps else 0.0, 4),
        "class_agnostic_P_at_conf": round(ag_p, 4),
        "class_agnostic_R_at_conf": round(ag_r, 4),
        "class_agnostic_F1_at_conf": round(ag_f1, 4),
        "small_gt_count_lt16px": int(small_gt_total),
        "small_gt_recall_lt16px": round(small_gt_hit / max(small_gt_total, 1), 4) if small_gt_total else None,
        "conf_op": conf_op,
    }


def apply_c13_degradation(img_bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    # AGC contrast & brightness drift + gamma shift
    alpha = float(rng.uniform(0.72, 1.28))
    beta = float(rng.uniform(-0.18, 0.18))
    gamma = float(rng.uniform(0.75, 1.30))
    x = np.clip(gray * alpha + beta, 0.0, 1.0)
    x = np.clip(np.power(x, gamma), 0.0, 1.0)
    u8 = (x * 255.0).astype(np.uint8)
    # Mild optical/motion blur
    if rng.random() < 0.7:
        u8 = cv2.GaussianBlur(u8, (3, 3), sigmaX=float(rng.uniform(0.6, 1.3)))
    # H.265/JPEG-like compression artifacts
    q = int(rng.integers(28, 52))
    ok, enc = cv2.imencode(".jpg", u8, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    dec = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE) if ok else u8
    return cv2.cvtColor(dec, cv2.COLOR_GRAY2BGR)


def apply_palette_degradation(img_bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    cmaps = [cv2.COLORMAP_INFERNO, cv2.COLORMAP_JET, cv2.COLORMAP_TURBO, cv2.COLORMAP_HOT]
    cm = cmaps[int(rng.integers(0, len(cmaps)))]
    colored = cv2.applyColorMap(gray, cm)
    q = int(rng.integers(35, 65))
    ok, enc = cv2.imencode(".jpg", colored, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR) if ok else colored


def run_diagnostic_a_val_degraded(p4_weights: Path, p1_weights: Path, device: str) -> dict:
    print("\n=== DIAGNOSTIC A: p4 vs p1 ON CLEAN VAL vs VAL-DEGRADED (Diagnostic Only) ===", flush=True)
    deg_c13_dir = TMP_BASE / "val_degraded_c13"
    deg_pal_dir = TMP_BASE / "val_degraded_palette"
    for d in (deg_c13_dir, deg_pal_dir):
        if d.exists():
            shutil.rmtree(d)
        (d / "images").mkdir(parents=True)
        (d / "labels").symlink_to(VAL_LBL_DIR)

    val_imgs = sorted(p for p in VAL_IMG_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    rng_c13 = np.random.default_rng(202601)
    rng_pal = np.random.default_rng(202602)
    for p in val_imgs:
        im = cv2.imread(str(p))
        cv2.imwrite(str(deg_c13_dir / "images" / p.name), apply_c13_degradation(im, rng_c13))
        cv2.imwrite(str(deg_pal_dir / "images" / p.name), apply_palette_degradation(im, rng_pal))

    base_cfg = yaml.safe_load(DATA_YAML.read_text())
    yaml_c13 = TMP_BASE / "data_val_c13.yaml"
    yaml_pal = TMP_BASE / "data_val_pal.yaml"
    for yp, ddir in ((yaml_c13, deg_c13_dir), (yaml_pal, deg_pal_dir)):
        c = dict(base_cfg)
        c["path"] = str(ddir)
        c["train"] = "images"
        c["val"] = "images"
        c["test"] = "images"
        yp.write_text(yaml.safe_dump(c, sort_keys=False))

    eval_sets = [
        ("val_clean", DATA_YAML),
        ("val_degraded_c13_agc_comp_blur", yaml_c13),
        ("val_degraded_false_color_palette", yaml_pal),
    ]
    models = [("p4_palette_robust", p4_weights), ("p1_baseline_640", p1_weights)]
    results = {}

    for mname, wpath in models:
        yolo = YOLO(str(wpath))
        results[mname] = {"weights": str(wpath)}
        for sname, ypath in eval_sets:
            m = yolo.val(
                data=str(ypath), split="val", imgsz=640, batch=16,
                device=device, plots=False, save=False, verbose=False,
            )
            results[mname][sname] = {
                "mAP50_95": round(float(m.box.map), 4),
                "mAP50": round(float(m.box.map50), 4),
                "precision": round(float(m.box.mp), 4),
                "recall": round(float(m.box.mr), 4),
            }
            print(
                f"  {mname:18s} | {sname:34s} | mAP50-95={m.box.map:.4f} | "
                f"mAP50={m.box.map50:.4f} | P={m.box.mp:.4f} | R={m.box.mr:.4f}",
                flush=True,
            )

    deltas = {}
    for sname, _ in eval_sets:
        deltas[sname] = {
            "p4_minus_p1_mAP50_95": round(results["p4_palette_robust"][sname]["mAP50_95"] - results["p1_baseline_640"][sname]["mAP50_95"], 4),
            "p4_minus_p1_mAP50": round(results["p4_palette_robust"][sname]["mAP50"] - results["p1_baseline_640"][sname]["mAP50"], 4),
        }
    return {
        "note": "Diagnostic only (not a model selection criterion). Evaluates val split strictly; test untouched.",
        "n_val_images": len(val_imgs),
        "per_model": results,
        "p4_minus_p1_deltas": deltas,
    }


def run_diagnostic_b_sahi_vs_imgsz(p4_weights: Path, device: str, num_classes: int, conf_op: float = 0.25) -> dict:
    print("\n=== DIAGNOSTIC B: SAHI vs LARGER IMGSZ ON 0.5x VAL-GRID PROXY (85 x 640x640 frames) ===", flush=True)
    val_imgs = sorted(p for p in VAL_IMG_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    n_grids = len(val_imgs) // 4
    grid_frames = []
    gt_by_grid = {}
    tile = 320

    for gi in range(n_grids):
        canvas = np.zeros((tile * 2, tile * 2, 3), dtype=np.uint8)
        gts = []
        gid = f"grid_{gi:03d}"
        for k in range(4):
            p = val_imgs[gi * 4 + k]
            im = cv2.imread(str(p))
            h0, w0 = im.shape[:2]
            r, c = divmod(k, 2)
            ox, oy = c * tile, r * tile
            canvas[oy:oy + tile, ox:ox + tile] = cv2.resize(im, (tile, tile), interpolation=cv2.INTER_AREA)
            lbl_p = VAL_LBL_DIR / f"{p.stem}.txt"
            for cid, box in read_yolo_labels_xyxy(lbl_p, w0, h0):
                sx, sy = tile / float(w0), tile / float(h0)
                gts.append((cid, [box[0] * sx + ox, box[1] * sy + oy, box[2] * sx + ox, box[3] * sy + oy]))
        grid_frames.append((gid, canvas))
        gt_by_grid[gid] = gts

    yolo = YOLO(str(p4_weights))
    sahi_dev = f"cuda:{device}" if str(device).lower() != "cpu" else "cpu"
    sahi_model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=str(p4_weights),
        confidence_threshold=0.05,
        device=sahi_dev,
        image_size=640,
    )
    name_to_id = {v: k for k, v in load_class_names().items()}

    modes = [
        ("standard_imgsz_640", "yolo", 640),
        ("larger_imgsz_800", "yolo", 800),
        ("larger_imgsz_960", "yolo", 960),
        ("sahi_320_ov25_imgsz640", "sahi", 640),
    ]
    out = {}
    for mname, kind, sz in modes:
        preds = {}
        # Warmup 2 frames
        if kind == "yolo":
            _ = yolo.predict(grid_frames[0][1], imgsz=sz, conf=0.05, iou=0.60, device=device, verbose=False)
        else:
            _ = get_sliced_prediction(
                cv2.cvtColor(grid_frames[0][1], cv2.COLOR_BGR2RGB), sahi_model,
                slice_height=320, slice_width=320, overlap_height_ratio=0.25, overlap_width_ratio=0.25, verbose=0
            )
        t0 = time.perf_counter()
        for gid, frame in grid_frames:
            plist = []
            if kind == "yolo":
                res = yolo.predict(frame, imgsz=sz, conf=0.05, iou=0.60, max_det=300, device=device, verbose=False)[0]
                if res.boxes is not None and len(res.boxes) > 0:
                    for b, cf, cid in zip(
                        res.boxes.xyxy.cpu().numpy().tolist(),
                        res.boxes.conf.cpu().numpy().tolist(),
                        res.boxes.cls.cpu().numpy().astype(int).tolist(),
                    ):
                        plist.append((cid, float(cf), [float(v) for v in b]))
            else:
                sres = get_sliced_prediction(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), sahi_model,
                    slice_height=320, slice_width=320, overlap_height_ratio=0.25, overlap_width_ratio=0.25, verbose=0
                )
                for op in sres.object_prediction_list:
                    cid = name_to_id[str(op.category.name)]
                    plist.append((cid, float(op.score.value), [float(v) for v in op.bbox.to_xyxy()]))
            preds[gid] = plist
        ms_per_img = (time.perf_counter() - t0) * 1000.0 / max(len(grid_frames), 1)
        metrics = compute_ap50_and_operational(gt_by_grid, preds, num_classes=num_classes, conf_op=conf_op)
        metrics["gpu_ms_per_frame"] = round(ms_per_img, 2)
        out[mname] = metrics
        print(
            f"  {mname:24s} | mAP50={metrics['mAP50_macro']:.4f} | "
            f"agF1={metrics['class_agnostic_F1_at_conf']:.4f} | "
            f"smallR(<16px)={metrics['small_gt_recall_lt16px']:.4f} | {ms_per_img:6.1f} ms/frame",
            flush=True,
        )

    best_mode = max(out.items(), key=lambda kv: kv[1]["mAP50_macro"])[0]
    return {
        "note": "0.5x scale proxy built strictly from 2x2 val-image grids (640x640 frames, 0 test images).",
        "n_grid_frames": n_grids,
        "total_gt_boxes": sum(len(v) for v in gt_by_grid.values()),
        "results": out,
        "best_by_mAP50": best_mode,
    }


def extract_no_gt_val_crops(val_imgs: List[Path], target_n: int = 80, crop_sz: int = 256, margin: int = 20) -> List[Tuple[str, np.ndarray]]:
    rng = np.random.default_rng(42)
    crops = []
    for p in val_imgs:
        if len(crops) >= target_n:
            break
        im = cv2.imread(str(p))
        h, w = im.shape[:2]
        if h < crop_sz or w < crop_sz:
            continue
        gts = read_yolo_labels_xyxy(VAL_LBL_DIR / f"{p.stem}.txt", w, h)
        for _ in range(30):
            x1 = int(rng.integers(0, w - crop_sz + 1))
            y1 = int(rng.integers(0, h - crop_sz + 1))
            x2, y2 = x1 + crop_sz, y1 + crop_sz
            clear = True
            for _, gb in gts:
                if not (x2 <= gb[0] - margin or x1 >= gb[2] + margin or y2 <= gb[1] - margin or y1 >= gb[3] + margin):
                    clear = False
                    break
            if clear:
                crops.append((f"nogt_crop_{len(crops):03d}", im[y1:y2, x1:x2]))
                break
    return crops


def run_diagnostic_c_operational_val(p4_weights: Path, device: str, num_classes: int) -> dict:
    print("\n=== DIAGNOSTIC C: OPERATIONAL METRICS ON CLEAN VAL + 80 NO-GT VAL CROPS ===", flush=True)
    val_imgs = sorted(p for p in VAL_IMG_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    neg_crops = extract_no_gt_val_crops(val_imgs, target_n=80)
    yolo = YOLO(str(p4_weights))

    gt_by_img = {}
    pred_by_img = {}
    for p in val_imgs:
        im = cv2.imread(str(p))
        h, w = im.shape[:2]
        gt_by_img[p.name] = read_yolo_labels_xyxy(VAL_LBL_DIR / f"{p.stem}.txt", w, h)
        res = yolo.predict(im, imgsz=640, conf=0.05, iou=0.60, max_det=150, device=device, verbose=False)[0]
        plist = []
        if res.boxes is not None and len(res.boxes) > 0:
            for b, cf, cid in zip(
                res.boxes.xyxy.cpu().numpy().tolist(),
                res.boxes.conf.cpu().numpy().tolist(),
                res.boxes.cls.cpu().numpy().astype(int).tolist(),
            ):
                plist.append((cid, float(cf), [float(v) for v in b]))
        pred_by_img[p.name] = plist

    for cid_name, crop in neg_crops:
        gt_by_img[cid_name] = []
        res = yolo.predict(crop, imgsz=640, conf=0.05, iou=0.60, max_det=150, device=device, verbose=False)[0]
        plist = []
        if res.boxes is not None and len(res.boxes) > 0:
            for b, cf, cid in zip(
                res.boxes.xyxy.cpu().numpy().tolist(),
                res.boxes.conf.cpu().numpy().tolist(),
                res.boxes.cls.cpu().numpy().astype(int).tolist(),
            ):
                plist.append((cid, float(cf), [float(v) for v in b]))
        pred_by_img[cid_name] = plist

    sweep = []
    for cf_thr in (0.15, 0.25, 0.35, 0.45):
        box_m = compute_ap50_and_operational(gt_by_img, pred_by_img, num_classes=num_classes, conf_op=cf_thr)
        img_tp = img_fp = img_tn = img_fn = 0
        for img_id, gts in gt_by_img.items():
            has_gt = len(gts) > 0
            has_pred = any(cf >= cf_thr for _, cf, _ in pred_by_img[img_id])
            if has_gt and has_pred:
                img_tp += 1
            elif has_gt and not has_pred:
                img_fn += 1
            elif not has_gt and has_pred:
                img_fp += 1
            else:
                img_tn += 1
        ip = img_tp / max(img_tp + img_fp, 1)
        ir = img_tp / max(img_tp + img_fn, 1)
        if1 = 2 * ip * ir / max(ip + ir, 1e-9)
        spec = img_tn / max(img_tn + img_fp, 1)
        row = {
            "conf": cf_thr,
            "class_agnostic_box_P": box_m["class_agnostic_P_at_conf"],
            "class_agnostic_box_R": box_m["class_agnostic_R_at_conf"],
            "class_agnostic_box_F1": box_m["class_agnostic_F1_at_conf"],
            "image_any_fault_P": round(ip, 4),
            "image_any_fault_R": round(ir, 4),
            "image_any_fault_F1": round(if1, 4),
            "negative_frame_specificity": round(spec, 4),
            "negative_frames_false_alarm": f"{img_fp}/{img_tn + img_fp}",
        }
        sweep.append(row)
        print(
            f"  conf={cf_thr:.2f} | Box-Agnostic P/R/F1={row['class_agnostic_box_P']:.3f}/{row['class_agnostic_box_R']:.3f}/{row['class_agnostic_box_F1']:.3f} | "
            f"Img-AnyFault P/R/F1={row['image_any_fault_P']:.3f}/{row['image_any_fault_R']:.3f}/{row['image_any_fault_F1']:.3f} | "
            f"Neg-FA={row['negative_frames_false_alarm']}",
            flush=True,
        )

    return {
        "n_positive_val_images": sum(1 for v in gt_by_img.values() if len(v) > 0),
        "n_negative_val_frames_incl_crops": sum(1 for v in gt_by_img.values() if len(v) == 0),
        "threshold_sweep": sweep,
    }


def main():
    ap = argparse.ArgumentParser(description="Phase 2 validation-only diagnostics (test split untouched).")
    ap.add_argument("--p4-weights", default=str(ROOT / "runs" / "p4_palette_robust_yolo11s_s42" / "weights" / "best.pt"))
    ap.add_argument("--p1-weights", default=str(ROOT / "runs" / "p1_baseline_640_yolo11s_s100" / "weights" / "best.pt"))
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    p4_w, p1_w = Path(args.p4_weights), Path(args.p1_weights)
    assert p4_w.exists(), f"Missing p4 weights: {p4_w}"
    assert p1_w.exists(), f"Missing p1 weights: {p1_w}"

    names = load_class_names()
    rep = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "test_split_touched": False,
        "diagnostic_a_val_degraded": run_diagnostic_a_val_degraded(p4_w, p1_w, args.device),
        "diagnostic_b_sahi_vs_imgsz": run_diagnostic_b_sahi_vs_imgsz(p4_w, args.device, num_classes=len(names)),
        "diagnostic_c_operational_val": run_diagnostic_c_operational_val(p4_w, args.device, num_classes=len(names)),
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_p = REPORTS_DIR / "phase2_val_diagnostics.json"
    out_p.write_text(json.dumps(rep, indent=2))
    print(f"\nSaved Phase 2 validation diagnostics to: {out_p}", flush=True)


if __name__ == "__main__":
    main()
