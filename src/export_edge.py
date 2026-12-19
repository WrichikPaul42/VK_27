"""Phase 3A: ONNX export, PyTorch-vs-ONNX parity check, and CPU latency proxy.

Latency caveat: Measured on Kaggle CPU as a relative proxy ("estimated for Jetson").
Real Jetson Orin Nano / Xavier NX TensorRT FP16/INT8 latency must be profiled on target hardware.
"""
import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"
VAL_IMG_DIR = ROOT / "dataset_clean" / "val" / "images"


def box_iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    xa1 = np.maximum(a[:, None, 0], b[None, :, 0])
    ya1 = np.maximum(a[:, None, 1], b[None, :, 1])
    xa2 = np.minimum(a[:, None, 2], b[None, :, 2])
    ya2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, xa2 - xa1) * np.maximum(0.0, ya2 - ya1)
    aa = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    ab = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def main():
    ap = argparse.ArgumentParser(description="ONNX export, parity check, and CPU latency proxy.")
    ap.add_argument("--weights", default=str(ROOT / "runs" / "p4_palette_robust_yolo11s_s42" / "weights" / "best.pt"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--n-parity", type=int, default=20)
    ap.add_argument("--n-bench", type=int, default=10)
    args = ap.parse_args()

    w_path = Path(args.weights)
    assert w_path.exists(), f"Missing weights: {w_path}"

    # 1. Export ONNX (opset=17, simplify=True)
    pt_model = YOLO(str(w_path))
    onnx_path = Path(pt_model.export(format="onnx", imgsz=args.imgsz, opset=17, simplify=True, dynamic=False))
    assert onnx_path.exists(), f"ONNX export failed: {onnx_path}"
    onnx_model = YOLO(str(onnx_path), task="detect")

    val_imgs = sorted(p for p in VAL_IMG_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    sample_imgs = [cv2.imread(str(p)) for p in val_imgs[: max(args.n_parity, args.n_bench)]]

    # 2. PyTorch vs ONNX parity check on val images (CPU, conf=0.33)
    matched_ious, conf_diffs = [], []
    pt_total, onnx_total = 0, 0
    for im in sample_imgs[: args.n_parity]:
        r_pt = pt_model.predict(im, imgsz=args.imgsz, conf=0.33, iou=0.60, device="cpu", verbose=False)[0]
        r_ox = onnx_model.predict(im, imgsz=args.imgsz, conf=0.33, iou=0.60, device="cpu", verbose=False)[0]
        b_pt = r_pt.boxes.xyxy.cpu().numpy() if r_pt.boxes is not None else np.zeros((0, 4))
        c_pt = r_pt.boxes.conf.cpu().numpy() if r_pt.boxes is not None else np.zeros((0,))
        b_ox = r_ox.boxes.xyxy.cpu().numpy() if r_ox.boxes is not None else np.zeros((0, 4))
        c_ox = r_ox.boxes.conf.cpu().numpy() if r_ox.boxes is not None else np.zeros((0,))
        pt_total += len(b_pt)
        onnx_total += len(b_ox)
        if len(b_pt) and len(b_ox):
            ious = box_iou_matrix(b_pt, b_ox)
            for i in range(len(b_pt)):
                j = int(np.argmax(ious[i]))
                if ious[i, j] >= 0.90:
                    matched_ious.append(float(ious[i, j]))
                    conf_diffs.append(abs(float(c_pt[i] - c_ox[j])))

    # 3. CPU latency proxy (640 ONNX, 640 PyTorch, 960 PyTorch, SAHI 4-slice proxy)
    def bench_cpu(model, imgs, imgsz):
        _ = model.predict(imgs[0], imgsz=imgsz, conf=0.33, device="cpu", verbose=False)
        t0 = time.perf_counter()
        for im in imgs:
            _ = model.predict(im, imgsz=imgsz, conf=0.33, device="cpu", verbose=False)
        return (time.perf_counter() - t0) * 1000.0 / len(imgs)

    bench_imgs = sample_imgs[: args.n_bench]
    ms_onnx_640 = bench_cpu(onnx_model, bench_imgs, 640)
    ms_pt_640 = bench_cpu(pt_model, bench_imgs, 640)
    ms_pt_960 = bench_cpu(pt_model, bench_imgs, 960)

    # SAHI 320x320 with 0.25 overlap on 640x512 C13 frame = 6 slices (3 cols x 2 rows)
    c13_slices = [cv2.resize(bench_imgs[0], (320, 320)) for _ in range(6)]
    t0 = time.perf_counter()
    for _ in range(3):
        for sl in c13_slices:
            _ = onnx_model.predict(sl, imgsz=640, conf=0.33, device="cpu", verbose=False)
    ms_onnx_sahi_6slice = (time.perf_counter() - t0) * 1000.0 / 3.0

    rep = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "latency_caveat": "Measured on Kaggle CPU as a relative proxy (estimated for Jetson); profile TensorRT FP16 on target hardware.",
        "weights_pt": str(w_path),
        "weights_onnx": str(onnx_path),
        "onnx_size_mb": round(onnx_path.stat().st_size / (1024 ** 2), 2),
        "parity_check": {
            "n_val_images": args.n_parity,
            "pt_detections": pt_total,
            "onnx_detections": onnx_total,
            "matched_ge_090_iou": len(matched_ious),
            "mean_matched_iou": round(float(np.mean(matched_ious)), 6) if matched_ious else 0.0,
            "max_abs_conf_diff": round(float(np.max(conf_diffs)), 6) if conf_diffs else 0.0,
            "parity_pass": (pt_total == onnx_total) and (len(matched_ious) == pt_total) and (max(conf_diffs, default=0.0) < 1e-3),
        },
        "cpu_latency_proxy_ms_per_frame": {
            "onnx_640_cpu_ms": round(ms_onnx_640, 1),
            "pytorch_640_cpu_ms": round(ms_pt_640, 1),
            "pytorch_960_cpu_ms": round(ms_pt_960, 1),
            "onnx_sahi_6slice_c13_cpu_ms": round(ms_onnx_sahi_6slice, 1),
            "sahi_vs_640_multiplier": round(ms_onnx_sahi_6slice / max(ms_onnx_640, 1e-6), 2),
            "960_vs_640_multiplier": round(ms_pt_960 / max(ms_pt_640, 1e-6), 2),
        },
    }
    out_p = REPORTS_DIR / "edge_export_report.json"
    out_p.write_text(json.dumps(rep, indent=2))
    print("\n=== PHASE 3A: ONNX EXPORT, PARITY & CPU LATENCY PROXY ===")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
