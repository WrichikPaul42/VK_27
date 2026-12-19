"""Standalone training script for Track A thermal solar fault detection.

Licensing note: Ultralytics YOLO is AGPL-3.0 licensed; keep --model configurable so it
can be replaced with a permissive-licensed detector (e.g., Apache-2.0 RT-DETR) later.
"""
import argparse
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.cfg import DEFAULT_CFG_DICT

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_YAML = ROOT / "dataset_clean" / "data.yaml"
RUNS_DIR = ROOT / "runs"
REPORTS_DIR = ROOT / "reports"
AUDIT_JSON = ROOT / "reports" / "env_and_data_audit.json"
SPLIT_JSON = ROOT / "reports" / "leakage_and_splits.json"

PRESETS = {
    "p1_baseline_640": {
        "imgsz": 640,
        "scale": 0.50,
        "mosaic": 1.0,
        "multi_scale": 0.0,
        "hsv_v": 0.35,
        "fliplr": 0.5,
        "flipud": 0.5,
        "close_mosaic": 10,
    },
    "p2_alt_scale_640": {
        "imgsz": 640,
        "scale": 0.70,
        "mosaic": 1.0,
        "multi_scale": 0.25,
        "hsv_v": 0.35,
        "fliplr": 0.5,
        "flipud": 0.5,
        "close_mosaic": 10,
    },
    "p3_alt_scale_800": {
        "imgsz": 800,
        "scale": 0.70,
        "mosaic": 1.0,
        "multi_scale": 0.25,
        "hsv_v": 0.35,
        "fliplr": 0.5,
        "flipud": 0.5,
        "close_mosaic": 10,
    },
}


def coerce_multi_scale(val: float):
    if "multi_scale" not in DEFAULT_CFG_DICT:
        print("WARNING: 'multi_scale' is not in Ultralytics DEFAULT_CFG_DICT; omitting it.", flush=True)
        return None
    default_val = DEFAULT_CFG_DICT["multi_scale"]
    if isinstance(default_val, bool):
        return bool(val > 0.0)
    return float(val)


def parse_best_val_metrics(save_dir: Path, train_results):
    metrics = {}
    if train_results is not None and hasattr(train_results, "results_dict"):
        for k, v in train_results.results_dict.items():
            try:
                metrics[k] = float(v)
            except (TypeError, ValueError):
                pass
    csv_path = save_dir / "results.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        df.columns = [c.strip() for c in df.columns]
        key = "metrics/mAP50-95(B)"
        if key in df.columns and len(df) > 0:
            best_idx = int(df[key].idxmax())
            best_row = df.iloc[best_idx]
            metrics["best_epoch"] = int(best_row.get("epoch", best_idx + 1))
            metrics["best_val_mAP50_95"] = float(best_row[key])
            if "metrics/mAP50(B)" in df.columns:
                metrics["best_val_mAP50"] = float(best_row["metrics/mAP50(B)"])
            if "metrics/precision(B)" in df.columns:
                metrics["best_val_precision"] = float(best_row["metrics/precision(B)"])
            if "metrics/recall(B)" in df.columns:
                metrics["best_val_recall"] = float(best_row["metrics/recall(B)"])
    return metrics


def load_metadata_context():
    ctx = {"dataset_license": "MIT License (pkdarabi/solarpanel)", "frozen_test_sha256": None}
    if AUDIT_JSON.exists():
        a = json.loads(AUDIT_JSON.read_text())
        ctx["dataset_license"] = a.get("dataset", {}).get("dataset_license", ctx["dataset_license"])
    if SPLIT_JSON.exists():
        s = json.loads(SPLIT_JSON.read_text())
        ctx["frozen_test_sha256"] = s.get("clean_dataset", {}).get("frozen_test_sha256")
    return ctx


def build_parser():
    ap = argparse.ArgumentParser(description="Train Track A thermal solar fault detector (Ultralytics YOLO).")
    ap.add_argument("--preset", choices=sorted(PRESETS.keys()), default="p2_alt_scale_640")
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--data", default=str(DEFAULT_DATA_YAML))
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--save-period", type=int, default=10)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    return ap


def main():
    args = build_parser().parse_args()
    preset_cfg = dict(PRESETS[args.preset])
    if args.imgsz is not None:
        preset_cfg["imgsz"] = args.imgsz
    if "," in str(args.device):
        print(
            "WARNING: Multi-GPU DDP (--device 0,1) frequently fails or hangs inside Kaggle notebook cells. "
            "Prefer running separate single-GPU jobs (--device 0 and --device 1) in parallel.",
            flush=True,
        )
    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Clean data.yaml not found at {data_path}.")

    model_stem = Path(args.model).stem
    run_name = args.run_name or f"{args.preset}_{model_stem}_s{args.seed}"
    save_dir = RUNS_DIR / run_name
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    ms_val = coerce_multi_scale(preset_cfg["multi_scale"])
    train_kwargs = {
        "data": str(data_path),
        "epochs": args.epochs,
        "imgsz": preset_cfg["imgsz"],
        "batch": args.batch,
        "device": args.device,
        "workers": args.workers,
        "seed": args.seed,
        "deterministic": True,
        "patience": args.patience,
        "save": True,
        "save_period": args.save_period,
        "project": str(RUNS_DIR),
        "name": run_name,
        "exist_ok": True,
        "scale": preset_cfg["scale"],
        "mosaic": preset_cfg["mosaic"],
        "hsv_v": preset_cfg["hsv_v"],
        "fliplr": preset_cfg["fliplr"],
        "flipud": preset_cfg["flipud"],
        "close_mosaic": preset_cfg["close_mosaic"],
        "val": True,
        "plots": True,
    }
    if ms_val is not None:
        train_kwargs["multi_scale"] = ms_val

    print("=== TRAIN CONFIGURATION ===", flush=True)
    print(json.dumps({"model": args.model, "preset": args.preset, "resume": args.resume, **train_kwargs}, indent=2), flush=True)
    if args.dry_run:
        print("Dry run complete. Exiting without training.", flush=True)
        return

    t0 = time.time()
    if args.resume:
        last_pt = save_dir / "weights" / "last.pt"
        if not last_pt.exists():
            raise FileNotFoundError(f"--resume requested, but checkpoint not found at {last_pt}")
        model = YOLO(str(last_pt))
        results = model.train(resume=True)
    else:
        model = YOLO(args.model)
        results = model.train(**train_kwargs)

    elapsed_s = round(time.time() - t0, 1)
    best_pt = save_dir / "weights" / "best.pt"
    val_metrics = parse_best_val_metrics(save_dir, results)
    meta_ctx = load_metadata_context()

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_name": run_name,
        "preset": args.preset,
        "model": args.model,
        "seed": args.seed,
        "device": str(args.device),
        "resumed": args.resume,
        "elapsed_sec": elapsed_s,
        "best_weights": str(best_pt) if best_pt.exists() else None,
        "val_metrics": val_metrics,
        "train_kwargs": train_kwargs,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "ultralytics": ultralytics.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        },
        "dataset_license": meta_ctx["dataset_license"],
        "frozen_test_sha256": meta_ctx["frozen_test_sha256"],
    }
    (save_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
    with open(REPORTS_DIR / "train_runs.jsonl", "a") as f:
        f.write(json.dumps(summary) + "\n")
    print(f"\n=== RUN SUMMARY ===\nRun: {run_name} | Elapsed: {elapsed_s}s | Best weights: {summary['best_weights']}", flush=True)
    print("Best validation metrics:", json.dumps(val_metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
