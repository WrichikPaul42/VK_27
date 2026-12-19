"""Additive trainer for p4_palette_robust (governed by PROTOCOL_ADDENDUM.md).

Does NOT modify locked src/train.py (p1-p3). Logs to the same reports/train_runs.jsonl
so evaluate.py --mode select ranks p4 alongside p1-p3 under the identical 3-seed metric.
"""
import argparse
import inspect
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import albumentations as A
import pandas as pd
import torch
import ultralytics
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from palette_augs import build_p4_augmentations  # noqa: E402

DEFAULT_DATA_YAML = ROOT / "dataset_clean" / "data.yaml"
ADDENDUM_PATH = ROOT / "PROTOCOL_ADDENDUM.md"
RUNS_DIR = ROOT / "runs"
REPORTS_DIR = ROOT / "reports"
AUDIT_JSON = REPORTS_DIR / "env_and_data_audit.json"
SPLIT_JSON = REPORTS_DIR / "leakage_and_splits.json"

PRESET_NAME = "p4_palette_robust"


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


def check_ultralytics_augmentations_support():
    from ultralytics.data.augment import Albumentations as UltraAlbu
    sig = inspect.signature(UltraAlbu.__init__).parameters
    return "transforms" in sig


def main():
    if not ADDENDUM_PATH.exists():
        raise FileNotFoundError(
            f"Missing {ADDENDUM_PATH}. PROTOCOL_ADDENDUM.md must be committed before running p4_palette_robust."
        )

    ap = argparse.ArgumentParser(description="Train p4_palette_robust thermal detector.")
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--data", default=str(DEFAULT_DATA_YAML))
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="0", help="Single GPU recommended for custom Albumentations workers.")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--save-period", type=int, default=10)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if "," in str(args.device):
        raise ValueError("Run p4_palette_robust on a single GPU (--device 0 or --device 1) to avoid DDP pickling issues.")

    albu_supported = check_ultralytics_augmentations_support()
    if not albu_supported:
        raise RuntimeError(
            f"Installed Ultralytics {ultralytics.__version__} does not expose 'transforms' in Albumentations."
        )

    augs = build_p4_augmentations()
    model_stem = Path(args.model).stem
    run_name = args.run_name or f"{PRESET_NAME}_{model_stem}_s{args.seed}"
    save_dir = RUNS_DIR / run_name
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    train_kwargs = {
        "data": str(args.data),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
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
        "scale": 0.50,
        "mosaic": 1.0,
        "hsv_h": 0.0,
        "hsv_s": 0.0,
        "hsv_v": 0.0,
        "fliplr": 0.5,
        "flipud": 0.5,
        "close_mosaic": 10,
        "val": True,
        "plots": True,
    }

    print("=== p4_palette_robust CONFIGURATION ===", flush=True)
    print(f"Ultralytics: {ultralytics.__version__} | Albumentations: {A.__version__} | custom transforms supported: {albu_supported}", flush=True)
    print(json.dumps({**train_kwargs, "augmentations": [repr(t) for t in augs]}, indent=2), flush=True)

    if args.dry_run:
        print("Dry run complete. Exiting without training.", flush=True)
        return

    t0 = time.time()
    if args.resume:
        last_pt = save_dir / "weights" / "last.pt"
        if not last_pt.exists():
            raise FileNotFoundError(f"Checkpoint not found: {last_pt}")
        model = YOLO(str(last_pt))
        results = model.train(resume=True)
    else:
        model = YOLO(args.model)
        results = model.train(**train_kwargs, augmentations=augs)

    elapsed_s = round(time.time() - t0, 1)
    best_pt = save_dir / "weights" / "best.pt"
    val_metrics = parse_best_val_metrics(save_dir, results)

    dataset_license = "MIT License (pkdarabi/solarpanel)"
    frozen_sha = None
    if AUDIT_JSON.exists():
        dataset_license = json.loads(AUDIT_JSON.read_text()).get("dataset", {}).get("dataset_license", dataset_license)
    if SPLIT_JSON.exists():
        frozen_sha = json.loads(SPLIT_JSON.read_text()).get("clean_dataset", {}).get("frozen_test_sha256")

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_name": run_name,
        "preset": PRESET_NAME,
        "model": args.model,
        "seed": args.seed,
        "device": str(args.device),
        "resumed": args.resume,
        "elapsed_sec": elapsed_s,
        "best_weights": str(best_pt) if best_pt.exists() else None,
        "val_metrics": val_metrics,
        "train_kwargs": {**train_kwargs, "augmentations": [repr(t) for t in augs]},
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "ultralytics": ultralytics.__version__,
            "albumentations": A.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        },
        "dataset_license": dataset_license,
        "frozen_test_sha256": frozen_sha,
    }
    (save_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
    with open(REPORTS_DIR / "train_runs.jsonl", "a") as f:
        f.write(json.dumps(summary) + "\n")

    print(f"\n=== RUN SUMMARY ===\nRun: {run_name} | Elapsed: {elapsed_s}s | Best weights: {summary['best_weights']}", flush=True)
    print("Best validation metrics:", json.dumps(val_metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
