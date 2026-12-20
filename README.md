# SolarScan ML (`solarscan-ml`)

Thermal & RGB solar panel fault inspection, triage, and georeferencing pipeline targeting the **Skydroid C13** dual-sensor payload.

> **Claim Boundary:** Validated on public thermal data (`pkdarabi/solarpanel`, MIT license) with leak-free, group-disjoint splits (`1717 train / 342 val / 342 test`) and simulated flight integration tests. Real Skydroid C13 hardware flights and cross-site generalization are pending (see [C13_FIELD_PROTOCOL.md](C13_FIELD_PROTOCOL.md) and [LIMITATIONS.md](LIMITATIONS.md)).

---

## Repository Layout

- `configs/`:
  - `c13_sensor.yaml` — single source of truth for C13 thermal (`640x512`, `12.0 um`, `9.1 mm`, `8-bit white_hot`), RGB (`1280x720` RTSP / `2880x1620` SD, `77.4°` HFOV), and flight defaults (`18.0 m` AGL, `-80.0°` gimbal pitch).
  - `sensor_c13.yaml` — runtime GSD / SAHI switching parameters.
  - `remediation.yaml` — 8-class fault taxonomy, severity, and triage policy.
  - `hardware_hooks/` — `calib.json` (intrinsics + identity homography `H`) and `layout.json` (array/row/col schema) placeholders.
  - `base.yaml` — base training hyperparameters.
- `src/`:
  - `inspect_panel.py` — height-aware thermal inspection CLI (GSD switching, optional Track B RGB soiling cross-check, JSON triage output).
  - `evaluate.py`, `audit_val_diagnostics.py`, `phase2_val_diagnostics.py` — evaluation, threshold calibration, and C13 degradation diagnostics.
  - `train.py`, `train_p4.py`, `train_rgb.py`, `palette_augs.py` — YOLO11s (`p4_palette_robust`) and MobileNetV3-Small RGB training pipelines.
  - `export_edge.py` — ONNX export (`opset 17`) with PyTorch-vs-ONNX parity verification and CPU latency proxy benchmarking.
  - `georef.py`, `sim_flight_test.py`, `sim_sensitivity.py` — flat-ground pinhole georeferencing, Option B synthetic flight test, and mismatched-error sensitivity suite.
  - `dataset.py` — `RealFlightLoader` stub for real C13 flight ingestion.
- `splits/`: frozen split manifests (`frozen_test.csv` and `frozen_test_images.sha256`).
- `reports/`: locked evaluation JSONs, `TEST_EVAL_DONE.lock`, confusion matrices, and simulation outputs.
- `scripts/verify_release.py`: read-only release integrity check (hashes, locks, git hygiene, `pytest`).
- `tests/test_pipeline.py`: unit and integration tests for geometry, triage, splits, and CLI self-test.

---

## Verified Baseline Results

### 1. Held-Out Public Thermal Test (`n = 342`, `imgsz = 640`, `p4_palette_robust` `yolo11s` `seed=42`)
- **Detection (`reports/eval_test.json`):** `mAP50 = 0.6952` (`95% CI [0.6212, 0.7954]`), `mAP50-95 = 0.4891` (`95% CI [0.4387, 0.5654]`).
- **Operational (`reports/eval_test_operational.json`, frozen `val` `conf_action=0.33`, `conf_uncertain=0.05`):**
  - Class-agnostic fault detection (`IoU@0.50`): `F1 = 0.7597` (`P = 0.7776`, `R = 0.7427`).
  - Fault-containing frame recall: `310/342` (`90.64%`). (`0` empty frames in `test`; negative-frame false-alarm rate is measured on `val` no-GT crops only.)
- **C13 Degradation Diagnostic on `val` (`reports/phase2_val_diagnostics.json`):**
  - Clean `val`: `p4` `0.4983` vs. `p1` `0.4950` `mAP50-95`.
  - Simulated C13 AGC + compression + blur: `p4` `0.4708` vs. `p1` `0.4553`.
  - False-color palette shift: `p4` `0.4724` vs. `p1` `0.0004`.

### 2. Edge Export & Auxiliary RGB Head
- **ONNX Export (`reports/edge_export_report.json`):** `36.18 MB` (`opset 17`), `43/43` parity match (`mean_matched_iou = 1.0`, `max_abs_conf_diff = 1e-6`). CPU latency proxy: `130.8 ms` ONNX vs. `150.9 ms` PyTorch (`640`); TensorRT FP16 profiling on Jetson is pending.
- **Track B RGB Soiling Classifier (`reports/eval_track_b_rgb.json`):** `mobilenetv3_small_100` trained on close-up ground photos (`test macro-F1 = 0.6547`, `n = 105`). Unvalidated at `18 m` drone GSD; advisory only and never downgrades thermal alerts.

### 3. Simulated Flight & Localization Sensitivity (`18 m` AGL, `12` known faults)
- **Option B (`reports/sim_flight_option_b/sim_flight_report.json`):** `12/12` recall; `1.3928 m` unanchored median error (`1.40 m` injected GNSS bias) → `0.0375 m` GCP-anchored median error (`0.00` confirmed false alarms/100 panels). *Self-consistency check; not field validation.*
- **Mismatched-Error Sensitivity (`reports/sim_sensitivity/sensitivity_report.json`):**
  - Dominant single errors: **gimbal pitch bias (`1.5°`)** → `0.509 m` median error, `12` duplicate clusters; **timestamp lag (`150 ms`)** → `0.447 m` median error, `8` duplicate clusters.
  - Terrain slope (`5°`) + `1 m` panel: `0.114 m`; altitude error (`+1.0 m`): `0.064 m`; focal (`+3%`) + distortion / baseline: `0.026–0.032 m`.
  - Combined all errors: `0.620 m` median (`p90: 1.160 m`, `max: 1.256 m`), `19` duplicate clusters, `6` confirmed false alarms.

---

## Running the Model

### 1. Environment Setup
From the `solarscan-ml/` directory:
```bash
cd solarscan-ml
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Model Weights
Trained weights are kept outside git (e.g., `../solar_inspect_weights/`):
- `../solar_inspect_weights/best.pt` — PyTorch YOLO11s (`p4_palette_robust`, `seed=42`)
- `../solar_inspect_weights/best.onnx` — Exported ONNX model (`opset 17`)

### 3. Run Inference on a Thermal Image (`src/inspect_panel.py`)
Run the built-in self-test (no image or weights required):
```bash
python -m src.inspect_panel --self-test
```

Run height-aware inspection on a single thermal frame at `18 m` AGL (use a `val` image for demos; do not re-tune or cherry-pick on `frozen_test`):
```bash
python -m src.inspect_panel \
  --image <path/to/thermal_val_image.jpg> \
  --altitude-m 18.0 \
  --weights ../solar_inspect_weights/best.pt \
  --conf-action 0.33 \
  --conf-uncertain 0.05 \
  --out-dir reports/inspect_live_demo
```
Optional flags:
- `--rgb-image <path>` and `--rgb-weights <path/to/best_rgb.pt>`: run advisory Track B RGB soiling cross-check.
- `--device cpu` or `--device 0`: select inference device.

### 4. Run Release Verification & Tests
```bash
python scripts/verify_release.py --weights-dir ../solar_inspect_weights
pytest -q tests/test_pipeline.py
```

### 5. Run Georeferencing Simulations
```bash
python -m src.sim_flight_test
python -m src.sim_sensitivity
```

---

## Next Hardware Gates

See [C13_FIELD_PROTOCOL.md](C13_FIELD_PROTOCOL.md) for the staged transition to Skydroid C13 hardware:
1. **Lab Calibration:** Heated target intrinsics/distortion (`calib.json`) + LED/shutter-sync video-to-MAVLink timestamp offset.
2. **Flight A (Adaptation & Calibration):** `18 m` AGL survey with GCPs, `100–200` labeled C13 frames, head-only adaptation, and `val` threshold recalibration.
3. **Flight B (Held-Out Field Test):** One-time field acceptance evaluation on a disjoint block/day.
