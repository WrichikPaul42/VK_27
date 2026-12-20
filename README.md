# SolarScan ML — Thermal Solar Panel Inspection Pipeline

**Leak-free, reproducible thermal anomaly detection, georeferencing, and human-in-the-loop triage core for UAV solar farm inspection.**

> **Scope & Claim Boundary**  
> Validated on **public non-radiometric thermal data only**. Skydroid C13 hardware field validation, lens/gimbal calibration, and cross-site generalization are pending (see [`C13_FIELD_PROTOCOL.md`](C13_FIELD_PROTOCOL.md) and [`LIMITATIONS.md`](LIMITATIONS.md)).  
> - **No radiometric claims:** Outputs are relative thermal anomaly detections and suggested human-review triage actions—not calibrated temperatures (°C) or power-loss percentages.  
> - **System boundary:** This repository delivers the verified ML, georeferencing, and triage core. Full SolarScan dashboard integration is the next milestone; any end-to-end map/UI run is a **simulated pipeline integration test**, not field validation.

---

## Key Results (Locked Reports)

### 1. Held-Out Test Performance (`n = 342`, `imgsz = 640`)
Evaluated once on the pixel-hashed, group-disjoint frozen test set (`reports/TEST_EVAL_DONE.lock`) using the shipped **`p4_palette_robust` (`yolo11s`, `seed=42`)** checkpoint.

| Metric | Value | 95% Confidence Interval / Notes |
| :--- | :---: | :--- |
| **mAP50-95** | **0.4891** | `[0.4387, 0.5654]` (vs. 3-seed `val` mean `0.4913 ± 0.0054`) |
| **mAP50** | **0.6952** | `[0.6212, 0.7954]` |
| **Micro F1** | **0.6889** | Multi-class test evaluation |
| **Class-Agnostic Detection (`IoU@0.50`)** | **F1 = 0.7597** | Precision `0.7776` / Recall `0.7427` at frozen `conf_action = 0.33` |
| **Fault-Containing Frame Recall** | **310 / 342** | `90.64%` (`0` empty frames in test; negative-frame FA rate measured on `val` crops only) |

* **Rare-class caution:** `StringReversedPolarity` has only `n = 3` instances in `test`; per-class numbers for it are anecdotal and routed to manual review.
* **Settled design decisions:**
  * **Resolution:** Shipped and evaluated on `test` at `imgsz = 640` only. `imgsz = 960` outperformed `640` and SAHI on the `0.5×` `val` scale proxy, but was **not** evaluated on `test`.
  * **Model selection:** `p4_palette_robust` was added via [`PROTOCOL_ADDENDUM.md`](PROTOCOL_ADDENDUM.md) after earlier `p1–p3` `val` runs were observed (disclosed). All presets were re-screened across 3 seeds; `p4` led `p1_baseline_640` (`0.4883 ± 0.0040`) outright on 3-seed `val` mean, so no tie-break reference test run was required. `seed=42` was shipped as the best-scoring `val` seed.

### 2. Simulated C13 Degradation & Palette Robustness (`val`)
| Validation Split | `p1_baseline_640` | `p4_palette_robust` | Note |
| :--- | :---: | :---: | :--- |
| Clean `val` | `0.4950` | **`0.4983`** | No clean-set regression |
| C13-Degraded `val` (AGC + H.265) | `0.4553` | **`0.4708`** | Simulated degradation only |
| False-Color Palette `val` | `0.0004` | **`0.4724`** | Palette invariance under augmentation |

### 3. Edge Export & Latency Proxy (`reports/edge_export_report.json`)
* **Artifact:** `best.onnx` (`opset 17`, `36.18 MB`) — hosted in [GitHub Releases (`v1.0.1-public-validated`)](https://github.com/WrichikPaul42/VK_27/releases/tag/v1.0.1-public-validated).
* **ONNX / PyTorch Parity:** `43 / 43` matched detections across `20` `val` images (`mean IoU = 1.0`, `max conf diff = 1e-6`).
* **CPU Latency *(estimated proxy for Jetson, not measured on Jetson)*:** `130.8 ms` ONNX (`640`) vs. `150.9 ms` PyTorch (`640`), `310.3 ms` PyTorch (`960`), `770.5 ms` 6-slice SAHI.

### 4. Non-Circular Localization Sensitivity (`18 m` Simulated Flight)
Injected geometric and timing errors in `reports/sim_sensitivity/sensitivity_report.json` (`12/12` recall across all scenarios; nominal anchored geometry self-consistency `0.037 m` is **not** field accuracy):

| Rank | Injected Error Scenario | Median Error (m) | Key Operational Impact |
| :---: | :--- | :---: | :--- |
| 1 | **Combined all errors** | **0.6197** | `P90: 1.1597 m`, `max: 1.2559 m`; `19` duplicates, `6` confirmed FAs |
| 2 | **Gimbal pitch bias (`1.5°`)** | **0.5090** | `12` duplicate clusters across opposing passes |
| 3 | **Timestamp offset (`150 ms`)** | **0.4467** | `8` duplicate clusters along-track |
| 4 | Terrain slope (`5°`) + `1 m` panel | 0.1141 | Moderate nadir projection shift |
| 5 | Altitude error (`+1.0 m`) | 0.0643 | Minor scale shift |
| 6 | Repeated reflections + misses | 0.0328 | Minimal localization drift |
| 7 | Nominal baseline | 0.0319 | Simulator baseline |
| 8 | Focal (`+3%`) + distortion | 0.0263 | Negligible vs. gimbal & sync errors |

*Takeaway:* Gimbal bias and video–telemetry timestamp lag dominate localization error—which is why lab sync and gimbal calibration are Gate 1 in [`C13_FIELD_PROTOCOL.md`](C13_FIELD_PROTOCOL.md). Outputs are **ground-coordinate estimates** (panel IDs require a site layout file).

---

## Repository Structure

```text
.
├── configs/                 # C13 sensor geometry (sensor_c13.yaml) & triage rules (remediation.yaml)
├── reports/                 # Locked JSON metrics, TEST_EVAL_DONE.lock, sensitivity & sim flight outputs
├── scripts/                 # Read-only release verifier (verify_release.py)
├── splits/                  # Frozen test split CSV & SHA-256 image manifest
├── src/                     # Inference CLI (inspect_panel.py), georef, flight simulator, eval/export
├── tests/                   # Portable pipeline unit & contract tests (test_pipeline.py)
├── C13_FIELD_PROTOCOL.md    # Hardware calibration, Flight A adaptation, and held-out Flight B plan
├── LIMITATIONS.md           # Full disclosure of dataset, simulation, RGB-head, and edge caveats
├── PROTOCOL_ADDENDUM.md     # Pre-registered addendum documenting p4 addition and selection rules
└── requirements.txt         # Python dependencies
