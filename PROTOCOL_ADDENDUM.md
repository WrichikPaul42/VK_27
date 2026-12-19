# Protocol Addendum (Course-Correction Lock)

- **Committed UTC Timestamp:** `2026-12-19T18:19:13Z`
- **Status:** All rules below are committed and hashed before any new audit, `p4_palette_robust` training run, or simulated flight test is executed.
- **Honest Claim Boundary:** Validated on public thermal data (`pkdarabi/solarpanel`, MIT license) with leak-free, group-disjoint splits. Skydroid C13 field validation and cross-site generalization are pending.

## 1. Locked Prior Work (Do Not Modify or Re-Run)
- Clean group-disjoint splits: `1,717 train / 342 val / 342 test` (`2,401` unique images across `2,395` scene groups).
- Original `frozen_test.csv` SHA-256: `21fe19fd79f37951e1ab08eac78552f545deff6323bf41e3977badadbf8885ad`
- Existing training presets: `p1_baseline_640`, `p2_alt_scale_640`, `p3_alt_scale_800`.
- Existing `evaluate.py` rules: `conf_action` and `conf_uncertain` tuned on `val` only; `test` evaluated once per declared model with per-class P/R/AP, confusion matrix, and 1,000 image-level bootstrap 95% CIs.

## 2. Task 1a — Clone Audit & Pre-Registered Leakage Remediation
- Task 1a may read `test` image hashes and pixel values **strictly for duplicate/leakage verification** (zero model inference, zero metrics, zero tuning).
- **Pre-registered remediation if any `test` image is confirmed as a near-copy of a `train` image:**
  1. Remove the leaking image(s) from `test` only — **never** move them into `train` or `val`.
  2. Log all removed filenames and cluster evidence in `reports/audit_clones.json`.
  3. Compute the new SHA-256 for the updated `frozen_test.csv` and record **both** old and new hashes in Section 7 below.
- The 10 visual pair grids exist solely to verify duplicates and never feed detector tuning decisions.

## 3. Task 1d(i) — No-GT Validation Crops False-Alarm Caveats
- Because `val` contains only 1 empty (0-box) image, Task 1d(i) evaluates that empty image plus 50–100 sub-crops sampled from `val` images with **zero ground-truth box overlap and a 20 px safety margin** around all GT boxes.
- These crops must be labeled **"no-GT val crops"** (never "guaranteed healthy"), because annotator misses are possible; detections represent an **upper bound** on false alarms and a sample must be visually inspected.
- Crops are evaluated at **native resolution** (not upscaled to 640 px) so object scale is preserved.
- Because `conf_action` and `conf_uncertain` are tuned on `val`, false-alarm counts on `val` are **optimistic / in-sample** for those thresholds and must be reported as such.

## 4. Task 1b — Formal Addition of `p4_palette_robust`
- `p4_palette_robust` is formally added as a fourth candidate preset before any `p4` run starts and before `test` is evaluated.
- **Procedure:** Follows the identical Stage 1 (`seed=42`) and Stage 2 (`seeds 42, 100, 2026`) protocol and the same primary selection metric (`mean val mAP50-95`).
- **Pre-registered deployment tie-break:** If `p4_palette_robust`'s 3-seed mean `val mAP50-95` is within **0.010** (1.0 mAP50-95 point on the 0–100 scale) of the best of `p1–p3`, `p4_palette_robust` is preferred for deployment because it is the only preset trained for the target White-Hot/AGC/H.265 domain.
- **Test evaluation cap:** Exactly **one** `test` evaluation for the final declared winner and, if different, **one** reference `test` evaluation for the best of `p1–p3`. No other checkpoints are evaluated on `test`.
- **Overfitting disclosure:** Adding a 4th preset after palette audits slightly increases validation selection optimism; this must be stated plainly in `LIMITATIONS.md`.
- **Scheduling:** `p4_palette_robust` is scheduled so it does not delay already-queued Stage 2 runs.

## 5. Task 2 — Height-Aware SAHI Heuristic
- Expected GSD is computed from Skydroid C13 specs: `GSD = (12e-6 / 9.1e-3) * altitude_m`.
- Expected pixel sizes are estimated for a single solar cell (`0.15 m`) and module (`2.27 m x 1.13 m`).
- The pixel threshold that switches from standard inference to SAHI sliced inference is chosen from the Task 1e `val` scale-proxy curve, stored in `configs/sensor_c13.yaml`, documented as a **heuristic**, and paired with `"gsd_basis": "C13 spec, dataset GSD unknown"` in every JSON report.

## 6. Task 4 — Simulated Pipeline Integration Test (Pass/Fail Gates)
- Every output is labeled: **"Simulated pipeline integration test, not field validation"**.
- `test` images are **never** used in any simulation.
- **Primary Scored Test (Option B — Decides Pass/Fail):** Procedural synthetic ground canvas with 12 known fault locations and injected detections (with realistic pixel noise) at 18 m AGL, 3.5 m/s, 10 Hz telemetry, +/- 2 deg pitch/roll wobble, +/- 1.5 deg yaw jitter, and a constant 1.4 m GNSS bias.
  - **Gate B1 (Unanchored Position Error):** Reported honestly without bias removal. Expected median error near the injected 1.4 m GNSS bias; pass requires unanchored median error within `[0.90 m, 1.90 m]`.
  - **Gate B2 (Anchored Position Error):** After anchoring to a known reference (ground-control point or layout match), **median position error < 0.50 m**.
  - **Gate B3 (De-duplication):** **0 duplicate confirmed clusters** per known fault.
  - **Gate B4 (Confirmed Recall):** **>= 11 / 12 (>= 91.7%)** of known injected faults confirmed.
  - **Gate B5 (False Alarms):** **< 5 false alarms per 100 panels**.
- **Secondary Unscored Smoke Test (Option A — Integration Sanity Only):** Val-tile mosaic passed through the real thermal detector and `georef.py`. Reported separately and **excluded from pass/fail gates**.

## 7. Frozen Test Hash Changelog
- **Initial frozen_test.csv SHA-256 (Step 2):** `21fe19fd79f37951e1ab08eac78552f545deff6323bf41e3977badadbf8885ad`
- **Post-Task-1a frozen_test.csv SHA-256:** *(Unchanged unless Task 1a detects train-to-test near-copy leakage and executes Rule 2 above.)*

## Pre-Test Registration (Locked Before One-Time Test Evaluation)

- **Committed UTC:** `2026-12-19T22:31:53.168778+00:00`
- **Winning Preset & Checkpoint:** `p4_palette_robust` won Stage 2 outright on 3-seed `val` mean `mAP50-95` (`0.4913 +/- 0.0054` across seeds `[42, 100, 2026]` vs. `p1_baseline_640` `0.4883 +/- 0.0040`; tie-break not triggered, so no reference `p1–p3` test run is required). Shipped checkpoint: `runs/p4_palette_robust_yolo11s_s42/weights/best.pt` (highest `val` seed per `evaluate.py --mode select`).
- **Locked Test Inference Setting:** `imgsz=640` (native-frame deployment setting). The `imgsz=960` vs. SAHI comparison was measured on a `0.5x` `2x2` `val`-grid proxy and is retained as a high-altitude diagnostic; native `test` evaluation runs at `imgsz=640`.
- **Frozen Validation Thresholds:** `conf_action=0.33`, `conf_uncertain=0.05` (from `reports/val_thresholds.json`).
- **Pre-Registered Operational Test Metrics:**
  1. Class-agnostic fault detection `Precision / Recall / F1` at `IoU=0.50` and frozen `conf_action`.
  2. Image-level **recall of fault-containing frames only** (image-level precision/F1 are excluded on `test` because `test` has ~1 empty frame, making image-level P/F1 degenerate; negative-frame false-alarm rates are reported strictly on the `val` `no-GT` crop experiment).
- **Wording Discipline:** `p4_palette_robust` is no worse on clean `val` and more robust to simulated C13-style degradation and palette changes; real C13 footage and cross-site generalization remain pending.
