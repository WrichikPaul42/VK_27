# System Limitations & Honest Claim Boundary

**Claim Boundary:** Validated on public thermal data (`pkdarabi/solarpanel`, MIT license) with leak-free, group-disjoint splits (`1717 train / 342 val / 342 test`). Skydroid C13 hardware validation and cross-site generalization are pending.

## Key Limitations (Plain-Language Summary)

1. **No Site IDs — Cross-Site Generalization Is Unmeasured**
   The public dataset does not include site, date, ambient temperature, or solar irradiance metadata. Although duplicate/augmented clones and visual scene groups were separated across splits, performance on an unseen solar farm with different racking, background soil/roofing, or weather conditions has not been measured yet.

2. **Zero Real Skydroid C13 Footage & Uncalibrated Intrinsics**
   No real thermal frames from the target Skydroid C13 camera (8-bit White-Hot grayscale with auto-gain control and H.265 video compression) have been collected or tested yet. Camera intrinsics (`640x512`, `12 um` pixel pitch, `9.1 mm` focal length, ~`45.8 deg` pinhole HFOV) are spec-only and require lab calibration to measure lens distortion and true FOV.

3. **Altitude Robustness Is Only a Proxy**
   The training dataset has no flight altitude or Ground Sample Distance (GSD) metadata, so its native GSD is unknown (`"gsd_basis": "C13 spec, dataset GSD unknown"`). The Task 1e scale-factor test (`0.5x–1.3x`) is a pixel-size proxy rather than a real altitude measurement, and the SAHI switching threshold in `configs/sensor_c13.yaml` is a heuristic until real multi-altitude flights are flown.

4. **Rare Classes Have Too Few Samples for Reliable Numbers**
   Rare fault categories — specifically `StringReversedPolarity` (`n=3` test instances, `11` val, `35` train) — have too few examples for tight precision, recall, or AP estimates. Their 95% image-level bootstrap confidence intervals are wide and their detections are routed to `Review` priority for mandatory human inspection.

5. **RGB Cross-Check Is Unvalidated on Drone Imagery**
   The Track B RGB soiling classifier (`MobileNetV3-Small`) is trained on close-up ground photographs (`pythonafroz/solar-panel-images`), not 18 m AGL drone RGB frames. For this reason, it never auto-downgrades a thermal alert and only appends an advisory note (`"possible soiling: clean, then re-survey to confirm"`).

6. **Position Accuracy Depends on GNSS & Is Tested in Simulation Only**
   Ground projection assumes a flat ground plane and is sensitive to drone GNSS bias, gimbal/IMU attitude errors, and elevated tilted-panel parallax. A systematic GNSS offset cannot average out across frames without a ground-control point (GCP) or known panel layout anchor. In the Option B synthetic simulation (`Simulated pipeline integration test, not field validation`), a 1.40 m GNSS bias produced 1.393 m unanchored median error and 0.037 m median error after GCP anchoring.

7. **Post-Audit Addition of `p4_palette_robust` Adds Slight Validation Selection Risk**
   `p4_palette_robust` was formally registered in `PROTOCOL_ADDENDUM.md` after the Task 1b palette audit (before any `test` evaluation). Adding a fourth candidate preset slightly increases the risk of overfitting model selection to the validation split.

8. **Non-Radiometric Triage Only & Detector License Note**
   Because the Skydroid C13 thermal stream is 8-bit non-radiometric, this pipeline does not measure absolute temperatures or numeric power-loss percentages and never issues automatic replacement verdicts. Every output is framed as `"Suggested triage for human review (operator policy)"`. Note also that Ultralytics YOLO is AGPL-3.0 licensed; `--model` is kept configurable for swapping to an Apache-2.0 detector (e.g., RT-DETR) if commercial closed-source deployment is required.

## Protocol & Statistical Disclosures (Phase 1.4 Audit)

- **Timing of `p4_palette_robust` Addition:** `PROTOCOL_ADDENDUM.md` was committed at `2026-12-19T18:19:13Z` after earlier `p1–p3` Stage 1 validation scores had been observed prior to a container reset. Although `p4` was committed before any `test` evaluation and all four presets (`p1–p4`) were re-screened cleanly on `seed=42` in Stage 1, this ordering introduces a small validation selection-bias risk and is disclosed transparently here.
- **Simulation Scope (`sim_flight_test.py` Option B & `sim_sensitivity.py`):** The initial Option B test shares the same flat-ground pinhole projection model between simulator and pipeline. Those results (`0.0375 m` GCP-anchored median error, `0.00` confirmed false alarms/100 panels) verify **geometry and clustering self-consistency**, not real-world localization accuracy. In the subsequent non-circular mismatched-error sensitivity suite (`reports/sim_sensitivity/sensitivity_report.json`), **gimbal pitch bias (`1.5°` → `0.509 m` median error, `12` duplicate clusters)** and **video–telemetry timestamp lag (`150 ms` → `0.447 m` median error, `8` duplicate clusters)** dominated over terrain slope + panel tilt (`0.114 m`), altitude error (`0.064 m`), and focal/distortion error (`0.026 m`), while combined errors reached `0.620 m` median (`19` duplicate clusters, `6` confirmed false alarms). This directly motivates prioritizing shutter-sync and gimbal calibration first in `C13_FIELD_PROTOCOL.md`.
- **Test-Set Statistical Noise Floor:** With `342` held-out test images (and `n=3` test instances for `StringReversedPolarity`), mAP differences under ~`1.0` point (`0.010`) between presets fall within statistical sampling noise and should not be over-interpreted.
- **Pixel-Level Test Lock:** In addition to `splits/frozen_test.csv` (`SHA-256: 21fe19fd79f37951e1ab08eac78552f545deff6323bf41e3977badadbf8885ad`), all `342` test image pixel payloads are locked in `splits/frozen_test_images.sha256` (`SHA-256: be7b5d32c6d9d9ba830d4ed7389cf71d0f05fdbff385ad25ba2d1024e5f6baa2`).
