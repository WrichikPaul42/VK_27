# SolarScan ML

Training and evaluation repository for the SolarScan C13 sensor model pipeline.

## Layout

- `configs/`: base training settings, C13 sensor configuration, and hardware hook templates.
- `src/`: data preparation, dataset, training, simulation, evaluation, and ONNX export utilities.
- `solarscan/`: integration point for the existing SolarScan pipeline and dashboard.
- `data/`: local datasets and generated artifacts (git-ignored).
- `reports/`: metrics, plots, and exported models (git-ignored).

## Getting started

Create a virtual environment and install the dependencies used by the scripts in `src/`.
The module entry points provide `--help` documentation.

```bash
cd solarscan-ml
python -m src.data_prep --help
```
