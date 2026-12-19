"""Dataset and preprocessing utilities for RGB + thermal inputs."""

import argparse
import json
from pathlib import Path
from typing import Any

import yaml


class RealFlightLoader:
    """Stub loader for real C13 flight recordings (RGB + thermal + hardware hooks)."""

    def __init__(
        self,
        sensor_config_path: str | Path = "configs/c13_sensor.yaml",
        calib_path: str | Path | None = None,
        layout_path: str | Path | None = None,
    ) -> None:
        self.sensor_config_path = Path(sensor_config_path)
        with self.sensor_config_path.open("r", encoding="utf-8") as f:
            self.sensor_config: dict[str, Any] = yaml.safe_load(f)

        hooks = self.sensor_config.get("hardware_hooks", {})
        self.calib_path = Path(calib_path or hooks.get("calibration", "configs/hardware_hooks/calib.json"))
        self.layout_path = Path(layout_path or hooks.get("layout", "configs/hardware_hooks/layout.json"))

        self.calib: dict[str, Any] = self._load_json(self.calib_path)
        self.layout: dict[str, Any] = self._load_json(self.layout_path)

    @staticmethod
    def _load_json(path: Path) -> dict[str, Any]:
        if not path.exists():
            return {}
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def load_flight(self, flight_dir: str | Path) -> list[dict[str, Any]]:
        """Load synchronized RGB/thermal frames and telemetry from a real flight directory."""
        raise NotImplementedError(
            f"RealFlightLoader.load_flight is a stub; implement ingestion for {flight_dir}"
        )

    def align_rgb_to_thermal(self, rgb_frame: Any) -> Any:
        """Warp an RGB frame into thermal coordinates using calib['H']."""
        raise NotImplementedError("RealFlightLoader.align_rgb_to_thermal is a stub")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--config", default="configs/base.yaml")
    return parser


def main() -> None:
    build_parser().parse_args()
    raise NotImplementedError("Implement 2-channel preprocessing and AGC augmentations")


if __name__ == "__main__":
    main()
