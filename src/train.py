"""Training, calibration, and threshold tuning."""

import argparse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--val-manifest", required=True)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output", default="reports")
    return parser


def main() -> None:
    build_parser().parse_args()
    raise NotImplementedError("Implement training, calibration, and threshold tuning")


if __name__ == "__main__":
    main()
