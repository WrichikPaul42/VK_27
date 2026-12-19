"""ONNX export, parity checking, and CPU latency proxy."""

import argparse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="reports/model.onnx")
    parser.add_argument("--latency-runs", type=int, default=100)
    return parser


def main() -> None:
    build_parser().parse_args()
    raise NotImplementedError("Implement ONNX export, parity check, and CPU latency proxy")


if __name__ == "__main__":
    main()
