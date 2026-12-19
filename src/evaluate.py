"""Stress sweeps, PR curves, and confusion matrices."""

import argparse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="reports")
    return parser


def main() -> None:
    build_parser().parse_args()
    raise NotImplementedError("Implement stress sweeps and evaluation reports")


if __name__ == "__main__":
    main()
