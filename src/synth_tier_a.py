"""Crop-level C13 physics simulation."""

import argparse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--output", default="data/synth_tier_a")
    return parser


def main() -> None:
    build_parser().parse_args()
    raise NotImplementedError("Implement crop-level C13 physics synthesis")


if __name__ == "__main__":
    main()
