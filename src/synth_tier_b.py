"""Orthomosaic and drone flight video simulation."""

import argparse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orthomosaic", help="Source orthomosaic")
    parser.add_argument("--output", default="data/synth_tier_b")
    return parser


def main() -> None:
    build_parser().parse_args()
    raise NotImplementedError("Implement orthomosaic and drone flight simulation")


if __name__ == "__main__":
    main()
