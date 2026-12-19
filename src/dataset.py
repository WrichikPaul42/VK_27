"""Dataset and preprocessing utilities for RGB + thermal inputs."""

import argparse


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
