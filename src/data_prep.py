"""Download, de-duplicate, and create frozen dataset splits."""

import argparse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", help="Dataset source URL or local path")
    parser.add_argument("--output", default="data", help="Output directory")
    parser.add_argument("--dedup-threshold", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=1337)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    raise NotImplementedError("Implement dataset download, near-deduplication, and frozen split creation")


if __name__ == "__main__":
    main()
