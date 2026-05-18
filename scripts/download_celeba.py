from __future__ import annotations

import argparse
from pathlib import Path

from torchvision.datasets import CelebA


def parse_args():
    parser = argparse.ArgumentParser(
        description="Download the official CelebA files through torchvision."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/raw_celeba"),
        help="Root directory passed to torchvision.datasets.CelebA.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    args.root.mkdir(parents=True, exist_ok=True)

    print(f"Downloading CelebA into {args.root} ...")
    CelebA(root=str(args.root), split="all", target_type="identity", download=True)

    celeba_dir = args.root / "celeba"
    images_dir = celeba_dir / "img_align_celeba"
    identity_file = celeba_dir / "identity_CelebA.txt"

    print("CelebA download complete.")
    print(f"Images dir: {images_dir}")
    print(f"Identity file: {identity_file}")


if __name__ == "__main__":
    main()
