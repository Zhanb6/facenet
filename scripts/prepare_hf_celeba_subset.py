from __future__ import annotations

import argparse
import random
import shutil
from collections import defaultdict
from pathlib import Path

from datasets import load_dataset


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build a balanced CelebA subset directly from the Hugging Face mirror."
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-identities", type=int, default=3000)
    parser.add_argument("--images-per-identity", type=int, default=20)
    parser.add_argument("--min-images-per-identity", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.images_per_identity < 2:
        raise ValueError("images_per_identity must be at least 2.")
    if args.min_images_per_identity < args.images_per_identity:
        raise ValueError("min_images_per_identity must be >= images_per_identity.")

    dataset = load_dataset(
        "flwrlabs/celeba",
        "img_align+identity+attr",
        split="train+valid+test",
    )

    rows_by_identity = defaultdict(list)
    for row_index, identity in enumerate(dataset["celeb_id"]):
        rows_by_identity[str(identity)].append(row_index)

    eligible = {
        identity_id: row_indices
        for identity_id, row_indices in rows_by_identity.items()
        if len(row_indices) >= args.min_images_per_identity
    }
    if len(eligible) < args.num_identities:
        raise ValueError(
            f"Requested {args.num_identities} identities, but only {len(eligible)} "
            f"have at least {args.min_images_per_identity} images."
        )

    rng = random.Random(args.seed)
    selected_identity_ids = rng.sample(sorted(eligible), k=args.num_identities)

    if args.output_dir.exists():
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    total_images = 0
    for new_index, identity_id in enumerate(selected_identity_ids, start=1):
        selected_rows = rng.sample(eligible[identity_id], k=args.images_per_identity)
        subset_identity = f"person_{new_index:04d}"
        identity_dir = args.output_dir / subset_identity
        identity_dir.mkdir(parents=True, exist_ok=True)

        for image_index, row_index in enumerate(selected_rows, start=1):
            image = dataset[row_index]["image"].convert("RGB")
            image.save(identity_dir / f"{image_index:03d}.jpg")
            total_images += 1

    print(
        f"Created Hugging Face CelebA subset with {args.num_identities} identities x "
        f"{args.images_per_identity} images = {total_images} images."
    )
    print(f"Subset saved to {args.output_dir}")


if __name__ == "__main__":
    main()
