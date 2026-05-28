from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch

from benchmark_checkpoints import benchmark_checkpoint
from evaluation.evaluate_pairs import save_outputs
from evaluation.inference import score_pairs
from evaluation.io import read_pairs_csv
from evaluation.metrics import compute_verification_metrics, find_best_threshold
from model_registry import build_model, get_model_spec


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate pretrained FaceNet as a no-finetuning baseline."
    )
    parser.add_argument("--val-pairs-csv", type=Path, default=Path("data/pairs/val_pairs.csv"))
    parser.add_argument("--test-pairs-csv", type=Path, default=Path("data/pairs/test_pairs.csv"))
    parser.add_argument("--experiment-dir", type=Path, default=Path("experiments/facenet"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/facenet"))
    parser.add_argument("--benchmark-runs", type=int, default=200)
    parser.add_argument("--benchmark-warmup", type=int, default=20)
    return parser.parse_args()


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def save_baseline_checkpoint(path: Path, model, spec, validation_metrics) -> None:
    checkpoint = {
        "model_name": "facenet",
        "model_state_dict": model.state_dict(),
        "classes": [],
        "input_size": spec.input_size,
        "embedding_size": spec.embedding_size,
        "validation_metrics": validation_metrics.to_dict(),
        "baseline_type": "pretrained_no_finetuning",
        "pretrained_source": "vggface2",
    }
    torch.save(checkpoint, path)


def save_benchmark_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)


def main():
    args = parse_args()
    spec = get_model_spec("facenet")
    device = select_device()
    print(f"Using device for FaceNet evaluation: {device}")

    model = build_model("facenet")
    model.eval().to(device)

    val_pairs = read_pairs_csv(args.val_pairs_csv)
    val_scores, val_labels = score_pairs(model, val_pairs, spec.input_size, device)
    validation_metrics = find_best_threshold(val_scores, val_labels)
    print(
        "validation threshold={:.4f} accuracy={:.4f} precision={:.4f} recall={:.4f} "
        "f1={:.4f} FAR={:.4f} FRR={:.4f} AUC={:.4f} EER={:.4f}".format(
            validation_metrics.threshold,
            validation_metrics.accuracy,
            validation_metrics.precision,
            validation_metrics.recall,
            validation_metrics.f1,
            validation_metrics.far,
            validation_metrics.frr,
            validation_metrics.roc_auc,
            validation_metrics.eer,
        )
    )

    args.experiment_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.experiment_dir / "best.pt"
    save_baseline_checkpoint(checkpoint_path, model, spec, validation_metrics)
    (args.experiment_dir / "config.json").write_text(
        json.dumps(
            {
                "model": "facenet",
                "mode": "pretrained_baseline_no_finetuning",
                "pretrained_source": "vggface2",
                "val_pairs_csv": str(args.val_pairs_csv),
                "test_pairs_csv": str(args.test_pairs_csv),
                "output_dir": str(args.experiment_dir),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    test_pairs = read_pairs_csv(args.test_pairs_csv)
    test_scores, test_labels = score_pairs(model, test_pairs, spec.input_size, device)
    test_metrics = compute_verification_metrics(
        test_scores,
        test_labels,
        validation_metrics.threshold,
    )
    print(
        "test threshold={:.4f} accuracy={:.4f} precision={:.4f} recall={:.4f} "
        "f1={:.4f} FAR={:.4f} FRR={:.4f} AUC={:.4f} EER={:.4f}".format(
            test_metrics.threshold,
            test_metrics.accuracy,
            test_metrics.precision,
            test_metrics.recall,
            test_metrics.f1,
            test_metrics.far,
            test_metrics.frr,
            test_metrics.roc_auc,
            test_metrics.eer,
        )
    )
    save_outputs(args.results_dir, test_metrics, test_scores, test_labels)

    benchmark_row = benchmark_checkpoint(
        checkpoint_path,
        runs=args.benchmark_runs,
        warmup=args.benchmark_warmup,
    )
    save_benchmark_row(args.results_dir / "benchmark.csv", benchmark_row)

    print(f"Saved checkpoint to {checkpoint_path}")
    print(f"Saved metrics, scores, ROC curve, and benchmark to {args.results_dir}")
    print("Note: this FaceNet result is a pretrained baseline without finetuning.")


if __name__ == "__main__":
    main()
