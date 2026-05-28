from __future__ import annotations

import argparse
import csv
import datetime as dt
import time
from pathlib import Path

import torch
from PIL import Image

from evaluation.io import read_pairs_csv
from model_registry import build_model, get_model_spec
from preprocessing import prepare_face_tensor


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run a fixed-duration inference workload for energy measurements."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--pairs-csv", type=Path, default=Path("data/pairs/test_pairs.csv"))
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--duration-seconds", type=float, default=60.0)
    parser.add_argument("--warmup-seconds", type=float, default=10.0)
    parser.add_argument("--cooldown-seconds", type=float, default=5.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--output-csv", type=Path, default=Path("results/energy_benchmark.csv"))
    return parser.parse_args()


def select_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("Requested device 'mps', but MPS is not available in this Python environment.")
        return torch.device("mps")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested device 'cuda', but CUDA is not available.")
        return torch.device("cuda")

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def synchronize_if_needed(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def unique_image_paths(pairs_csv: Path) -> list[Path]:
    pairs = read_pairs_csv(pairs_csv)
    seen: dict[Path, None] = {}
    for path1, path2, _ in pairs:
        seen.setdefault(path1, None)
        seen.setdefault(path2, None)
    return list(seen.keys())


def prepare_batches(paths: list[Path], input_size: int, batch_size: int) -> list[torch.Tensor]:
    tensors = []
    for path in paths:
        image = Image.open(path).convert("RGB").resize((input_size, input_size))
        tensors.append(prepare_face_tensor(image))

    batches = []
    for start in range(0, len(tensors), batch_size):
        batches.append(torch.stack(tensors[start : start + batch_size]))
    return batches


def run_until(model, batches, device: torch.device, duration_seconds: float) -> tuple[int, float]:
    started = time.perf_counter()
    inferences = 0
    with torch.no_grad():
        while True:
            for batch in batches:
                batch = batch.to(device)
                model(batch)
                inferences += batch.shape[0]
                synchronize_if_needed(device)
                if time.perf_counter() - started >= duration_seconds:
                    elapsed = time.perf_counter() - started
                    return inferences, elapsed


def append_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def main():
    args = parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model_name = checkpoint["model_name"]
    spec = get_model_spec(model_name)
    device = select_device(args.device)

    print(f"model={model_name}")
    print(f"checkpoint={args.checkpoint}")
    print(f"device={device}")
    print(f"pairs_csv={args.pairs_csv}")

    image_paths = unique_image_paths(args.pairs_csv)
    batches = prepare_batches(image_paths, spec.input_size, args.batch_size)
    print(f"unique_images={len(image_paths)}")
    print(f"batch_size={args.batch_size}")

    model = build_model(model_name)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval().to(device)

    if args.cooldown_seconds > 0:
        print(f"cooldown_before_seconds={args.cooldown_seconds}")
        time.sleep(args.cooldown_seconds)

    if args.warmup_seconds > 0:
        print(f"warmup_seconds={args.warmup_seconds}")
        warmup_inferences, warmup_elapsed = run_until(model, batches, device, args.warmup_seconds)
        print(f"warmup_inferences={warmup_inferences}")
        print(f"warmup_elapsed_seconds={warmup_elapsed:.3f}")

    run_started_at = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    print(f"MEASUREMENT_START {run_started_at}")
    inferences, elapsed = run_until(model, batches, device, args.duration_seconds)
    run_finished_at = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    print(f"MEASUREMENT_END {run_finished_at}")

    if args.cooldown_seconds > 0:
        print(f"cooldown_after_seconds={args.cooldown_seconds}")
        time.sleep(args.cooldown_seconds)

    row = {
        "model": model_name,
        "checkpoint": str(args.checkpoint),
        "device": str(device),
        "pairs_csv": str(args.pairs_csv),
        "unique_images": len(image_paths),
        "batch_size": args.batch_size,
        "warmup_seconds": args.warmup_seconds,
        "measurement_seconds_requested": args.duration_seconds,
        "measurement_seconds_actual": elapsed,
        "inferences": inferences,
        "throughput_inferences_per_s": inferences / elapsed,
        "mean_time_per_inference_ms": elapsed / inferences * 1000.0,
        "measurement_started_at": run_started_at,
        "measurement_finished_at": run_finished_at,
    }
    append_row(args.output_csv, row)

    print("RESULT")
    for key, value in row.items():
        print(f"{key}={value}")
    print(f"Saved workload summary to {args.output_csv}")


if __name__ == "__main__":
    main()
