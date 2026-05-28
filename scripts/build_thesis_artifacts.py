from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt


RESULTS_DIR = Path("results")
OUTPUT_CSV = RESULTS_DIR / "thesis_model_summary.csv"
OUTPUT_MD = RESULTS_DIR / "thesis_model_summary.md"
PLOT_1 = RESULTS_DIR / "accuracy_vs_energy_per_inference.png"
PLOT_2 = RESULTS_DIR / "model_size_vs_energy_per_inference.png"
PLOT_3 = RESULTS_DIR / "f1_vs_fps_per_watt.png"


ROWS = [
    {
        "model": "MobileFaceNet",
        "training_mode": "trained",
        "accuracy": 0.7810,
        "precision": 0.7717601547388782,
        "recall": 0.7980,
        "f1_score": 0.7846607669616519,
        "far": 0.2360,
        "frr": 0.2020,
        "roc_auc": 0.866026,
        "eer": 0.2140,
        "params_m": 1.003136,
        "size_mb": 3.82666015625,
        "throughput_inf_s_mean": 186.64525267551937,
        "throughput_inf_s_std": 1.2673041299820955,
        "avg_workload_power_w_mean": 6.757055555555556,
        "avg_workload_power_w_std": 0.4438859313974625,
        "incremental_power_w_mean": 6.551294444444444,
        "incremental_power_w_std": 0.4438859313974625,
        "energy_per_inference_mj_mean": 35.09930804450527,
        "energy_per_inference_mj_std": 2.352624552399983,
        "fps_per_w_mean": 28.57417246919838,
        "fps_per_w_std": 1.870893600918731,
    },
    {
        "model": "EfficientNet-Lite0",
        "training_mode": "trained",
        "accuracy": 0.7845,
        "precision": 0.7593436645396536,
        "recall": 0.8330,
        "f1_score": 0.7944682880305198,
        "far": 0.2640,
        "frr": 0.1670,
        "roc_auc": 0.8678105,
        "eer": 0.2070,
        "params_m": 4.027392,
        "size_mb": 15.36328125,
        "throughput_inf_s_mean": 190.7219468047415,
        "throughput_inf_s_std": 26.981710322931807,
        "avg_workload_power_w_mean": 5.883744444444444,
        "avg_workload_power_w_std": 0.058805367133482775,
        "incremental_power_w_mean": 5.677983333333333,
        "incremental_power_w_std": 0.058805367133482775,
        "energy_per_inference_mj_mean": 30.16288091165511,
        "energy_per_inference_mj_std": 4.159870174860474,
        "fps_per_w_mean": 33.6163807989313,
        "fps_per_w_std": 5.035635267644658,
    },
    {
        "model": "FaceNet",
        "training_mode": "pretrained baseline",
        "accuracy": 0.9480,
        "precision": 0.9409448818897638,
        "recall": 0.9560,
        "f1_score": 0.9484126984126984,
        "far": 0.0600,
        "frr": 0.0440,
        "roc_auc": 0.9873395,
        "eer": 0.0510,
        "params_m": 27.910327,
        "size_mb": 106.46944808959961,
        "throughput_inf_s_mean": 71.22880508531388,
        "throughput_inf_s_std": 0.27153671291345055,
        "avg_workload_power_w_mean": 7.3495,
        "avg_workload_power_w_std": 0.9475172430269189,
        "incremental_power_w_mean": 7.143738888888889,
        "incremental_power_w_std": 0.9475172430269189,
        "energy_per_inference_mj_mean": 100.26992068419154,
        "energy_per_inference_mj_std": 13.00735511409874,
        "fps_per_w_mean": 10.079445953877255,
        "fps_per_w_std": 1.2313410114820344,
    },
]

COLORS = {
    "MobileFaceNet": "#2563EB",
    "EfficientNet-Lite0": "#059669",
    "FaceNet": "#DC2626",
}


def write_csv() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(ROWS[0].keys()))
        writer.writeheader()
        writer.writerows(ROWS)


def write_markdown() -> None:
    lines = [
        "| Model | Accuracy | F1-score | EER | Params (M) | Size (MB) | Throughput (inf/s) | Avg workload power (W) | Energy / inference (mJ) | FPS/W |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in ROWS:
        lines.append(
            "| {model} | {accuracy:.4f} | {f1_score:.4f} | {eer:.4f} | {params_m:.2f} | {size_mb:.2f} | "
            "{throughput_inf_s_mean:.2f} ± {throughput_inf_s_std:.2f} | "
            "{avg_workload_power_w_mean:.3f} ± {avg_workload_power_w_std:.3f} | "
            "{energy_per_inference_mj_mean:.2f} ± {energy_per_inference_mj_std:.2f} | "
            "{fps_per_w_mean:.2f} ± {fps_per_w_std:.2f} |".format(**row)
        )
    OUTPUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def style_axes(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle="--", linewidth=0.7, alpha=0.4)


def annotate_points(ax, xs, ys, labels) -> None:
    for x, y, label in zip(xs, ys, labels):
        ax.annotate(label, (x, y), xytext=(7, 7), textcoords="offset points", fontsize=9)


def plot_accuracy_vs_energy() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    for row in ROWS:
        ax.errorbar(
            row["energy_per_inference_mj_mean"],
            row["accuracy"],
            xerr=row["energy_per_inference_mj_std"],
            fmt="o",
            markersize=9,
            capsize=4,
            color=COLORS[row["model"]],
            label=row["model"],
        )
    annotate_points(
        ax,
        [r["energy_per_inference_mj_mean"] for r in ROWS],
        [r["accuracy"] for r in ROWS],
        [r["model"] for r in ROWS],
    )
    style_axes(ax, "Accuracy vs Energy per Inference", "Energy per inference (mJ)", "Accuracy")
    ax.set_ylim(0.74, 0.97)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(PLOT_1, dpi=220)
    plt.close(fig)


def plot_model_size_vs_energy() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    for row in ROWS:
        ax.errorbar(
            row["size_mb"],
            row["energy_per_inference_mj_mean"],
            yerr=row["energy_per_inference_mj_std"],
            fmt="o",
            markersize=9,
            capsize=4,
            color=COLORS[row["model"]],
            label=row["model"],
        )
    annotate_points(
        ax,
        [r["size_mb"] for r in ROWS],
        [r["energy_per_inference_mj_mean"] for r in ROWS],
        [r["model"] for r in ROWS],
    )
    style_axes(ax, "Model Size vs Energy per Inference", "Model size (MB)", "Energy per inference (mJ)")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(PLOT_2, dpi=220)
    plt.close(fig)


def plot_f1_vs_fps_per_watt() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    for row in ROWS:
        ax.errorbar(
            row["fps_per_w_mean"],
            row["f1_score"],
            xerr=row["fps_per_w_std"],
            fmt="o",
            markersize=9,
            capsize=4,
            color=COLORS[row["model"]],
            label=row["model"],
        )
    annotate_points(
        ax,
        [r["fps_per_w_mean"] for r in ROWS],
        [r["f1_score"] for r in ROWS],
        [r["model"] for r in ROWS],
    )
    style_axes(ax, "F1-score vs Performance per Watt", "FPS/W", "F1-score")
    ax.set_ylim(0.74, 0.97)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(PLOT_3, dpi=220)
    plt.close(fig)


def main() -> None:
    write_csv()
    write_markdown()
    plot_accuracy_vs_energy()
    plot_model_size_vs_energy()
    plot_f1_vs_fps_per_watt()
    print(f"Saved {OUTPUT_CSV}")
    print(f"Saved {OUTPUT_MD}")
    print(f"Saved {PLOT_1}")
    print(f"Saved {PLOT_2}")
    print(f"Saved {PLOT_3}")


if __name__ == "__main__":
    main()
