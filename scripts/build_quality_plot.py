from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

OUT = Path('figures/quality_comparison.png')
OUT.parent.mkdir(exist_ok=True)

models = ['MobileFaceNet', 'EfficientNet-Lite0', 'FaceNet']
colors = ['#2563EB', '#059669', '#DC2626']
metrics = {
    'Accuracy': [0.7810, 0.7845, 0.9480],
    'F1-score': [0.7846607669616519, 0.7944682880305198, 0.9484126984126984],
    'ROC-AUC': [0.866026, 0.8678105, 0.9873395],
    'EER': [0.2140, 0.2070, 0.0510],
}

fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.6))
for ax, (title, values) in zip(axes, metrics.items()):
    bars = ax.bar(models, values, color=colors)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.grid(axis='y', linestyle='--', alpha=0.35)
    ax.tick_params(axis='x', rotation=18)
    if title != 'EER':
        ax.set_ylim(0, 1.05)
    else:
        ax.set_ylim(0, 0.25)
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f'{value:.3f}',
            ha='center',
            va='bottom',
            fontsize=9,
        )

fig.suptitle('Verification quality comparison on the test set', fontsize=16, fontweight='bold')
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(OUT, dpi=220)
plt.close(fig)
print(f'Saved {OUT}')
