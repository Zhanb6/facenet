from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

OUT = Path('figures/runtime_comparison.png')
OUT.parent.mkdir(exist_ok=True)

models = ['MobileFaceNet', 'EfficientNet-Lite0', 'FaceNet']
latency = [15.958865192369558, 46.729652275680564, 11.617511658696458]
fps = [62.661097010715515, 21.399688448365115, 86.07695256767273]
rss = [191.46875, 306.328125, 630.609375]
colors = ['#2563EB', '#059669', '#DC2626']

fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
metrics = [
    ('Latency (ms)', latency),
    ('Throughput (FPS)', fps),
    ('Memory usage (MB)', rss),
]

for ax, (title, values) in zip(axes, metrics):
    bars = ax.bar(models, values, color=colors)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.grid(axis='y', linestyle='--', alpha=0.35)
    ax.tick_params(axis='x', rotation=18)
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f'{value:.2f}',
            ha='center',
            va='bottom',
            fontsize=9,
        )

fig.suptitle('Runtime efficiency comparison on CPU benchmark', fontsize=16, fontweight='bold')
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(OUT, dpi=220)
plt.close(fig)
print(f'Saved {OUT}')
