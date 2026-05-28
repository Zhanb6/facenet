from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt

OUT = Path('figures/energy_efficiency_comparison.png')
OUT.parent.mkdir(exist_ok=True)

models = ['MobileFaceNet', 'EfficientNet-Lite0', 'FaceNet']
colors = ['#2563EB', '#059669', '#DC2626']
workload_power = [6.757055555555556, 5.883744444444444, 7.3495]
energy_per_inf = [35.09930804450527, 30.16288091165511, 100.26992068419154]
fps_per_w = [28.57417246919838, 33.6163807989313, 10.079445953877255]

fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.6))
metrics = [
    ('Avg workload power (W)', workload_power),
    ('Energy per inference (mJ)', energy_per_inf),
    ('Performance per watt (FPS/W)', fps_per_w),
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

fig.suptitle('Energy-efficiency comparison of the evaluated models', fontsize=16, fontweight='bold')
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(OUT, dpi=220)
plt.close(fig)
print(f'Saved {OUT}')
