from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt

OUT = Path('figures/dataset_split_distribution.png')
OUT.parent.mkdir(exist_ok=True)

splits = ['Training', 'Validation', 'Test']
colors = ['#2563EB', '#059669', '#DC2626']
identities = [800, 100, 100]
images = [16000, 2000, 2000]

fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.6))
for ax, title, values in zip(
    axes,
    ['Number of identities', 'Number of images'],
    [identities, images],
):
    bars = ax.bar(splits, values, color=colors)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.grid(axis='y', linestyle='--', alpha=0.35)
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f'{value:,}',
            ha='center',
            va='bottom',
            fontsize=10,
        )

fig.suptitle('Distribution of CelebA-Light experimental splits', fontsize=16, fontweight='bold')
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(OUT, dpi=220)
plt.close(fig)
print(f'Saved {OUT}')
