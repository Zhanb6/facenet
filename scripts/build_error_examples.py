from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path('.')
OUT_DIR = Path('figures')
OUT_DIR.mkdir(exist_ok=True)
MODELS = ['mobilefacenet', 'efficientnet_lite0', 'facenet']
DISPLAY = {
    'mobilefacenet': 'MobileFaceNet',
    'efficientnet_lite0': 'EfficientNet-Lite0',
    'facenet': 'FaceNet',
}

pairs = list(csv.DictReader(open(ROOT / 'data/pairs/test_pairs.csv')))


def collect(model: str):
    metrics = json.load(open(ROOT / 'results' / model / 'metrics.json'))
    threshold = float(metrics['threshold'])
    scores = list(csv.DictReader(open(ROOT / 'results' / model / 'scores.csv')))
    rows = []
    for pair, score_row in zip(pairs, scores):
        score = float(score_row['score'])
        label = int(score_row['label'])
        pred = int(score >= threshold)
        rows.append({
            'score': score,
            'label': label,
            'pred': pred,
            'path1': ROOT / pair['path1'],
            'path2': ROOT / pair['path2'],
        })
    fps = sorted([r for r in rows if r['label'] == 0 and r['pred'] == 1], key=lambda r: r['score'], reverse=True)
    fns = sorted([r for r in rows if r['label'] == 1 and r['pred'] == 0], key=lambda r: r['score'])
    return fps[0], fns[0]


def make_figure():
    fig, axes = plt.subplots(3, 4, figsize=(12, 9))
    for row_idx, model in enumerate(MODELS):
        fp, fn = collect(model)
        examples = [('False positive', fp), ('False negative', fn)]
        for col_group, (kind, example) in enumerate(examples):
            for offset, key in enumerate(['path1', 'path2']):
                ax = axes[row_idx, col_group * 2 + offset]
                img = Image.open(example[key]).convert('RGB')
                ax.imshow(img)
                ax.axis('off')
                title = f"{DISPLAY[model]}\n{kind}\nscore={example['score']:.3f}" if offset == 0 else ''
                ax.set_title(title, fontsize=10)
    fig.suptitle('Representative verification errors on test pairs', fontsize=16, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_DIR / 'error_examples.png', dpi=220)
    plt.close(fig)


if __name__ == '__main__':
    make_figure()
    print('Saved figures/error_examples.png')
