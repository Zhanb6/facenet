# Improved MobileFaceNet Colab Run

This workflow trains a stronger `MobileFaceNet` experiment from scratch in
Google Colab without requiring a pre-downloaded local dataset.

## 1. Open a GPU runtime

In Colab:

1. `Runtime` -> `Change runtime type`
2. choose `T4 GPU` or better

## 2. Clone the repository

```bash
!git clone https://github.com/aldaiq-aitu/facenet.git
%cd facenet
!pip install -r requirements.txt
```

## 3. Download CelebA automatically

```bash
!python -m scripts.download_celeba --root data/raw_celeba
```

This downloads the official aligned CelebA images and identity annotations
through `torchvision`.

If Google Drive rate-limits the official download, use the Hugging Face fallback
instead:

```bash
!pip install datasets
!python -m scripts.prepare_hf_celeba_subset \
  --output-dir data/mobilefacenet_large/raw \
  --num-identities 3000 \
  --images-per-identity 20 \
  --min-images-per-identity 20
```

When using this fallback, skip step 4 and continue with step 5.

## 4. Build a larger MobileFaceNet subset

```bash
!python -m scripts.prepare_celeba_subset \
  --images-dir data/raw_celeba/celeba/img_align_celeba \
  --identity-file data/raw_celeba/celeba/identity_CelebA.txt \
  --output-dir data/mobilefacenet_large/raw \
  --num-identities 3000 \
  --images-per-identity 20 \
  --min-images-per-identity 20
```

This creates a balanced 60,000-image identity dataset:

```text
3000 identities x 20 images = 60,000 images
```

## 5. Create splits and verification pairs

```bash
!python -m scripts.create_splits \
  --input-dir data/mobilefacenet_large/raw \
  --output-dir data/mobilefacenet_large/splits

!python -m scripts.create_pairs \
  --split-dir data/mobilefacenet_large/splits/val \
  --output-csv data/mobilefacenet_large/pairs/val_pairs.csv

!python -m scripts.create_pairs \
  --split-dir data/mobilefacenet_large/splits/test \
  --output-csv data/mobilefacenet_large/pairs/test_pairs.csv
```

## 6. Train the improved MobileFaceNet run

```bash
!python -m training.train --config configs/mobilefacenet_colab_large.yaml
```

The new run is saved separately under:

```text
experiments/mobilefacenet_colab_large/
```

so it does not overwrite the existing baseline experiment.

## 7. Evaluate against the old MobileFaceNet checkpoint

```bash
!python -m evaluation.compare_models \
  --pairs-csv data/mobilefacenet_large/pairs/test_pairs.csv \
  --checkpoint experiments/mobilefacenet/best.pt \
  --checkpoint experiments/mobilefacenet_colab_large/best.pt \
  --output-csv results/mobilefacenet_large_comparison.csv
```

## 8. Download the important artifacts

Save at least:

- `experiments/mobilefacenet_colab_large/best.pt`
- `experiments/mobilefacenet_colab_large/history.csv`
- `results/mobilefacenet_large_comparison.csv`

## Why this run is separate

The original diploma comparison used a shared smaller protocol. This larger run
is intentionally separated so you can report both:

1. the original fair three-model comparison under one shared protocol;
2. an improved MobileFaceNet follow-up experiment showing how the lightweight
   model changes with more training data.
