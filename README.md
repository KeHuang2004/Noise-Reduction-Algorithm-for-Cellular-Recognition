# Noise Reduction for Cellular Recognition

**English** · [简体中文](README.zh.md)

Deep-learning denoising of fluorescence microscopy images to improve automated cell counting. A self-supervised **Noise2Void** model cleans the image without needing clean ground truth, then **StarDist** segments and counts the nuclei.

This was a research project in the XJTLU Summer Undergraduate Research Fellowship (SURF).

## Pipeline

```text
noisy DAPI image (.tif)
        │
        ▼
 1. Denoise   Noise2Void U-Net (CAREamics), 256×256 tiles with 32 px overlap
        │
        ▼
 2. Segment   StarDist 2D_versatile_fluo, star-convex polygons per nucleus
        │
        ▼
 label map + overlay with count + stats
```

## Result on the sample image

The included 640 × 640 sample (`input/threshold.tif`) gives this after denoising and segmentation:

| Metric | Value |
| --- | --- |
| Nuclei detected | **316** |
| Mean probability | 0.815 |
| Probability range | 0.483 – 0.927 |

The outputs are in `stardist_results/`: the label map, an overlay with the count, and the stats file.

## Model

The denoiser was trained with CAREamics (`denoised-model/config/n2v_histology_dapi_full.yml`):

| Setting | Value |
| --- | --- |
| Algorithm | Noise2Void (N2V) |
| Architecture | 2D U-Net, depth 2, 32 initial channels, batch norm |
| Patch / batch | 256 × 256 / 128 |
| Masking | 20 % of pixels, ROI 11, uniform strategy |
| Augmentation | XY flips, random 90° rotation |
| Training | 30 epochs, Adam, ReduceLROnPlateau |

## Project structure

```text
.
├─ run_infer.py            # Noise2Void denoising + before/after plot
├─ stardist_infer.py       # StarDist segmentation, overlay and stats
├─ denoised-model/         # N2V checkpoint + training config
├─ stardist-model/         # StarDist 2D_versatile_fluo weights
├─ input/                  # sample images (original.tif, threshold.tif)
├─ output/                 # denoised result
└─ stardist_results/       # labels, overlays, stats
```

## Getting started

```bash
pip install careamics stardist tensorflow csbdeep tifffile scikit-image matplotlib pillow
```

**1. Denoise.** Set `input_path` and `model_path` at the top of `run_infer.py` to your own paths, then run:

```bash
python run_infer.py
```

The denoised image is saved to `output/<name>_denoised.tif`, and a window shows it next to the original.

**2. Segment and count.**

```bash
python stardist_infer.py \
  --image output/threshold_denoised.tif \
  --model stardist-model/2D_versatile_fluo \
  --output stardist_results \
  --prob_thresh 0.5 --nms_thresh 0.4
```

If `--model` is not a local folder, StarDist downloads the pretrained model with that name.
