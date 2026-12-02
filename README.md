# Choroidal Vessel Segmentation in OCT Images

Team project on segmenting the choroid and its vessels in optical coherence tomography (OCT) B-scans and computing the Choroidal Vascularity Index (CVI).

## Overview

The pipeline uses two segmentation models:

1. **Choroid model:** segments the choroid layer.
2. **Vessel model:** segments the luminal (vascular) area inside the choroid.

CVI is computed as the ratio of the vessel area to the total choroid area. For comparison, the vessel area is also extracted with a classical method: Niblack local thresholding inside the predicted choroid region, followed by morphological cleaning.

Both U-Net and Attention U-Net architectures were trained with TensorFlow/Keras on images resized to 448 x 832, with and without histogram equalization as a preprocessing step.

## Files

| File | Description |
|---|---|
| `u_net.py` | U-Net model and training script |
| `attention_u_net.py` | Attention U-Net model and training script |
| `main.py` | Runs both models on new images, computes CVI and saves the overlays |
| `test_choroid.py` | Compares choroid predictions with ground-truth masks |
| `test_vascular.py` | Compares vessel predictions (deep learning and thresholding) with ground-truth masks |

## Data and models

The OCT images, masks and trained model files (`choroid.h5`, `cvi.h5`) are not included in this repository.

The training scripts expect the following structure:

```
dataset/
  images/
  masks/
```

The inference and test scripts expect `choroid.h5` and `cvi.h5` in the working directory, and the folders `Original/`, `Choroid/` and `Vascular/` with `Original/` and `Ground_Truth/` subfolders.

## Requirements

```
pip install -r requirements.txt
```

`opencv-contrib-python` is needed for the Niblack thresholding function (`cv2.ximgproc`).
