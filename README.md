# G03-brain-mri

ECE 539 Group 03: brain MRI tumor classification with segmentation, heatmaps, and confidence checks, helping radiologists prioritize brain MRI scans.

**Input:** one 2D brain MRI slice. **Output:** tumor type (glioma, meningioma, pituitary, no tumor), a confidence score, a Grad-CAM heatmap, and a triage tier (High Priority, Needs Review, Routine).

## Pipeline

```
MRI slice → P1 preprocessing → P2 U-Net mask → P2 crop → P3 ResNet-50 → P4 Grad-CAM + confidence → P4 triage tier
```

| Part | Owner | What it does | Trained? |
|---|---|---|---|
| [P1](P1/README.md) | Anna Schellin | Data cleaning, patient-level splits, mask checks, shared data loader | — |
| [P2](P2/README.md) | Anika Lindell | U-Net tumor segmentation, tumor crop | U-Net trained on our train split, then frozen |
| [P3](P3/README.md) | Mihir Belose | ResNet-50 classifier, full slice vs. crop comparison | ImageNet weights, fine-tuned |
| [P4](P4/README.md) | Rubar Abdalla | Grad-CAM, heatmap–mask overlap, triage rule, end-to-end pipeline | No training (thresholds tuned on dev) |

## Setup

1. **Data.** Download the two public datasets into one project folder (exact layout in [P1/README.md](P1/README.md#data-setup)):
   - Figshare brain tumor dataset: https://figshare.com/articles/dataset/brain_tumor_dataset/1512427
   - Kaggle Brain Tumor MRI Dataset (only `notumor` is used): https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
2. **Models.** Trained weights are too large for git. Download them from the release: **https://github.com/RUBAR-OTHMAN/G03-brain-mri/releases/tag/v1.0**
   - `best_unet.pth` (P2 U-Net), `p3_crop_best.pt` (P3 crop classifier), `p3_full_slice_best.pt` (P3 full-slice baseline)
3. **Packages:** `h5py numpy pandas pillow scipy scikit-learn torch torchvision matplotlib`

## How to run

Run in order; each part's README has the details.

1. **P1:** build the cleaned data and `splits.csv` (scripts listed in [P1/README.md](P1/README.md#pipeline)).
2. **P2:** train the U-Net or use `best_unet.pth`; `python P2/predict_masks.py --splits dev test --checkpoint best_unet.pth --output-dir P2/`
3. **P3:** train or use the release checkpoints; `python P3/evaluate.py` and `python P3/compare_inputs.py` (see [P3/README.md](P3/README.md#run-it)).
4. **P4:** open `P4/p4_trust_triage.ipynb`, set `DATA_ROOT`, `REPO_ROOT` and `MODELS_DIR`, and run all cells (dev). The one-time test run is `python P4/run_test_once.py` (see [P4/README.md](P4/README.md)).

## Data splits

Patient-level splits (seed 539): train for fitting, dev for all model selection and threshold tuning, test held out. The test set was used once, after all settings were fixed on dev (P3 on Nov 26, P4 on Dec 4).

## Results (held-out test, n = 682)

**Baseline vs. change (P3):** classifier input, full slice vs. crop.

| Input | Macro-F1 | Missed tumors |
|---|---|---|
| Full slice (baseline) | 0.966 | 0 |
| Crop, true masks (upper bound) | 0.956 | 7 |
| Crop, U-Net masks (our pipeline) | 0.930 | 12 |

Cropping did not help: the U-Net finds no tumor in 11.5% of tumor slices, and those slices get a random crop.

**Trust check (P4):** share of the 41 test mistakes sent to a doctor (both rules frozen from dev).

| Rule | Mistakes caught | Scans reviewed |
|---|---|---|
| Confidence only (review if confidence < 0.965) | 68% | 8% |
| Confidence + heatmap overlap (0.20 / 0.02) | 56% | 15% |

Confidence alone catches more mistakes with less review. Grad-CAM heatmaps help a doctor see where the model looked, but heatmap–mask overlap did not work as an automatic filter.

## References

Datasets: Cheng (Figshare, 2017); Nickparvar (Kaggle, 2021). Methods: Ronneberger et al., U-Net (2015); He et al., ResNet (2016); Selvaraju et al., Grad-CAM (2017). Full list in the final report.
