# Final report figures

`make_report_figures.py` makes Figures 2 and 3 of the final report from files in this repository.

| File | Figure | Made from |
|---|---|---|
| `fig2_training_curves.png` | Figure 2: U-Net training loss and dev Dice; ResNet-50 train/dev macro-F1 for the crop and full-slice models | `P2/train_unet_history.csv`, `P3/results/crop/history.csv`, `P3/results/full_slice/history.csv` |
| `fig3_failure_case.png` | Figure 3: a test glioma with an empty U-Net mask, a decoy crop, a confident "no tumor" and Routine | the pipeline rerun on that slice with the v1.0 weights; the script checks it matches `P4/results/test_results_unet.csv` |

## How to run (from the repository root)

```
python final/make_report_figures.py                       # Figure 2 only (needs only the repo)
python final/make_report_figures.py --data-root path/to/integration_project --models-dir path/to/models
```

Figure 3 needs P1's cleaned data and `best_unet.pth` and `p3_crop_best.pt` from the
[v1.0 release](https://github.com/RUBAR-OTHMAN/G03-brain-mri/releases/tag/v1.0). It takes under a minute on CPU.

The U-Net log has no `tumor_dice` for epoch 1, so the script plots the mean of the three tumor-class Dice scores
weighted by the number of dev slices (glioma 225, meningioma 113, pituitary 148), the same definition used for the
later epochs. Nothing is tuned and no setting is chosen on the test set.
