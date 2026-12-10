"""Make Figures 2 and 3 of the final report.

Figure 2 (training curves) needs only the saved training logs in the repository:
    P2/train_unet_history.csv, P3/results/crop/history.csv, P3/results/full_slice/history.csv

Figure 3 (failure case) reruns the pipeline (U-Net masks -> crop -> ResNet-50 -> Grad-CAM ->
priority rule) on one test slice, so it also needs the data and the v1.0 release weights.
It checks that the prediction matches the saved row in P4/results/test_results_unet.csv.
Nothing is tuned; the test set is not used for any choice.

Usage (from the repository root):
    python final/make_report_figures.py                        # Figure 2 only
    python final/make_report_figures.py --data-root path/to/integration_project \
        --models-dir path/to/models                            # Figures 2 and 3
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FAILURE_PATH = 'braintumormri_figshare/brainTumorDataPublic_2299-3064_jpeg/images/2/2986.jpg'
DEV_TUMOR_COUNTS = {'dice_glioma': 225, 'dice_meningioma': 113, 'dice_pituitary': 148}


def figure2(repo, out):
    u = pd.read_csv(os.path.join(repo, 'P2/train_unet_history.csv'))
    c = pd.read_csv(os.path.join(repo, 'P3/results/crop/history.csv'))
    f = pd.read_csv(os.path.join(repo, 'P3/results/full_slice/history.csv'))

    # Epoch 1 has no tumor_dice in the log; use the dev-size-weighted mean of the three tumor classes,
    # which is how tumor_dice is defined for the later epochs.
    td = u['tumor_dice'].copy()
    if pd.isna(td.iloc[0]):
        td.iloc[0] = (sum(u.loc[0, k] * n for k, n in DEV_TUMOR_COUNTS.items())
                      / sum(DEV_TUMOR_COUNTS.values()))

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    ax[0].plot(u.epoch, u.train_loss, 'o-', color='#1f5f8b')
    ax[0].set(xlabel='epoch', ylabel='loss (BCE + Dice)', title='U-Net: training loss', xticks=u.epoch)

    ax[1].plot(u.epoch, td, 'o-', color='#1f5f8b', lw=2, label='all tumor slices')
    for col, lab, cl in [('dice_glioma', 'glioma', '#c0392b'), ('dice_meningioma', 'meningioma', '#27ae60'),
                         ('dice_pituitary', 'pituitary', '#8e44ad')]:
        ax[1].plot(u.epoch, u[col], '.--', color=cl, label=lab, alpha=.8)
    ax[1].set(xlabel='epoch', ylabel='Dice', title='U-Net: dev Dice on tumor slices', xticks=u.epoch, ylim=(0, 1))
    ax[1].legend(fontsize=8, loc='lower right')

    for h, lab, cl in [(c, 'crop model', '#d35400'), (f, 'full slice', '#555555')]:
        ax[2].plot(h.epoch, h.dev_macro_f1, 'o-', color=cl, label=f'{lab}, dev', ms=3)
        ax[2].plot(h.epoch, h.train_macro_f1, '--', color=cl, label=f'{lab}, train', alpha=.6)
    ax[2].axvline(2.5, color='k', lw=.6, ls=':')
    ax[2].text(2.7, 0.71, 'all layers\nunfrozen', fontsize=8)
    ax[2].set(xlabel='epoch', ylabel='macro-F1', title='ResNet-50: macro-F1', ylim=(0.7, 1.0))
    ax[2].legend(fontsize=7, loc='lower right')
    for a in ax:
        a.grid(alpha=.3)
    plt.tight_layout()
    path = os.path.join(out, 'fig2_training_curves.png')
    plt.savefig(path, dpi=150)
    plt.close(fig)
    print('wrote', path)


def figure3(repo, data_root, models_dir, out, device):
    sys.path.insert(0, os.path.join(repo, 'P4'))
    import trust_triage as tt
    tt.setup_paths(data_root, repo)
    from brain_mri_data import BrainMRIDataset

    saved = pd.read_csv(os.path.join(repo, 'P4/results/test_results_unet.csv'))
    idx = int(np.flatnonzero(saved['path'] == FAILURE_PATH)[0])
    ds = BrainMRIDataset('test', root=data_root)
    pipe = tt.TriagePipeline(os.path.join(models_dir, 'p3_crop_best.pt'), mask_source='unet',
                             unet_ckpt=os.path.join(models_dir, 'best_unet.pth'), device=device)
    item = ds[idx]
    r = pipe.run_one(item, idx=idx)  # decoy box is seeded by the test index, as in run_test_once.py

    row = saved.iloc[idx]
    assert r['path'] == row['path'] and r['pred'] == row['pred'] and r['tier'] == row['tier'], \
        'rerun does not match P4/results/test_results_unet.csv'
    assert abs(r['confidence'] - row['confidence']) < 1e-4
    print(f"test index {idx}: true {r['true']}, pred {r['pred']} ({r['confidence']:.3f}), {r['tier']} "
          '- matches saved results')

    fig, ax = plt.subplots(1, 4, figsize=(13, 3.9))
    tt.plot_case(r, ax)
    g = item['mask'].squeeze().numpy()
    for a in (ax[1], ax[3]):
        a.contour(g, levels=[0.5], colors='cyan', linewidths=1.2, linestyles='dashed')
    y1, y2, x1, x2 = r['box']
    ax[0].add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec='yellow', lw=1.2))
    ax[0].set_title('input (true: glioma)\n(yellow = decoy crop box)')
    ax[1].set_title('U-Net mask: empty\n(dashed = expert mask)')
    ax[2].set_title('decoy crop -> classifier')
    plt.subplots_adjust(top=0.80, wspace=0.05, left=0.01, right=0.99, bottom=0.02)
    path = os.path.join(out, 'fig3_failure_case.png')
    plt.savefig(path, dpi=150)
    plt.close(fig)
    print('wrote', path)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--repo-root', default='.')
    p.add_argument('--data-root', help='integration_project folder from P1 (needed for Figure 3)')
    p.add_argument('--models-dir', help='folder with best_unet.pth and p3_crop_best.pt (needed for Figure 3)')
    p.add_argument('--out', default='final')
    p.add_argument('--device', default='cpu')
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    figure2(a.repo_root, a.out)
    if a.data_root and a.models_dir:
        figure3(a.repo_root, a.data_root, a.models_dir, a.out, a.device)
    else:
        print('Figure 3 skipped: pass --data-root and --models-dir')
