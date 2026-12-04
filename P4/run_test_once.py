"""P4 one-time held-out test run (run once, Dec 4, 2026).

Everything is frozen from dev before this runs:
  - models: P3 crop ResNet-50 (p3_crop_best.pt), P2 U-Net (best_unet.pth)
  - IoU triage rule: HI_IOU = 0.20, LO_IOU = 0.02 (trust_triage.py)
  - confidence-only baseline: review if confidence < 0.965 (chosen on dev so that it
    reviewed the same share of dev scans, ~15%, as the IoU rule)

Usage:
  python P4/run_test_once.py --data-root path/to/integration_project --repo-root . --models-dir path/to/models

Writes P4/results/test_results_unet.csv and P4/results/test_summary_unet.csv.
"""
import argparse
import os
import sys

import pandas as pd
import torch

CONF_ONLY = 0.965   # frozen from dev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', required=True)
    ap.add_argument('--repo-root', default='.')
    ap.add_argument('--models-dir', required=True)
    args = ap.parse_args()

    sys.path.insert(0, os.path.join(args.repo_root, 'P4'))
    import trust_triage as tt
    tt.setup_paths(args.data_root, args.repo_root)

    pipe = tt.TriagePipeline(os.path.join(args.models_dir, 'p3_crop_best.pt'), mask_source='unet',
                             unet_ckpt=os.path.join(args.models_dir, 'best_unet.pth'))
    df = pipe.run_split('test', args.data_root)
    df['tier_conf_only'] = [tt.triage(r.pred, r.confidence, r.iou, hi_iou=-1, lo_iou=0, lo_conf=CONF_ONLY)
                            for r in df.itertuples()]

    out = os.path.join(args.repo_root, 'P4', 'results')
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, 'test_results_unet.csv'), index=False)

    ok = (df.true == df.pred).values
    urgent = df.true.isin(tt.HIGH_PRIORITY_CLASSES).values
    rows = {}
    for name, col in [('IoU rule (0.20 / 0.02)', 'tier'), (f'Confidence only ({CONF_ONLY})', 'tier_conf_only')]:
        t = df[col].values
        rows[name] = {
            'sent to review': round((t == 'Needs Review').mean(), 3),
            'errors caught': round((t[~ok] == 'Needs Review').mean(), 3),
            'urgent -> High Priority': round((t[urgent] == 'High Priority').mean(), 3),
            'wrong in High Priority': int(((t == 'High Priority') & ~ok).sum()),
            'High Priority': int((t == 'High Priority').sum()),
            'Needs Review': int((t == 'Needs Review').sum()),
            'Routine': int((t == 'Routine').sum()),
        }
    summary = pd.DataFrame(rows)
    summary.loc['accuracy'] = round(ok.mean(), 3)
    summary.loc[f'errors (of {len(df)})'] = int((~ok).sum())
    summary.to_csv(os.path.join(out, 'test_summary_unet.csv'))
    print(summary)


if __name__ == '__main__':
    main()
