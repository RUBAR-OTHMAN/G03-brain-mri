"""Combined review gate on dev: send a scan to review if
   confidence < c  OR  (prediction is a tumor AND IoU < t).
Compares it with confidence only (t = 0) at the same review budget.
Dev only: uses the saved per-scan results from p4_trust_triage.ipynb, no model run.

Usage: python P4/combined_gate_dev.py   (from the repo root)
Writes P4/results/dev_combined_gate_grid.csv and P4/results/dev_combined_gate_summary.csv
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, 'results', 'dev_results_unet.csv'))
ok = (df.true == df.pred).values
conf = df.confidence.values
iou = df.iou.values
tumor = (df.pred != 'notumor').values

# 60 confidence cut-offs (the 1st to 30th percentile of dev confidence) x 8 IoU cut-offs = 480 settings
conf_cuts = np.unique(np.round(np.quantile(conf, np.linspace(0.01, 0.30, 60)), 4))
iou_cuts = [0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10]
rows = []
for c in conf_cuts:
    for t in iou_cuts:
        review = (conf < c) | (tumor & (np.nan_to_num(iou, nan=1.0) < t))
        rows.append({'conf_cut': c, 'iou_cut': t, 'sent_to_review': review.mean(),
                     'mistakes_caught': review[~ok].mean(), 'n_caught': int(review[~ok].sum())})
grid = pd.DataFrame(rows)
grid.round(4).to_csv(os.path.join(HERE, 'results', 'dev_combined_gate_grid.csv'), index=False)

summary = []
for budget in [0.10, 0.15, 0.20]:
    s = grid[grid.sent_to_review <= budget + 1e-9]
    best_any = s.sort_values(['mistakes_caught', 'sent_to_review'], ascending=[False, True]).iloc[0]
    best_conf = s[s.iou_cut == 0].sort_values(['mistakes_caught', 'sent_to_review'], ascending=[False, True]).iloc[0]
    summary.append({'review_budget': budget,
                    'confidence_only_caught': round(best_conf.mistakes_caught, 3),
                    'best_combined_caught': round(best_any.mistakes_caught, 3),
                    'best_combined_iou_cut': best_any.iou_cut,
                    'combined_beats_confidence': bool(best_any.mistakes_caught > best_conf.mistakes_caught + 1e-9)})
summary = pd.DataFrame(summary)
summary.to_csv(os.path.join(HERE, 'results', 'dev_combined_gate_summary.csv'), index=False)
print(f'{len(grid)} settings tested on dev ({len(df)} scans, {(~ok).sum()} mistakes)')
print(summary.to_string(index=False))
