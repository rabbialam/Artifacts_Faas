"""
Threshold selection t = mu + k * sigma with k chosen on one half of the test split and evaluated on the other half.

  1. mu, sigma : mean / std of the benign VALIDATION scores (mu + 3 sigma is k = 3, the deployed default rule).
  2. Split the TEST data in two halves:
       benign    : random 50/50 (seed 0)
       malicious : by attack_id, stratified by attack class (all sessions generated from one attack stay in
                   the same half)
  3. Calibration half: k with the best F1 on the precision-recall curve. F1 is constant between consecutive
     scores, so the threshold is placed in the middle of the widest best-F1 interval.
  4. Evaluation half: TP / FP with that threshold; then swap the halves and pool the counts. Every test session is
     evaluated exactly once, by a threshold that did not see it.

Input : <scores-dir>/<function>.csv written by evaluate.py (default results/scores/ce_copy)
Output: <out-dir>/threshold_kfold.{md,csv}  (default results/)
"""
import argparse
import csv
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402


def metrics(tp, fn, fp, n_ben):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return dict(tp=tp, fn=fn, fp=fp, precision=p, recall=r, f1=2 * p * r / (p + r) if p + r else 0.0,
                fpr=fp / n_ben if n_ben else 0.0)


def folds(packets, classes):
    """2-fold split of attack ids, stratified by class (alternate ids of each class)."""
    fa = set()
    for c in C.CLASSES:
        ps = sorted({p for p, k in zip(packets, classes) if k == c})
        fa |= set(ps[0::2])
    a = np.array([p in fa for p in packets])
    return a, ~a


def best_f1_threshold(ben, mal):
    """Middle of the widest score interval with the best F1 (flagged if score > t). Returns (t, F1)."""
    s = np.unique(np.r_[ben, mal])
    cand = np.r_[s[0] - 1.0, (s[:-1] + s[1:]) / 2, s[-1] + 1.0]
    lo = np.r_[s[0] - 1.0, s[:-1], s[-1]]
    hi = np.r_[s[0], s[1:], s[-1] + 1.0]
    tp = (mal[None, :] > cand[:, None]).sum(1)
    fp = (ben[None, :] > cand[:, None]).sum(1)
    p = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 0.0)
    r = tp / len(mal)
    f1 = np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0.0)
    best = np.flatnonzero(np.isclose(f1, f1.max()))
    i = best[np.argmax((hi - lo)[best])]
    return float(cand[i]), float(f1[i])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scores-dir', default=os.path.join(C.RESULTS_DIR, 'scores', 'ce_copy'))
    ap.add_argument('--out-dir', default=C.RESULTS_DIR)
    ap.add_argument('--functions', nargs='*', default=C.FUNCS)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    rows = []
    tot = {r: dict(tp=0, fn=0, fp=0, n=0) for r in ('mu3s', 'kfold')}
    for fn in a.functions:
        sc = list(csv.DictReader(open(os.path.join(a.scores_dir, f'{fn}.csv'))))
        val = np.array([float(r['score']) for r in sc if r['set'] == 'validation'])
        ben = np.array([float(r['score']) for r in sc if r['set'] == 'test'])
        mrows = [r for r in sc if r['set'] == 'malicious']
        mal = np.array([float(r['score']) for r in mrows])
        cls = np.array([r['attack_class'] for r in mrows])
        packets = [int(r['attack_id']) for r in mrows]
        mu, sd = float(val.mean()), float(val.std(ddof=1))
        t3 = mu + 3 * sd
        auc = roc_auc_score(np.r_[np.zeros(len(ben)), np.ones(len(mal))], np.r_[ben, mal])
        m3 = metrics(int((mal > t3).sum()), int((mal <= t3).sum()), int((ben > t3).sum()), len(ben))

        ma, mb = folds(packets, cls)
        rng = np.random.default_rng(a.seed)
        ba = np.zeros(len(ben), bool)
        ba[rng.permutation(len(ben))[: len(ben) // 2]] = True
        bb = ~ba
        tp = fnn = fp = 0
        ks = []
        for (bc, mc), (be, me) in (((ba, ma), (bb, mb)), ((bb, mb), (ba, ma))):
            t, _ = best_f1_threshold(ben[bc], mal[mc])
            ks.append((t - mu) / sd)
            tp += int((mal[me] > t).sum())
            fnn += int((mal[me] <= t).sum())
            fp += int((ben[be] > t).sum())
        mk = metrics(tp, fnn, fp, len(ben))
        rows.append(dict(function=fn, auc=auc, mu=mu, sigma=sd, thr_3s=t3, k_a=ks[0], k_b=ks[1],
                         thr_a=mu + ks[0] * sd, thr_b=mu + ks[1] * sd, n_benign=len(ben), n_attack=len(mal),
                         **{f'mu3s_{k}': v for k, v in m3.items()}, **{f'kfold_{k}': v for k, v in mk.items()}))
        for name, m in (('mu3s', m3), ('kfold', mk)):
            for k in ('tp', 'fn', 'fp'):
                tot[name][k] += m[k]
            tot[name]['n'] += len(ben)
    allm = {name: metrics(t['tp'], t['fn'], t['fp'], t['n']) for name, t in tot.items()}

    with open(os.path.join(a.out_dir, 'threshold_kfold.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md = ['# Threshold mu + k*sigma, k selected by best F1 on one test half, evaluated on the other half', '',
          '| Function | AUC | mu | sigma | mu+3sigma | k (A / B) | Threshold (A / B) | mu+3sigma: TP | FP | P | R | F1 '
          '| Selected k: TP | FP | P | R | F1 |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        md.append(f"| {r['function']} | {r['auc']:.4f} | {r['mu']:.2f} | {r['sigma']:.2f} | {r['thr_3s']:.2f} "
                  f"| {r['k_a']:.2f} / {r['k_b']:.2f} | {r['thr_a']:.2f} / {r['thr_b']:.2f} "
                  f"| {r['mu3s_tp']}/{r['n_attack']} | {r['mu3s_fp']}/{r['n_benign']} | {r['mu3s_precision']:.3f} "
                  f"| {r['mu3s_recall']:.3f} | {r['mu3s_f1']:.3f} "
                  f"| {r['kfold_tp']}/{r['n_attack']} | {r['kfold_fp']}/{r['n_benign']} | {r['kfold_precision']:.3f} "
                  f"| {r['kfold_recall']:.3f} | {r['kfold_f1']:.3f} |")
    n_att, n_ben = sum(r['n_attack'] for r in rows), sum(r['n_benign'] for r in rows)
    a3, ak = allm['mu3s'], allm['kfold']
    md.append(f"| **ALL** | | | | | | | {a3['tp']}/{n_att} | {a3['fp']}/{n_ben} | {a3['precision']:.3f} "
              f"| {a3['recall']:.3f} | **{a3['f1']:.3f}** | {ak['tp']}/{n_att} | {ak['fp']}/{n_ben} "
              f"| {ak['precision']:.3f} | {ak['recall']:.3f} | **{ak['f1']:.3f}** |")
    open(os.path.join(a.out_dir, 'threshold_kfold.md'), 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
