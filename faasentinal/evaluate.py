"""
Evaluation of the pre-trained (or re-trained) models with ONNX Runtime on CPU. No PyTorch needed.

For every function:
  1. score the benign VALIDATION split  -> threshold = mu + 3 sigma (the deployed rule)
  2. score the benign TEST split and all malicious sessions
     Sessions with the SAME token length are scored together in one batch (no padding), which gives exactly the
     scores of one-session-per-call scoring (as in the container), only faster. --batch-cells 0 disables batching.
  3. TP / FP / precision / recall / F1 at mu + 3 sigma, ROC AUC, per-class recall
  4. threshold mu + k sigma with k selected on one half of the test split and evaluated on the other half
     (same procedure as threshold_kfold.py)

Models: folders under models/ holding one runtime package (model_ce.onnx + runtime.json) per function:
  ce_copy   : the pre-trained FaaSentinal models
  retrained : output of train.py (if you retrain)

Outputs (default results/):
  scores/<model>/<function>.csv   per-session scores (set = validation | test | malicious)
  mu3sigma_<model>.md / .csv      per-function table + micro-averaged ALL row
  summary_<model>.md / .csv       AUC, mu+3sigma results and selected-k results per function + ALL row

Usage:
  python faasentinal/evaluate.py                                   # CE-copy, all functions
  python faasentinal/evaluate.py --functions product-purchase product-purchase-publish
  python faasentinal/evaluate.py --models retrained --functions product-purchase    # after train.py
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import onnxruntime as ort
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import threshold_kfold as K  # noqa: E402


def make_session(path, threads):
    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = threads
    return ort.InferenceSession(path, so, providers=['CPUExecutionProvider'])


class Progress:
    """One-line text progress bar on stderr (no extra dependency): label, bar, done/total, elapsed time."""

    def __init__(self, label, total, width=30):
        self.label, self.total, self.width, self.done, self.t0 = label, max(1, total), width, 0, time.time()
        self.update(0)

    def update(self, n):
        self.done += n
        frac = min(1.0, self.done / self.total)
        bar = '#' * int(frac * self.width) + '-' * (self.width - int(frac * self.width))
        sys.stderr.write(f'\r{self.label:<38} [{bar}] {self.done}/{self.total} sessions  {time.time() - self.t0:.0f}s')
        sys.stderr.flush()

    def close(self):
        sys.stderr.write('\n')
        sys.stderr.flush()


class CEModel:
    def __init__(self, d, threads=0):
        rt = json.load(open(os.path.join(d, 'runtime.json')))
        self.max_len = int(rt['max_input'])
        self.include_meta = rt.get('marker_format') is not None
        self.pmode = C.runtime_preprocess_mode(rt)
        self.runtime_threshold = float(rt['threshold'])
        self.sess = make_session(os.path.join(d, 'model_ce.onnx'), threads)

    def score(self, sentence):
        ids = C.encode([C.preprocess(sentence, self.pmode)], self.max_len)[0][None, :]
        return float(self.sess.run(['score'], {'bert_ids': ids})[0][0])

    def score_many(self, sentences, batch_cells=6e7, progress=None):
        """Scores of many sessions. Sessions of equal token length are stacked into one batch (no padding: the
        model has no length input, so padding would change the scores). The batch size is bounded so that
        batch * T^2 (copy-attention cells) stays below batch_cells; batch_cells <= 0 scores one session per call."""
        ids = C.encode([C.preprocess(s, self.pmode) for s in sentences], self.max_len)
        out = np.zeros(len(ids))
        by_len = {}
        for i, x in enumerate(ids):
            by_len.setdefault(len(x), []).append(i)
        for T, idx in by_len.items():
            bs = max(1, int(batch_cells // (T * T))) if batch_cells > 0 else 1
            for j in range(0, len(idx), bs):
                chunk = idx[j:j + bs]
                out[chunk] = self.sess.run(['score'], {'bert_ids': np.stack([ids[i] for i in chunk])})[0]
                if progress is not None:
                    progress.update(len(chunk))
        return out


def load_model(d, threads):
    return CEModel(d, threads)


def prf(tp, fn, fp):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--functions', nargs='*', default=C.FUNCS)
    ap.add_argument('--models', nargs='*', default=['ce_copy'],
                    help='folders under --models-dir: ce_copy, or retrained (output of train.py)')
    ap.add_argument('--models-dir', default=C.MODELS_DIR, help='contains <model>/<function>/')
    ap.add_argument('--out-dir', default=C.RESULTS_DIR)
    ap.add_argument('--threads', type=int, default=0, help='ONNX Runtime intra-op threads (0 = default)')
    ap.add_argument('--batch-cells', type=float, default=6e7,
                    help='same-length batching bound: batch * tokens^2 (memory of the copy attention); 0 = off')
    ap.add_argument('--seed', type=int, default=0, help='seed of the benign 50/50 test split (selected-k threshold)')
    a = ap.parse_args()

    for mname in a.models:
        rows, tot = [], dict(tp=0, fn=0, fp=0, n_ben=0, n_mal=0)
        ktot = dict(tp=0, fn=0, fp=0)
        os.makedirs(os.path.join(a.out_dir, 'scores', mname), exist_ok=True)
        for fi, fn in enumerate(a.functions, 1):
            model = load_model(os.path.join(a.models_dir, mname, fn), a.threads)
            im = model.include_meta
            val = C.load_split_file(os.path.join(C.BENIGN_DIR, 'validation', f'{fn}.txt'), im)
            test = C.load_split_file(os.path.join(C.BENIGN_DIR, 'test', f'{fn}.txt'), im)
            mal = C.label_malicious_sessions(fn, im)
            bar = Progress(f'[{fi}/{len(a.functions)}] {fn}', len(val) + len(test) + len(mal))
            s_val = model.score_many(val, a.batch_cells, bar)
            s_test = model.score_many(test, a.batch_cells, bar)
            s_mal = model.score_many([m['sentence'] for m in mal], a.batch_cells, bar)
            bar.close()
            cls = np.array([m['attack_class'] for m in mal])
            with open(os.path.join(a.out_dir, 'scores', mname, f'{fn}.csv'), 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['set', 'index', 'attack_class', 'attack_id', 'score'])
                w.writerows(['validation', i, '', '', repr(float(v))] for i, v in enumerate(s_val))
                w.writerows(['test', i, '', '', repr(float(v))] for i, v in enumerate(s_test))
                w.writerows(['malicious', i, m['attack_class'], m['packet'], repr(float(v))]
                            for i, (m, v) in enumerate(zip(mal, s_mal)))

            thr = C.mu_3sigma(s_val)
            if abs(thr - model.runtime_threshold) > 1e-3 * max(1, thr):
                print(f'  WARNING {fn}: mu+3sigma {thr:.4f} differs from runtime.json {model.runtime_threshold:.4f}')
            tp, fp = int((s_mal > thr).sum()), int((s_test > thr).sum())
            fnn = len(s_mal) - tp
            p, r, f1 = prf(tp, fnn, fp)
            auc = roc_auc_score(np.r_[np.zeros(len(s_test)), np.ones(len(s_mal))], np.r_[s_test, s_mal])
            row = dict(function=fn, n_validation=len(s_val), n_test=len(s_test), n_malicious=len(s_mal), auc=auc,
                       mu=float(s_val.mean()), sigma=float(s_val.std(ddof=1)), threshold=thr,
                       tp=tp, fp=fp, fn=fnn, precision=p, recall=r, f1=f1, fpr=fp / len(s_test),
                       **{f'recall_{c}': float((s_mal[cls == c] > thr).mean()) if (cls == c).any() else None
                          for c in C.CLASSES})
            # selected k: chosen by best F1 on one test half, evaluated on the other half, swapped, pooled
            mu, sd = row['mu'], row['sigma']
            ma, mb = K.folds([m['packet'] for m in mal], cls)
            ba = np.zeros(len(s_test), bool)
            ba[np.random.default_rng(a.seed).permutation(len(s_test))[: len(s_test) // 2]] = True
            bb = ~ba
            ks, ktp, kfn, kfp = [], 0, 0, 0
            for (bc, mc), (be, me) in (((ba, ma), (bb, mb)), ((bb, mb), (ba, ma))):
                t, _ = K.best_f1_threshold(s_test[bc], s_mal[mc])
                ks.append((t - mu) / sd)
                ktp += int((s_mal[me] > t).sum())
                kfn += int((s_mal[me] <= t).sum())
                kfp += int((s_test[be] > t).sum())
            kp, kr, kf1 = prf(ktp, kfn, kfp)
            for k, v in (('tp', ktp), ('fn', kfn), ('fp', kfp)):
                ktot[k] += v
            row.update(k_a=ks[0], k_b=ks[1], thr_a=mu + ks[0] * sd, thr_b=mu + ks[1] * sd, k_tp=ktp, k_fp=kfp,
                       k_fn=kfn, k_precision=kp, k_recall=kr, k_f1=kf1)
            rows.append(row)
            for k, v in (('tp', tp), ('fn', fnn), ('fp', fp), ('n_ben', len(s_test)), ('n_mal', len(s_mal))):
                tot[k] += v

        P, R, F1 = prf(tot['tp'], tot['fn'], tot['fp'])
        with open(os.path.join(a.out_dir, f'mu3sigma_{mname}.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        md = [f'# {mname}: threshold mu + 3 sigma (validation split), evaluated on the test split + malicious sessions',
              '', '| Function | AUC | mu | sigma | Threshold | TP | FP | P | R | F1 | Recall exfil / ctrl / data |',
              '|---|---|---|---|---|---|---|---|---|---|---|']
        for r in rows:
            rc = ' / '.join('-' if r[f'recall_{c}'] is None else f"{r[f'recall_{c}']:.2f}" for c in C.CLASSES)
            md.append(f"| {r['function']} | {r['auc']:.4f} | {r['mu']:.4g} | {r['sigma']:.4g} | {r['threshold']:.4g} "
                      f"| {r['tp']}/{r['n_malicious']} | {r['fp']}/{r['n_test']} | {r['precision']:.3f} "
                      f"| {r['recall']:.3f} | {r['f1']:.3f} | {rc} |")
        md.append(f"| **ALL** | | | | | {tot['tp']}/{tot['n_mal']} | {tot['fp']}/{tot['n_ben']} | {P:.3f} | {R:.3f} "
                  f"| **{F1:.3f}** | |")
        open(os.path.join(a.out_dir, f'mu3sigma_{mname}.md'), 'w').write('\n'.join(md) + '\n')

        # summary: AUC + mu+3sigma + selected k
        kP, kR, kF1 = prf(ktot['tp'], ktot['fn'], ktot['fp'])
        cols = ['function', 'auc', 'threshold', 'tp', 'fp', 'precision', 'recall', 'f1', 'k_a', 'k_b', 'thr_a', 'thr_b',
                'k_tp', 'k_fp', 'k_precision', 'k_recall', 'k_f1', 'n_test', 'n_malicious']
        with open(os.path.join(a.out_dir, f'summary_{mname}.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
            w.writeheader()
            w.writerows(rows)
        t1 = ['**mu + 3 sigma (threshold from the validation split):**', '',
              '| Function | AUC | Threshold | Caught | FP | P | R | F1 |', '|---|---|---|---|---|---|---|---|']
        t2 = ['**Selected k (chosen on one test half, evaluated on the other):**', '',
              '| Function | k (A / B) | Threshold (A / B) | Caught | FP | P | R | F1 |', '|---|---|---|---|---|---|---|---|']
        for r in rows:
            t1.append(f"| {r['function']} | {r['auc']:.4f} | {r['threshold']:.3f} | {r['tp']}/{r['n_malicious']} "
                      f"| {r['fp']}/{r['n_test']} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} |")
            t2.append(f"| {r['function']} | {r['k_a']:.2f} / {r['k_b']:.2f} | {r['thr_a']:.2f} / {r['thr_b']:.2f} "
                      f"| {r['k_tp']}/{r['n_malicious']} | {r['k_fp']} | {r['k_precision']:.3f} | {r['k_recall']:.3f} "
                      f"| {r['k_f1']:.3f} |")
        t1.append(f"| **ALL** | | | {tot['tp']}/{tot['n_mal']} | {tot['fp']}/{tot['n_ben']} | {P:.3f} | {R:.3f} "
                  f"| **{F1:.3f}** |")
        t2.append(f"| **ALL** | | | {ktot['tp']}/{tot['n_mal']} | {ktot['fp']}/{tot['n_ben']} | {kP:.3f} | {kR:.3f} "
                  f"| **{kF1:.3f}** |")
        tables = '\n'.join(t1) + '\n\n' + '\n'.join(t2) + '\n'
        open(os.path.join(a.out_dir, f'summary_{mname}.md'), 'w').write(tables)
        print(tables)


if __name__ == '__main__':
    main()
