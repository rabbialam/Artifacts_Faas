"""
Evaluation of the pre-trained (or re-trained) models with ONNX Runtime on CPU. No PyTorch needed.

For every function:
  1. score the benign VALIDATION split  -> threshold = mu + 3 sigma (the deployed rule)
  2. score the benign TEST split and all malicious sessions (one session per inference call, as in the container)
  3. TP / FP / precision / recall / F1 at mu + 3 sigma, ROC AUC, per-class recall

Models: folders under models/ holding one runtime package (model_ce.onnx + runtime.json) per function:
  ce_copy   : the pre-trained FaaSentinal models
  retrained : output of train.py (if you retrain)

Outputs (default results/):
  scores/<model>/<function>.csv   per-session scores (set = validation | test | malicious)
  mu3sigma_<model>.md / .csv      per-function table + micro-averaged ALL row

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


def make_session(path, threads):
    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = threads
    return ort.InferenceSession(path, so, providers=['CPUExecutionProvider'])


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
    a = ap.parse_args()

    for mname in a.models:
        rows, tot = [], dict(tp=0, fn=0, fp=0, n_ben=0, n_mal=0)
        os.makedirs(os.path.join(a.out_dir, 'scores', mname), exist_ok=True)
        for fn in a.functions:
            t0 = time.time()
            model = load_model(os.path.join(a.models_dir, mname, fn), a.threads)
            im = model.include_meta
            val = C.load_split_file(os.path.join(C.BENIGN_DIR, 'validation', f'{fn}.txt'), im)
            test = C.load_split_file(os.path.join(C.BENIGN_DIR, 'test', f'{fn}.txt'), im)
            mal = C.label_malicious_sessions(fn, im)
            s_val = np.array([model.score(s) for s in val])
            s_test = np.array([model.score(s) for s in test])
            s_mal = np.array([model.score(m['sentence']) for m in mal])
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
            rows.append(row)
            for k, v in (('tp', tp), ('fn', fnn), ('fp', fp), ('n_ben', len(s_test)), ('n_mal', len(s_mal))):
                tot[k] += v
            print(f'[{mname}] {fn}: AUC {auc:.4f} thr {thr:.4g} TP {tp}/{len(s_mal)} FP {fp}/{len(s_test)} '
                  f'P {p:.3f} R {r:.3f} F1 {f1:.3f} ({time.time() - t0:.0f}s)', flush=True)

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
        print('\n'.join(md))


if __name__ == '__main__':
    main()
