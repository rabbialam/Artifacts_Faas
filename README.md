# FaaSentinal: training and evaluation code



```
faasentinal/
  common.py            data loading, markers, preprocessing, tokenization, 80/10/10 split
  model.py             CE GRU autoencoder with copy decoder, calibration, ONNX runtime export
  train.py             training (one model per function)
  evaluate.py          scoring with ONNX Runtime (CPU) + summary tables (mu+3sigma and selected k)
  threshold_kfold.py   threshold mu + k*sigma with k selected on one test half, evaluated on the other
  tokenizer/bert.json  BERT WordPiece tokenizer (uncased)
models/ce_copy/<function>/   pre-trained models: model_ce.onnx + runtime.json (+ training_record.json, epoch_losses.csv)
data/benign/validation/      10% validation split per function
data/benign/test/            10% test split per function
data/malicious/              malicious sessions per function + attack_labels.csv
```

Functions: `product-purchase`, `product-purchase-authorize-cc`, `product-purchase-publish`,
`product-purchase-get-price`, `product-photos`, `product-photos-report`, `product-photos-record`,
`product-photos-assign`.

## Data

The benign data of every function is split **80 / 10 / 10 in file order** (train / validation / test). Only the
validation and test splits (20%) are included; the 80% training split is not released.

- **Validation:** early stopping during training, and the detection threshold μ + 3σ of the benign scores.
- **Test:** evaluation only.
- **Malicious:** 680 sessions in three attack classes: exfiltration, control flow and data manipulation.
  `attack_labels.csv` gives each session's class and its `attack_id`; sessions generated from the same attack share
  an `attack_id`.

File format: one JSON object per intercepted packet; a session starts at `"seq": 0`.

```json
{"protocol": "HTTP", "type": "IN", "data": {"user": "...", "id": "20834"}, "socket": "19", "path": "/", "seq": 0}
```

## Setup

```bash
python -m venv venv && source venv/bin/activate     # Windows: venv\Scripts\activate
pip install -r requirements.txt                     # evaluation, CPU only
pip install -r requirements-train.txt               # training (PyTorch; a CUDA GPU is recommended)
```

Tested with Python 3.13.

## Evaluation (pre-trained models)

Run from the repository folder; results are written to `../faasentinal_results/` (outside the repository):

```bash
python faasentinal/evaluate.py --out-dir ../faasentinal_results
```

`evaluate.py` evaluates all 8 functions with ONNX Runtime on CPU (about 8 min on a laptop). Sessions with the same
token length are scored together in one batch (no padding), which gives exactly the scores of one-session-per-call
scoring. For every function it scores the validation split, which sets the threshold μ + 3σ, then the test split and
all malicious sessions. At the end it prints two tables, also saved in `summary_ce_copy.md`:

1. **μ + 3σ:** AUC, threshold, caught attacks, FP, precision, recall and F1 per function, plus an ALL row.
2. **Selected k:** the threshold t = μ + kσ with a per-function k, chosen as follows:
   1. μ and σ come from the benign validation scores, so k = 3 is the default rule.
   2. The test split is divided in two halves:
      - benign sessions: random 50/50 (seed 0);
      - malicious sessions: by `attack_id`, stratified by attack class.
   3. On one half, k is chosen by the best F1 on the precision-recall curve. The threshold is the middle of the
      widest best-F1 score interval.
   4. That k is evaluated on the other half. The halves are then swapped and the counts pooled, so every test
      session is evaluated once, by a threshold that did not see it.

Per-session scores are written to `scores/ce_copy/<function>.csv` in the output folder.

## Training

```bash
python faasentinal/train.py --data-dir <folder with full <function>.txt files> [--functions product-purchase ...]
python faasentinal/evaluate.py --models retrained --out-dir ../faasentinal_results_retrained   # evaluate models/retrained/
```

`train.py` expects the full, unsplit data file of each function and does the 80/10/10 split itself. It uses the
paper's configuration for every function:

- **Architecture:** embedding 64; 2-layer GRU encoder and decoder, hidden size 256; latent 64; dropout 0.2.
- **Decoder:** teacher-forced, with the copy mechanism.
- **Vocabulary:** tokens that appear in fewer than 0.84% of training sessions become UNK.
- **Optimisation:** Adam, lr 1e-3. Early stopping on the validation loss (patience 10, min-delta 0.3%) restores the
  best checkpoint.
- **Score and threshold:** calibrated top-3 score; threshold μ + 3σ on validation.
- **Per-function presets** (`PRESETS` in `train.py`): batch size, preprocessing (`v2` for the photos functions),
  and a cap on identical training sessions.

The output is the same runtime package as in `models/ce_copy/`.

Smoke test with the included data (2 epochs on one function's validation split, a few minutes; the resulting model
is not comparable to the paper's):

```bash
python faasentinal/train.py --data-dir data/benign/validation --functions product-purchase-authorize-cc \
       --epochs 2 --output-dir models/smoke
```
