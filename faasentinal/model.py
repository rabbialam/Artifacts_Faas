"""
CE autoencoder (training side; needs PyTorch).

GRU autoencoder over per-function token ids: embedding 64, 2-layer GRU encoder/decoder (hidden 256), latent 64,
teacher-forced decoder (previous token + position embedding) with a causal copy (pointer) mechanism.
Per-token reconstruction error e_t = -log P(token_t); the deployed session score is the mean of the 3 largest
calibrated errors z_t = (e_t - mu[prev, tok]) / sd[prev, tok] (statistics from training sessions).
finalize_runtime() exports the runtime package: model_ce.onnx (BERT ids -> score) + runtime.json.
"""
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn

from common import PAD, UNK, BERT_VOCAB_SIZE, CLS_BERT, SEP_BERT, mu_3sigma, pad_ids


def build_vocab(train_id_seqs, min_count=1):
    """Per-function vocabulary: 0=PAD, 1=UNK, 2.. = BERT ids seen in >= min_count training sessions."""
    if min_count > 1:
        df = np.bincount(np.concatenate([np.unique(s) for s in train_id_seqs]), minlength=BERT_VOCAB_SIZE)
        seen = np.nonzero(df >= min_count)[0]
    else:
        seen = np.unique(np.concatenate(train_id_seqs))
    seen = seen[seen != 0]
    lookup = np.full(BERT_VOCAB_SIZE, UNK, dtype=np.int64)
    lookup[0] = PAD
    lookup[seen] = np.arange(2, 2 + len(seen), dtype=np.int64)
    return lookup, [0, -1] + seen.tolist()


def remap(id_seqs, lookup):
    return [lookup[s] for s in id_seqs]


DECODER_INPUTS = ('zeros', 'position', 'teacher')


class GRU_Autoencoder_CE(nn.Module):
    """Same GRU sizes / dropout as the MSE GRU_Autoencoder; categorical input and output.

    decoder_input:
      'zeros'    : all-zero decoder input (mirrors the MSE model; the decoder must count positions on its own,
                   which fails on sessions of ~2000 tokens - kept only as a baseline)
      'position' : learned position embedding as decoder input (non-autoregressive; position-aware)
      'teacher'  : embedding of the PREVIOUS token (+ position embedding) as decoder input (teacher forcing).
                   The token at position t is never an input for predicting itself, so NLL(t) remains a fair
                   anomaly score; scoring is still one parallel forward pass (no autoregressive decoding).
    """

    def __init__(self, vocab_size, emb_dim=64, hidden_dim=256, latent_dim=64, num_layers=2, dropout=0.2,
                 decoder_input='zeros', max_len=4096, word_dropout=0.0, copy=False, attn_dim=64):
        super().__init__()
        # copy=True (pointer-generator, causal): the output at position t mixes the vocabulary softmax with a copy
        # distribution over the tokens at EARLIER positions j < t of the same session, selected by matching decoder
        # states (context before t vs context before j). A value repeated in a session (card, user, price) becomes
        # cheap to predict; a value that differs from its earlier occurrence cannot be copied and stays expensive.
        # The token at t is never visible when predicting t, so the autoencoder cannot copy itself.
        # forward() then returns log-probabilities (log_softmax of them is the identity, so all scoring code is unchanged).
        self.copy = copy
        if copy:
            assert decoder_input == 'teacher', 'copy mechanism needs teacher-forced decoder states'
            self.q_proj = nn.Linear(hidden_dim, attn_dim)
            self.k_proj = nn.Linear(hidden_dim, attn_dim)
            self.gate = nn.Linear(2 * hidden_dim, 1)
            self.attn_scale = attn_dim ** -0.5
        assert decoder_input in DECODER_INPUTS
        # word dropout (training only, 'teacher' mode): previous-token decoder inputs are replaced by UNK with this
        # probability, so the decoder must use the latent (whole-session summary) instead of only local context
        self.word_dropout = word_dropout
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.decoder_input = decoder_input
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.encoder_gru = nn.GRU(emb_dim, hidden_dim, num_layers=num_layers, batch_first=True, dropout=dropout)
        self.fc_enc = nn.Linear(hidden_dim, latent_dim)
        self.fc_dec = nn.Linear(latent_dim, hidden_dim)
        dec_in_dim = hidden_dim if decoder_input == 'zeros' else emb_dim
        if decoder_input != 'zeros':
            self.pos_embedding = nn.Embedding(max_len, emb_dim)
        self.decoder_gru = nn.GRU(dec_in_dim, hidden_dim, num_layers=num_layers, batch_first=True, dropout=dropout)
        self.fc_out = nn.Linear(hidden_dim, vocab_size)   # logits, no sigmoid

    def forward(self, ids, lengths=None):
        emb = self.embedding(ids)                                         # (B, T, E)
        if lengths is not None:
            packed = nn.utils.rnn.pack_padded_sequence(emb, lengths, batch_first=True, enforce_sorted=False)
            _, h = self.encoder_gru(packed)
        else:
            _, h = self.encoder_gru(emb)
        latent = self.fc_enc(h[-1])                                       # (B, latent)
        dec_h = self.fc_dec(latent).unsqueeze(0).repeat(self.num_layers, 1, 1)
        if self.decoder_input == 'zeros':
            dec_in = torch.zeros_like(emb[:, :, :1]).expand(-1, -1, self.hidden_dim).contiguous()
        else:
            pos = torch.cumsum(torch.ones_like(ids), dim=1) - 1           # 0..T-1 (ONNX-friendly arange)
            dec_in = self.pos_embedding(pos)
            if self.decoder_input == 'teacher':
                prev = torch.cat([torch.zeros_like(ids[:, :1]), ids[:, :-1]], dim=1)   # shift right, PAD=BOS
                if self.training and self.word_dropout > 0:
                    drop = (torch.rand(prev.shape, device=prev.device) < self.word_dropout) & (prev != PAD)
                    prev = prev.masked_fill(drop, UNK)
                dec_in = dec_in + self.embedding(prev)
        dec_out, _ = self.decoder_gru(dec_in, dec_h)
        if not self.copy:
            return self.fc_out(dec_out)                                   # (B, T, V_f)
        if torch.is_autocast_enabled():          # mixture of probabilities: keep it in fp32
            with torch.autocast(device_type=dec_out.device.type, enabled=False):
                return self._copy_logprobs(ids, dec_out)
        return self._copy_logprobs(ids, dec_out)

    def _copy_logprobs(self, ids, dec_out):
        h = dec_out.float()
        V = self.fc_out.out_features
        p_vocab = torch.softmax(self.fc_out(h), dim=-1)                   # (B, T, V)
        q, k = self.q_proj(h), self.k_proj(h)
        att = torch.matmul(q, k.transpose(1, 2)) * self.attn_scale        # (B, T_query, T_key)
        pos = torch.cumsum(torch.ones_like(ids), dim=1) - 1               # 0..T-1
        allowed = (pos.unsqueeze(1) < pos.unsqueeze(2)) & (ids != PAD).unsqueeze(1)   # key j < query t, j not PAD
        att = att.masked_fill(~allowed, -1e4)
        w = torch.softmax(att, dim=-1) * allowed.float()                  # rows with no allowed key -> all zero
        has_key = allowed.any(dim=-1, keepdim=True).float()               # (B, T, 1)
        onehot = nn.functional.one_hot(ids, V).float()                    # (B, T_key, V)
        p_copy = torch.matmul(w, onehot)                                  # (B, T, V)
        ctx = torch.matmul(w, h)                                          # (B, T, H)
        g = torch.sigmoid(self.gate(torch.cat([h, ctx], dim=-1)))         # P(generate)
        g = has_key * g + (1 - has_key)                                   # nothing to copy -> generate
        return torch.log(g * p_vocab + (1 - g) * p_copy + 1e-9)          # (B, T, V) log-probabilities


class CEScorer(nn.Module):
    """Per-sequence anomaly scores: mean and max per-token NLL over non-PAD positions."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, ids, lengths=None):
        logits = self.model(ids, lengths)
        logp = torch.log_softmax(logits, dim=-1)
        nll = -logp.gather(2, ids.unsqueeze(-1)).squeeze(-1)             # (B, T)
        mask = (ids != PAD).to(nll.dtype)
        nll = nll * mask
        mean_nll = nll.sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        max_nll = nll.amax(dim=1)
        return mean_nll, max_nll


COPY_EVAL_BUDGET = 6e7        # copy models: batch * T^2 attention cells per evaluation batch (bounds GPU memory)


def eval_batch_size(model, seqs, bs):
    """Evaluation batch size; for copy models the (B, T, T) attention is bounded by COPY_EVAL_BUDGET."""
    if getattr(model, 'copy', False) and len(seqs):
        T = max(len(s) for s in seqs)
        bs = max(1, min(bs, int(COPY_EVAL_BUDGET // (T * T))))
    return bs


@torch.no_grad()
def score_batched(model, id_seqs, device, batch_size=128):
    """Mean/max NLL for a list of local-id sequences (variable length)."""
    scorer = CEScorer(model).to(device).eval()
    batch_size = eval_batch_size(model, id_seqs, batch_size)
    means, maxes = [], []
    for i in range(0, len(id_seqs), batch_size):
        chunk = id_seqs[i:i + batch_size]
        lens = torch.tensor([len(s) for s in chunk], dtype=torch.int64)
        x = torch.from_numpy(pad_ids(chunk, int(lens.max()))).to(device)
        m, mx = scorer(x, lens)
        means.append(m.cpu())
        maxes.append(mx.cpu())
    return torch.cat(means).numpy(), torch.cat(maxes).numpy()



# --------------------------------------------------------------------------------------
# Runtime package: calibrated reconstruction error, single score, single ONNX model
# --------------------------------------------------------------------------------------
MARKER_FORMAT = 'v1'          # packet_meta(): '<protocol> <direction> <target>' before each packet's data
CLS_BERT, SEP_BERT = 101, 102
CAL_MIN_COUNT = 20            # (prev, token) pairs seen fewer times use the global statistics
CAL_SD_FLOOR = 0.5            # lower bound on sigma, so near-deterministic tokens do not explode
CAL_TOPK = 3                  # session score = mean of the k largest calibrated token errors
CAL_SAMPLE = 4000             # training sessions used to estimate the calibration statistics


class RuntimeScorer(nn.Module):
    """What runs in the function container. Input: BERT WordPiece ids (int64 [B, T], 0 = padding).
    1. remap BERT ids -> function vocabulary (rare tokens -> UNK)            [constant table]
    2. CE autoencoder -> per-token reconstruction error e_t = -log P(token_t)
    3. calibrated error z_t = (e_t - mu[prev_t, token_t]) / sd[prev_t, token_t]  [constant tables, from training data]
    4. session score = mean of the CAL_TOPK largest z_t (CLS / SEP / padding excluded)
    Outputs: score [B], token_error [B, T]."""

    def __init__(self, model, lookup, mu, sd):
        super().__init__()
        self.model = model
        self.V = int(model.fc_out.out_features)
        self.register_buffer('remap', torch.as_tensor(lookup, dtype=torch.int64))
        self.register_buffer('mu', torch.as_tensor(mu, dtype=torch.float32))
        self.register_buffer('sd', torch.as_tensor(sd, dtype=torch.float32))
        self.cls_id, self.sep_id = int(lookup[CLS_BERT]), int(lookup[SEP_BERT])

    def forward(self, bert_ids, lengths=None):
        ids = self.remap[bert_ids]
        logits = self.model(ids, lengths)
        nll = -torch.log_softmax(logits.float(), dim=-1).gather(2, ids.unsqueeze(-1)).squeeze(-1)
        prev = torch.cat([torch.zeros_like(ids[:, :1]), ids[:, :-1]], dim=1)
        key = prev * self.V + ids
        z = (nll - self.mu[key]) / self.sd[key]
        valid = (ids != PAD) & (ids != self.cls_id) & (ids != self.sep_id)
        z = torch.where(valid, z, torch.full_like(z, -1e4))
        score = torch.topk(z, CAL_TOPK, dim=1).values.mean(dim=1)
        return score, nll * (ids != PAD).to(nll.dtype)


@torch.no_grad()
def token_errors(model, local_seqs, device, bs=64):
    model.eval()
    bs = eval_batch_size(model, local_seqs, bs)
    out = []
    for i in range(0, len(local_seqs), bs):
        chunk = local_seqs[i:i + bs]
        lens = torch.tensor([len(s) for s in chunk])
        x = torch.from_numpy(pad_ids(chunk, int(lens.max()))).to(device)
        nll = -torch.log_softmax(model(x, lens).float(), -1).gather(2, x.unsqueeze(-1)).squeeze(-1).cpu().numpy()
        out += [nll[j, :lens[j]] for j in range(len(chunk))]
    return out


def calibration_tables(model, local_train_seqs, V, device, seed=0):
    """mu / sd of the per-token reconstruction error for every (previous token, token) pair, estimated on
    (a sample of) TRAINING benign sessions only. Dense V*V tables (pairs with < CAL_MIN_COUNT occurrences
    fall back to the global mean / sd)."""
    rng = random.Random(seed)
    idx = rng.sample(range(len(local_train_seqs)), min(CAL_SAMPLE, len(local_train_seqs)))
    seqs = [local_train_seqs[i] for i in idx]
    errs = token_errors(model, seqs, device)
    s, sq, cnt = np.zeros(V * V), np.zeros(V * V), np.zeros(V * V)
    for ids, e in zip(seqs, errs):
        key = np.r_[0, ids[:-1]] * V + ids
        np.add.at(s, key, e)
        np.add.at(sq, key, e * e)
        np.add.at(cnt, key, 1)
    allv = np.concatenate(errs)
    gmu, gsd = float(allv.mean()), max(float(allv.std()), CAL_SD_FLOOR)
    ok = cnt >= CAL_MIN_COUNT
    mu = np.where(ok, s / np.maximum(cnt, 1), gmu)
    sd = np.where(ok, np.maximum(np.sqrt(np.maximum(sq / np.maximum(cnt, 1) - mu ** 2, 0)), CAL_SD_FLOOR), gsd)
    return mu.astype(np.float32), sd.astype(np.float32), int(ok.sum())


@torch.no_grad()
def runtime_scores(scorer, bert_seqs, device, bs=64):
    scorer.eval()
    bs = eval_batch_size(scorer.model, bert_seqs, bs)
    scores, errs = [], []
    for i in range(0, len(bert_seqs), bs):
        chunk = bert_seqs[i:i + bs]
        lens = torch.tensor([len(s) for s in chunk])
        x = torch.from_numpy(pad_ids(chunk, int(lens.max()))).to(device)
        sc, e = scorer(x, lens)
        scores.append(sc.cpu().numpy())
        e = e.cpu().numpy()
        errs += [e[j, :lens[j]] for j in range(len(chunk))]
    return np.concatenate(scores), errs


def finalize_runtime(out_dir, fn, model, lookup, train_bert, held_bert, max_len, include_meta, device, record,
                     normalize_ts=False, preprocess_mode=None):
    """Builds the runtime package for one function:
       model_ce.onnx  (bert ids -> calibrated session score, + per-token errors)
       runtime.json   (only what the container needs)
       training_record.json (everything else; not deployed)."""
    V = int(model.fc_out.out_features)
    mu, sd, n_pairs = calibration_tables(model, remap(train_bert, lookup), V, device)
    scorer = RuntimeScorer(model, lookup, mu, sd).to(device).eval()
    held_score, held_err = runtime_scores(scorer, held_bert, device)
    threshold = mu_3sigma(held_score)
    held_mean = np.array([e[e > 0].mean() if (e > 0).any() else 0.0 for e in held_err])
    held_max = np.array([e.max() for e in held_err])
    np.savetxt(os.path.join(out_dir, f'{fn}_heldout_score.txt'), held_score, fmt='%.6e')
    # ONNX export (CPU, batch 1 at runtime)
    scorer_cpu = RuntimeScorer(model.cpu().eval(), lookup, mu, sd).eval()
    dummy = torch.tensor([[CLS_BERT] + [1000 + i for i in range(14)] + [SEP_BERT]], dtype=torch.int64)
    torch.onnx.export(scorer_cpu, (dummy,), os.path.join(out_dir, 'model_ce.onnx'), export_params=True,
                      opset_version=13, do_constant_folding=True, input_names=['bert_ids'],
                      output_names=['score', 'token_error'],
                      dynamic_axes={'bert_ids': {0: 'batch', 1: 'seq'}, 'score': {0: 'batch'},
                                    'token_error': {0: 'batch', 1: 'seq'}}, dynamo=False)
    model.to(device)
    runtime = {'function': fn, 'max_input': int(max_len), 'marker_format': MARKER_FORMAT if include_meta else None,
               'normalize_timestamps': bool(normalize_ts) or preprocess_mode in ('ts', 'v2'),
               'preprocess': preprocess_mode or ('ts' if normalize_ts else 'none'),
               'score': f'calibrated_top{CAL_TOPK}', 'threshold': threshold}
    json.dump(runtime, open(os.path.join(out_dir, 'runtime.json'), 'w'), indent=2)
    record = dict(record)
    record.update(threshold_calibrated=threshold, threshold_mean=mu_3sigma(held_mean), threshold_max=mu_3sigma(held_max),
                  heldout_score_mu=float(held_score.mean()), heldout_score_sd=float(held_score.std(ddof=1)),
                  calibration={'pairs_with_own_stats': n_pairs, 'min_count': CAL_MIN_COUNT, 'sd_floor': CAL_SD_FLOOR,
                               'topk': CAL_TOPK, 'sample_sessions': min(CAL_SAMPLE, len(train_bert))},
                  include_meta=include_meta, max_input=int(max_len))
    json.dump(record, open(os.path.join(out_dir, 'training_record.json'), 'w'), indent=2)
    return runtime, record
