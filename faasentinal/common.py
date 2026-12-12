"""
Shared, framework-free code: paths, session parsing, source/destination markers, preprocessing, tokenization,
80/10/10 split, mu + 3 sigma threshold and the labelled malicious sessions.
(PyTorch is only needed for training; see model.py.)

Data format: one JSON object per line, one line per intercepted packet:
  {"protocol": "HTTP", "type": "IN"|"OUT", "data": {...flattened JSON body...}, "socket": "19", "path": "/", "seq": 0}
A session (one function invocation) starts at seq == 0.
"""
import json
import os
import re

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, 'data')
BENIGN_DIR = os.path.join(DATA_DIR, 'benign')              # validation/<fn>.txt, test/<fn>.txt
MAL_DIR = os.path.join(DATA_DIR, 'malicious')
LABELS_PATH = os.path.join(MAL_DIR, 'attack_labels.csv')
MODELS_DIR = os.path.join(ROOT, 'models')
RESULTS_DIR = os.path.join(ROOT, 'results')
TOKENIZER_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tokenizer', 'bert.json')

FUNCS = ['product-purchase', 'product-purchase-authorize-cc', 'product-purchase-publish', 'product-purchase-get-price',
         'product-photos', 'product-photos-report', 'product-photos-record', 'product-photos-assign']
CLASSES = ['exfiltration', 'control_flow', 'data_manipulation']

PAD, UNK = 0, 1
BERT_VOCAB_SIZE = 30522
CLS_BERT, SEP_BERT = 101, 102
TRAIN_FRACTION, VAL_FRACTION = 0.8, 0.1


def split3(items):
    """80 / 10 / 10 split in file order -> (train, validation, test)."""
    n = len(items)
    a, b = int(n * TRAIN_FRACTION), int(n * (TRAIN_FRACTION + VAL_FRACTION))
    return items[:a], items[a:b], items[b:]


def mu_3sigma(x):
    x = np.asarray(x, dtype=np.float64)
    return float(x.mean() + 3 * x.std(ddof=1))


# ------------------------------------------------------------------------------------------------
# Sessions
# ------------------------------------------------------------------------------------------------
def _parse_line(rec):
    rec['data'] = " ".join([f"{k} {v} " for k, v in rec['data'].items()])
    return rec


def read_raw_sessions(path):
    sessions, cur = [], []
    with open(path, encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            rec = _parse_line(json.loads(line))
            if rec['seq'] == 0 and cur:
                sessions.append(cur)
                cur = []
            cur.append(rec)
    if cur:
        sessions.append(cur)
    return sessions


def packet_meta(r):
    """Source/destination marker placed before each packet: '<protocol> <direction> <target>',
    e.g. 'HTTP OUT product purchase get price' or 'HTTP IN root' (marker format v1)."""
    path = r.get('path')
    if path is None:
        target = 'none'
    elif path in ('/', ''):
        target = 'root'
    else:
        target = re.sub(r'[^A-Za-z0-9]+', ' ', path.replace('/function/', ' ')).strip() or 'root'
    return f"{r.get('protocol', '')} {r.get('type', '')} {target}"


def sentence(session, include_meta=True):
    if include_meta:
        return " ".join(f"{packet_meta(r)} {r['data']}" for r in session)
    return " ".join(r['data'] for r in session)


def _has_failure(session):
    return any('failure' in r['data'] for r in session)


def load_training_file(path, include_meta=True, return_index=False):
    """Full (unsplit) data file as used for training: sessions containing 'failure' and the trailing (possibly
    incomplete) session are dropped. split3() of this list gives the train / validation / test splits."""
    raw = read_raw_sessions(path)
    out = [(i, sentence(s, include_meta)) for i, s in enumerate(raw[:-1]) if not _has_failure(s)]
    return out if return_index else [s for _, s in out]


def load_split_file(path, include_meta=True):
    """A released split file (data/benign/validation|test/<fn>.txt): every session in it."""
    return [sentence(s, include_meta) for s in read_raw_sessions(path)]


# ------------------------------------------------------------------------------------------------
# Preprocessing (in memory; recorded per model in runtime.json)
# ------------------------------------------------------------------------------------------------
_TS_EPOCH = re.compile(r'(?<![0-9])1[4-9][0-9]{11}(?![0-9])')
_TS_ISO = re.compile(r'[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]+)?Z?')
_HEADER_PAIR = re.compile(r'headers\.[A-Za-z0-9_.-]+ \S* ?')
_TS_NS = re.compile(r'(?<![0-9])1[4-9][0-9]{17}(?![0-9])')
_UUID = re.compile(r'[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}')
_IP_PORT = re.compile(r'(?<![0-9.])((?:[0-9]{1,3}\.){3}[0-9]{1,3}):[0-9]{1,5}(?![0-9])')
PREPROCESS_MODES = ('none', 'ts', 'v2')


def normalize_timestamps(text):
    return _TS_ISO.sub('timestamp', _TS_EPOCH.sub('timestamp', text))


def clean_v2(text):
    """v2 (photos functions): drop echoed gateway headers ('headers.*' keys); epoch ns / ms and ISO-8601 ->
    'timestamp', UUID -> 'callid', ip:port -> ip."""
    text = _HEADER_PAIR.sub('', text)
    text = _TS_NS.sub('timestamp', text)
    text = normalize_timestamps(text)
    text = _UUID.sub('callid', text)
    return _IP_PORT.sub(r'\1', text)


def preprocess(text, mode):
    if mode in (None, 'none'):
        return text
    if mode == 'ts':
        return normalize_timestamps(text)
    if mode == 'v2':
        return clean_v2(text)
    raise ValueError(mode)


def runtime_preprocess_mode(rt):
    return rt.get('preprocess') or ('ts' if rt.get('normalize_timestamps') else 'none')


# ------------------------------------------------------------------------------------------------
# Tokenization (BERT WordPiece, uncased)
# ------------------------------------------------------------------------------------------------
_TOKENIZER = None


def get_tokenizer():
    global _TOKENIZER
    if _TOKENIZER is None:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(TOKENIZER_PATH)
        tok.no_padding()
        tok.no_truncation()
        _TOKENIZER = tok
    return _TOKENIZER


def encode(sentences, max_len=None):
    enc = get_tokenizer().encode_batch(sentences)
    if max_len is None:
        return [np.asarray(e.ids, dtype=np.int64) for e in enc]
    return [np.asarray(e.ids[:max_len], dtype=np.int64) for e in enc]


def pad_ids(id_seqs, length):
    out = np.zeros((len(id_seqs), length), dtype=np.int64)
    for i, s in enumerate(id_seqs):
        s = s[:length]
        out[i, :len(s)] = s
    return out


# ------------------------------------------------------------------------------------------------
# Malicious sessions with attack-class labels
# ------------------------------------------------------------------------------------------------
def label_malicious_sessions(function, include_meta=True):
    """Malicious sessions of `function` (data/malicious/<fn>.txt) with their labels from attack_labels.csv:
    attack_class (exfiltration | control_flow | data_manipulation) and attack_id (sessions generated from the same
    attack share an id; used to keep them in the same half in threshold_kfold.py).
    Returns a list of dicts {sentence, attack_class, packet}."""
    import csv
    labels = {int(r['session_index']): r for r in csv.DictReader(open(LABELS_PATH, encoding='utf-8'))
              if r['function'] == function}
    sessions = read_raw_sessions(os.path.join(MAL_DIR, f'{function}.txt'))
    if len(sessions) != len(labels):
        raise ValueError(f'{function}: {len(sessions)} malicious sessions but {len(labels)} labels')
    return [{'sentence': sentence(s, include_meta), 'attack_class': labels[i]['attack_class'],
             'packet': int(labels[i]['attack_id'])} for i, s in enumerate(sessions)]
