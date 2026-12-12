"""
FaaSentinal: per-function CE (cross-entropy) GRU autoencoder trainer.

Final configuration (used for every function; defaults below): teacher-forced decoder with causal copy mechanism,
source/destination markers (--include-meta), relative vocabulary threshold min-df 0.0084, Adam lr 1e-3, early
stopping on the validation loss (patience 10, min-delta 0.3%), 80/10/10 split in file order (train / validation /
test). Batch size, preprocessing and the training-split duplicate cap are per function (PRESETS, as in the paper).

Each function is trained from <data-dir>/<function>.txt (the FULL, unsplit data file); the split is done here.
Output per function: model_ce.onnx + runtime.json (runtime package), training_record.json, model_ce.pt, logs.

Usage:
  python faasentinal/train.py --data-dir /path/to/full_data --functions product-purchase
  python faasentinal/train.py --data-dir data/benign/validation --functions product-purchase-authorize-cc \
         --epochs 2 --output-dir results/smoke_train          # smoke test on the released partial data
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import model as M  # noqa: E402

# per-function settings used in the paper: batch size, preprocessing, training-split duplicate cap
PRESETS = {
    'product-purchase':              dict(batch_size=128, preprocess='none', dedup_cap=0),
    'product-purchase-authorize-cc': dict(batch_size=128, preprocess='none', dedup_cap=0),
    'product-purchase-publish':      dict(batch_size=128, preprocess='none', dedup_cap=0),
    'product-purchase-get-price':    dict(batch_size=32,  preprocess='none', dedup_cap=3),
    'product-photos':                dict(batch_size=16,  preprocess='v2',   dedup_cap=20),
    'product-photos-report':         dict(batch_size=128, preprocess='v2',   dedup_cap=20),
    'product-photos-record':         dict(batch_size=64,  preprocess='v2',   dedup_cap=20),
    'product-photos-assign':         dict(batch_size=16,  preprocess='v2',   dedup_cap=20),
}

TIME_LOG_FIELDS = ['function', 'status', 'raw_lines', 'dataset_samples', 'train_samples', 'test_samples',
                   'max_token_len', 'mean_token_len', 'vocab_size', 'unk_rate_heldout', 'epochs', 'batch_size',
                   'emb_dim', 'device', 'parallel_workers', 'start', 'end', 'data_prep_sec', 'training_sec',
                   'sec_per_epoch', 'total_sec', 'peak_gpu_mem_mb', 'threshold_mean', 'threshold_max',
                   'final_train_loss', 'final_heldout_loss', 'stop_reason', 'decoder_input', 'threshold_calibrated',
                   'baseline_uniform', 'baseline_unigram', 'baseline_given_position', 'baseline_given_previous',
                   'error']


def gpu_free_mb():
    try:
        out = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.total,memory.used',
                                       '--format=csv,noheader,nounits'], text=True)
        total, used = [float(x) for x in out.strip().splitlines()[0].split(',')]
        return total - used
    except Exception:
        return None


def train_one(task):
    """Runs in a worker process. All output goes to <out>/<function>/train.log."""
    import torch
    import torch.nn as nn
    import torch.optim as optim
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fn, args, n_workers = task['function'], dict(task['args']), task['workers']
    for k, v in PRESETS.get(fn, {}).items():          # preset unless given on the command line
        if args.get(k) is None:
            args[k] = v
    for k, v in (('batch_size', 128), ('preprocess', 'none'), ('dedup_cap', 0)):
        if args.get(k) is None:
            args[k] = v
    out_dir = os.path.join(args['output_dir'], fn)
    os.makedirs(out_dir, exist_ok=True)
    log_f = open(os.path.join(out_dir, 'train.log'), 'w', buffering=1)
    sys.stdout = sys.stderr = log_f
    row = {'function': fn, 'status': 'error', 'epochs': args['epochs'], 'batch_size': args['batch_size'],
           'emb_dim': args['emb_dim'], 'parallel_workers': n_workers,
           'start': datetime.now().isoformat(timespec='seconds')}
    try:
        torch.set_num_threads(args['threads_per_worker'])
        device = torch.device(args.get('device') or ('cuda' if torch.cuda.is_available() else 'cpu'))
        row['device'] = str(device)
        if device.type == 'cuda' and args.get('gpu_mem_fraction'):
            # hard cap: on Windows the driver otherwise silently spills GPU memory into system RAM
            # ("sysmem fallback"), which makes training several times slower instead of raising OOM
            torch.cuda.set_per_process_memory_fraction(args['gpu_mem_fraction'] / max(1, n_workers))
        seed = args['seed']
        np.random.seed(seed)
        torch.manual_seed(seed)
        t0 = time.time()

        # ---------------- data (same sessions, IDs, max_len and split as the MSE trainer) -------------
        path = os.path.join(args['data_dir'], f'{fn}.txt')
        with open(path) as f:
            row['raw_lines'] = sum(1 for _ in f)
        sentences = C.load_training_file(path, include_meta=args.get('include_meta', False))
        pmode = args.get('preprocess') or ('ts' if args.get('normalize_ts') else 'none')
        sentences = [C.preprocess(s, pmode) for s in sentences]    # in memory only; the data files are not changed
        ids = C.encode(sentences)
        max_len = max(len(s) for s in ids)
        n_train = int(len(ids) * C.TRAIN_FRACTION)
        train_ids, val_ids, test_ids = C.split3(ids)     # 80 / 10 / 10; test is never used here
        cap = args.get('dedup_cap') or 0
        if cap > 0:   # training split only: keep at most `cap` copies of identical (preprocessed) sessions
            seen, kept = {}, []
            for s in train_ids:
                k = tuple(s)
                seen[k] = seen.get(k, 0) + 1
                if seen[k] <= cap:
                    kept.append(s)
            row['train_before_dedup'], row['train_distinct'] = len(train_ids), len(seen)
            print(f'dedup cap {cap}: training sessions {len(train_ids)} -> {len(kept)} ({len(seen)} distinct)', flush=True)
            train_ids = kept
        if args.get('min_df'):   # relative threshold: fraction of training sessions a token must appear in
            args['min_count'] = max(2, int(round(args['min_df'] * len(train_ids))))
        lookup, bert_ids = M.build_vocab(train_ids, min_count=args.get('min_count', 1))
        print(f"vocabulary: min_df={args.get('min_df')} min_count={args.get('min_count', 1)} -> V={len(bert_ids)}; "
              f"UNK rate train={float(np.mean(np.concatenate(M.remap(train_ids, lookup)) == C.UNK)):.4f}", flush=True)
        V = len(bert_ids)
        tr = M.remap(train_ids, lookup)
        te = M.remap(val_ids, lookup)                   # validation: held-out loss monitoring + thresholds
        row.update(dataset_samples=len(ids), train_samples=len(tr), test_samples=len(te), max_token_len=max_len,
                   mean_token_len=round(float(np.mean([len(s) for s in ids])), 1), vocab_size=V,
                   unk_rate_heldout=float(np.mean(np.concatenate(te) == C.UNK)) if te else 0.0)
        print(f'[{fn}] sessions={len(ids)} train={len(tr)} val={len(te)} test(untouched)={len(test_ids)} max_len={max_len} V={V} '
              f'unk_rate_heldout={row["unk_rate_heldout"]:.5f}', flush=True)

        X = torch.from_numpy(C.pad_ids(tr, max_len)).to(device)
        lens_cpu = torch.tensor([len(s) for s in tr], dtype=torch.int64)
        Xte = torch.from_numpy(C.pad_ids(te, max_len)).to(device)
        lens_te = torch.tensor([len(s) for s in te], dtype=torch.int64)
        baseline = {}

        # ---------------- model / optimiser -------------------------------------------------------
        model = M.GRU_Autoencoder_CE(V, emb_dim=args['emb_dim'], hidden_dim=256, latent_dim=64, num_layers=2,
                                     dropout=0.2, decoder_input=args['decoder_input'], max_len=max_len,
                                     word_dropout=args.get('word_dropout', 0.0), copy=args.get('copy', False)).to(device)
        criterion = nn.CrossEntropyLoss(ignore_index=C.PAD, reduction='sum')
        optimizer = optim.Adam(model.parameters(), lr=args['lr'])
        use_amp = args['amp'] and device.type == 'cuda'
        scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
        gen = torch.Generator().manual_seed(seed)
        bs, max_epochs = args['batch_size'], args['epochs']
        max_batches = args.get('max_batches_per_epoch')
        budget = args['time_budget_min'] * 60 if args.get('time_budget_min') else None
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t_train = time.time()
        row['data_prep_sec'] = round(t_train - t0, 2)
        print(f"config: decoder_input={args['decoder_input']} batch={bs} lr={args['lr']} amp={use_amp} "
              f"clip={args['clip']} bucket={args['bucket']} max_epochs={max_epochs} patience={args['patience']} "
              f"budget_min={args.get('time_budget_min')}\nloss baselines (nats/token): {baseline}", flush=True)

        def batches(N):
            """Random batches; with bucketing, sessions of similar length are grouped (less padding)."""
            perm = torch.randperm(N, generator=gen)
            if not args['bucket']:
                return [perm[i:i + bs] for i in range(0, N, bs)]
            out = []
            chunk = bs * 50
            for c in range(0, N, chunk):
                part = perm[c:c + chunk]
                part = part[torch.argsort(lens_cpu[part], stable=True)]
                out += [part[i:i + bs] for i in range(0, len(part), bs)]
            order = torch.randperm(len(out), generator=gen)
            return [out[i] for i in order]

        @torch.no_grad()
        def heldout_loss():
            model.eval()
            tot = torch.zeros((), device=device)
            ntok = 0
            for i in range(0, Xte.size(0), 64):
                lb = lens_te[i:i + 64]
                xb = Xte[i:i + 64, :int(lb.max())]
                with torch.autocast('cuda', dtype=torch.float16, enabled=use_amp):
                    logits = model(xb, lb)
                tot += criterion(logits.float().reshape(-1, V), xb.reshape(-1))
                ntok += int(lb.sum())
            model.train()
            return (tot / ntok).item()

        model.train()
        history = []          # (epoch, train_loss, heldout_loss, elapsed)
        best, since_best, stop_reason, best_epoch, best_state = float('inf'), 0, 'max_epochs', 0, None
        N = X.size(0)
        for epoch in range(max_epochs):
            t_ep = time.time()
            ep_loss = torch.zeros((), device=device)
            ep_tok = 0
            blist = batches(N)
            report_at = {len(blist) * k // 4 for k in (1, 2, 3)} if len(blist) >= 200 else set()
            for bi, idx in enumerate(blist):
                if max_batches and bi >= max_batches:
                    break
                lb = lens_cpu[idx]
                xb = X[idx.to(device, non_blocking=True), :int(lb.max())]
                with torch.autocast('cuda', dtype=torch.float16, enabled=use_amp):
                    logits = model(xb, lb)
                loss_sum = criterion(logits.float().reshape(-1, V), xb.reshape(-1))
                ntok = int(lb.sum())
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss_sum / ntok).backward()
                if args['clip']:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), args['clip'])
                scaler.step(optimizer)
                scaler.update()
                ep_loss += loss_sum.detach()
                ep_tok += ntok
                if bi in report_at:   # running (cumulative) loss inside long epochs
                    print(f'   epoch {epoch + 1} batch {bi}/{len(blist)}: running loss '
                          f'{(ep_loss / ep_tok).item():.4f}', flush=True)
            train_loss = (ep_loss / max(ep_tok, 1)).item()       # token-weighted mean over the epoch
            ho = heldout_loss() if (epoch + 1) % args['eval_every'] == 0 else float('nan')
            history.append((epoch + 1, train_loss, ho, time.time() - t_train))
            print(f'Epoch [{epoch + 1}/{max_epochs}] train {train_loss:.4f}  held-out {ho:.4f}  '
                  f'({time.time() - t_ep:.1f}s/epoch, elapsed {time.time() - t_train:.0f}s)', flush=True)
            # early stopping: 'val' = validation loss (the 10% validation split; test is never used), keeping the
            # best checkpoint; 'train' = training-loss plateau (previous behaviour)
            watched = ho if args['early_stop_on'] == 'val' else train_loss
            if not np.isnan(watched) and watched < best * (1 - args['min_delta']):
                best, since_best, best_epoch = watched, 0, epoch + 1
                if args['early_stop_on'] == 'val':
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                since_best += 1
            if args['patience'] and since_best >= args['patience']:
                stop_reason = (f'{args["early_stop_on"]}-loss plateau ({args["patience"]} epochs without '
                               f'{args["min_delta"]:.1%} improvement)')
                break
            if budget and time.time() - t_train > budget:
                stop_reason = f'time budget {args["time_budget_min"]} min'
                break
        if args['early_stop_on'] == 'val' and best_state is not None:
            model.load_state_dict(best_state)          # restore the best-validation checkpoint
            stop_reason += f'; restored best validation checkpoint from epoch {best_epoch}'
        if device.type == 'cuda':
            torch.cuda.synchronize()
            row['peak_gpu_mem_mb'] = round(torch.cuda.max_memory_reserved() / 2**20, 1)
        training_sec = time.time() - t_train
        epochs = len(history)
        losses = np.array([h[1] for h in history])
        final_ho = heldout_loss()
        print(f'stopped after {epochs} epochs: {stop_reason}; final validation loss {final_ho:.4f}', flush=True)
        row.update(training_sec=round(training_sec, 2), sec_per_epoch=round(training_sec / epochs, 3),
                   final_train_loss=float(losses[-1]), final_heldout_loss=final_ho, epochs=epochs,
                   stop_reason=stop_reason, decoder_input=args['decoder_input'],
                   **{f'baseline_{k}': v for k, v in baseline.items() if k != 'V'})
        with open(os.path.join(out_dir, 'epoch_losses.csv'), 'w') as f:
            f.write('epoch,train_ce_loss,heldout_ce_loss,elapsed_sec\n')
            for h in history:
                f.write(f'{h[0]},{h[1]:.6f},{h[2]:.6f},{h[3]:.1f}\n')

        plt.figure()
        plt.plot(range(1, epochs + 1), losses, label='train')
        ho_pts = [(h[0], h[2]) for h in history if not np.isnan(h[2])]
        if ho_pts:
            plt.plot(*zip(*ho_pts), label='held-out')
        for k, style in (('given_position', ':'), ('given_previous', '--')):
            if k in baseline:
                plt.axhline(baseline[k], color='gray', linestyle=style, label=f'baseline {k}')
        plt.title(f'{fn} CE loss ({args["decoder_input"]} decoder input)')
        plt.xlabel('Epoch')
        plt.ylabel('Cross-entropy (nats/token)')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(out_dir, 'Epoch vs Training.png'), dpi=150, bbox_inches='tight')
        plt.close()

        # ---------------- held-out errors and thresholds (mu + 3 sigma) ---------------------------
        model.eval()
        mean_nll, max_nll = M.score_batched(model, te, device)
        thr_mean, thr_max = C.mu_3sigma(mean_nll), C.mu_3sigma(max_nll)
        np.savetxt(os.path.join(out_dir, f'{fn}_heldout_mean_nll.txt'), mean_nll, fmt='%.6e')
        np.savetxt(os.path.join(out_dir, f'{fn}_heldout_max_nll.txt'), max_nll, fmt='%.6e')
        for name, errs, thr in (('mean', mean_nll, thr_mean), ('max', max_nll, thr_max)):
            plt.figure()
            plt.hist(errs, bins=50)
            plt.axvline(thr, color='r', linestyle='--', label='mu+3sigma')
            plt.xlabel(f'{name} per-token NLL')
            plt.ylabel('Number of sessions')
            plt.title(f'{fn} held-out {name} NLL')
            plt.legend()
            plt.savefig(os.path.join(out_dir, f'{fn}_heldout_{name}_nll.pdf'), dpi=300, bbox_inches='tight')
            plt.close()
        row.update(threshold_mean=thr_mean, threshold_max=thr_max)
        print(f'threshold mean={thr_mean:.6f} max={thr_max:.6f}; held-out over threshold: '
              f'{int((mean_nll > thr_mean).sum())} (mean), {int((max_nll > thr_max).sum())} (max) of {len(te)}')

        # ---------------- save artefacts ----------------------------------------------------------
        np.save(os.path.join(out_dir, 'vocab_lookup.npy'), lookup)
        json.dump(bert_ids, open(os.path.join(out_dir, 'vocab_bert_ids.json'), 'w'))
        config = dict(vocab_size=V, emb_dim=args['emb_dim'], hidden_dim=256, latent_dim=64, num_layers=2, dropout=0.2,
                      decoder_input=args['decoder_input'], max_len=max_len,
                      word_dropout=args.get('word_dropout', 0.0), copy=args.get('copy', False))
        torch.save({'state_dict': model.state_dict(), 'config': config}, os.path.join(out_dir, 'model_ce.pt'))
        record = {'function': fn, 'seed': seed, 'epochs': epochs, 'stop_reason': stop_reason, 'batch_size': bs,
                  'lr': args['lr'], 'amp': use_amp, 'clip': args['clip'], 'bucket': args['bucket'],
                  'min_count': args.get('min_count', 1), 'min_df': args.get('min_df'),
                  'word_dropout': args.get('word_dropout', 0.0), 'final_train_loss': float(losses[-1]),
                  'final_val_loss': final_ho, 'train_samples': len(tr), 'val_samples': len(te),
                  'test_samples': len(test_ids), 'copy': args.get('copy', False), 'preprocess': pmode, 'dedup_cap': cap,
                  'train_before_dedup': row.get('train_before_dedup'), 'train_distinct': row.get('train_distinct'),
                  'split': '80/10/10', 'early_stop_on': args['early_stop_on'], 'config': config}
        # runtime package: model_ce.onnx (bert ids -> calibrated score) + runtime.json + training_record.json
        runtime, _ = M.finalize_runtime(out_dir, fn, model, lookup, train_ids, val_ids, max_len,
                                        args.get('include_meta', False), device, record,
                                        normalize_ts=args.get('normalize_ts', False), preprocess_mode=pmode)
        row['threshold_calibrated'] = runtime['threshold']
        print(f"runtime.json: {runtime}", flush=True)
        row['status'] = 'ok'
        row['total_sec'] = round(time.time() - t0, 2)
        print(f'[TIME] {fn}: {len(ids)} samples ({row["raw_lines"]} lines), training {training_sec:.2f}s, '
              f'total {row["total_sec"]:.2f}s', flush=True)
    except Exception as e:  # report, never crash the pool
        traceback.print_exc()
        row['error'] = repr(e)[:500]
    row['end'] = datetime.now().isoformat(timespec='seconds')
    json.dump(row, open(os.path.join(out_dir, 'timing.json'), 'w'), indent=2)
    log_f.close()
    return row


def append_time_log(path, row):
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=TIME_LOG_FIELDS, extrasaction='ignore')
        if new:
            w.writeheader()
        w.writerow(row)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', required=True, help='folder with the full (unsplit) <function>.txt data files')
    p.add_argument('--functions', nargs='*', help='default: every <function>.txt in --data-dir')
    p.add_argument('--epochs', type=int, default=500, help='maximum epochs (early stopping may end sooner)')
    p.add_argument('--batch-size', type=int, default=None, help='default: per-function preset')
    p.add_argument('--decoder-input', choices=M.DECODER_INPUTS, default='teacher')
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--amp', action=argparse.BooleanOptionalAction, default=True, help='fp16 mixed precision')
    p.add_argument('--clip', type=float, default=1.0, help='gradient-norm clipping (0 = off)')
    p.add_argument('--bucket', action=argparse.BooleanOptionalAction, default=True,
                   help='group sessions of similar length into a batch (less padding)')
    p.add_argument('--patience', type=int, default=10, help='stop after N epochs without improvement (0=off)')
    p.add_argument('--early-stop-on', choices=['val', 'train'], default='val',
                   help='val: validation loss (10%% split) with best-checkpoint restore; train: training-loss plateau')
    p.add_argument('--min-delta', type=float, default=0.003, help='relative improvement that resets patience')
    p.add_argument('--eval-every', type=int, default=1, help='compute held-out loss every N epochs (monitoring only)')
    p.add_argument('--time-budget-min', type=float, default=0, help='stop training after N minutes (0 = off)')
    p.add_argument('--word-dropout', type=float, default=0.0,
                   help="teacher mode: probability of replacing a decoder input token by UNK during training")
    p.add_argument('--normalize-ts', action='store_true',
                   help='replace timestamps (epoch ms, ISO-8601) by the word timestamp, in memory only')
    p.add_argument('--preprocess', choices=C.PREPROCESS_MODES, default=None,  # default: preset
                   help='in-memory preprocessing: none | ts (timestamps) | v2 (drop echoed headers + timestamps, UUID, ip:port)')
    p.add_argument('--copy', action=argparse.BooleanOptionalAction, default=True,
                   help='causal copy / pointer mechanism in the decoder (tokens can be copied from earlier positions)')
    p.add_argument('--dedup-cap', type=int, default=None,
                   help='training split only: keep at most N copies of identical preprocessed sessions (0 = off)')
    p.add_argument('--device', choices=['cuda', 'cpu'], default=None, help='default: cuda if available')
    p.add_argument('--include-meta', action=argparse.BooleanOptionalAction, default=True,
                   help='prefix each packet with its source/destination (protocol, direction, target function)')
    p.add_argument('--min-df', type=float, default=0.0084,
                   help='relative vocabulary threshold (fraction of training sessions); overrides --min-count')
    p.add_argument('--min-count', type=int, default=1,
                   help='vocabulary keeps tokens seen in >= N training sessions; rarer tokens -> UNK')
    p.add_argument('--gpu-mem-fraction', type=float, default=0.85,
                   help='GPU memory cap shared by all workers (prevents silent spill to system RAM)')
    p.add_argument('--emb-dim', type=int, default=64)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--output-dir', default=os.path.join(C.MODELS_DIR, 'retrained'))
    p.add_argument('--workers', type=int, default=1, help='parallel functions; 0 = size from free GPU memory')
    p.add_argument('--max-workers', type=int, default=4)
    p.add_argument('--per-worker-mb', type=float, default=2500, help='GPU memory budget per worker (auto mode)')
    p.add_argument('--reserve-mb', type=float, default=1024, help='GPU memory left free for other jobs')
    p.add_argument('--threads-per-worker', type=int, default=2)
    p.add_argument('--max-batches-per-epoch', type=int, default=0, help='timing probes only')
    a = p.parse_args()
    a.output_dir = os.path.abspath(a.output_dir)
    os.makedirs(a.output_dir, exist_ok=True)

    funcs = a.functions or sorted(os.path.splitext(f)[0] for f in os.listdir(a.data_dir) if f.endswith('.txt'))
    # largest files first so the long jobs start immediately
    funcs.sort(key=lambda fn: os.path.getsize(os.path.join(a.data_dir, f'{fn}.txt')), reverse=True)

    free = gpu_free_mb()
    if a.workers > 0:
        n = a.workers
    elif free is None:
        n = 1
    else:
        n = int(max(1, min(a.max_workers, (free - a.reserve_mb) // a.per_worker_mb)))
    n = max(1, min(n, len(funcs)))
    print(f'GPU free memory: {free} MB -> {n} parallel worker(s); functions (largest first): {funcs}', flush=True)

    args = dict(data_dir=os.path.abspath(a.data_dir), epochs=a.epochs, batch_size=a.batch_size, emb_dim=a.emb_dim, seed=a.seed, output_dir=a.output_dir,
                threads_per_worker=a.threads_per_worker, max_batches_per_epoch=a.max_batches_per_epoch or None,
                decoder_input=a.decoder_input, lr=a.lr, amp=a.amp, clip=a.clip, bucket=a.bucket,
                patience=a.patience, min_delta=a.min_delta, eval_every=a.eval_every,
                time_budget_min=a.time_budget_min or None, gpu_mem_fraction=a.gpu_mem_fraction,
                min_count=a.min_count, min_df=a.min_df, word_dropout=a.word_dropout, include_meta=a.include_meta,
                early_stop_on=a.early_stop_on, normalize_ts=a.normalize_ts, device=a.device,
                preprocess=a.preprocess, dedup_cap=a.dedup_cap, copy=a.copy)
    tasks = [{'function': fn, 'args': args, 'workers': n} for fn in funcs]
    log_path = os.path.join(a.output_dir, 'training_time_log.csv')
    t0 = time.time()
    ctx = mp.get_context('spawn')
    with ctx.Pool(processes=n, maxtasksperchild=1) as pool:
        for row in pool.imap_unordered(train_one, tasks):
            append_time_log(log_path, row)
            print(f"[{row['status'].upper()}] {row['function']}: samples={row.get('dataset_samples')} "
                  f"max_len={row.get('max_token_len')} V={row.get('vocab_size')} training={row.get('training_sec')}s "
                  f"total={row.get('total_sec')}s {row.get('error') or ''}", flush=True)
    print(f'Total wall time: {time.time() - t0:.2f} seconds', flush=True)


if __name__ == '__main__':
    main()
