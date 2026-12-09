"""CoMo actions for the dynamics model (STA-42): run a trained CoMo IDM over every gap-n frame pair of the train/test .h5
from the precomputed MAE features (scripts/actions/como_features.py), so dynamics training never runs the ViT-L. STA-46: tokenizer-feature
CoMo (STA-43) reads its scripts/actions/tok_features.py npy via --feature-file instead.

Outputs
  - data/<split>_como_z<suffix>.npy  float32 [N, A=Q*L]: row i = raw z(frame i, frame i+gap); the last `gap` rows are 0
    (no pair; no training clip reaches them). Dynamics training reads it through `action_file` (datasets.py).
  - <out-dir>_{full,k<K>}/state.pt  action dirs for `latent_actions_path` (utils.load_como_actions -> models.como.CoMoActions):
    como_path, mode, mean/std of train z (per dim), K k-means centroids of train z (seed 0). Both dirs hold the same stats;
    mode decides whether z is snapped to its centroid before standardizing.
  - <out-dir>_full/summary.json  code histogram on train/test, and the --check agreement numbers.

    python scripts/actions/como_actions.py --como-ckpt results/como_zelda_v1/como/checkpoints/como_step_50000 --out-dir results/como_actions_v1
    python scripts/actions/como_actions.py ... --check   # online encode (MAE on pixels) vs the npy rows on the first test pairs
    python scripts/actions/como_actions.py --como-ckpt results/como_tok_pf_h/como/checkpoints/como_step_20000 --out-dir results/como_actions_pf_h \
        --feature-file 'data/{split}_tok_pf_h.npy' --suffix _pf_h   # STA-46
    python scripts/actions/como_actions.py --como-ckpt results/obj3d_como/como/checkpoints/como_step_20000 --out-dir results/obj3d_como_actions \
        --splits obj3d_train,obj3d_test --fit-split obj3d_train --start-index 0 --gap 1 --k 0 --live   # features from the
        # CoMo checkpoint's own frozen tokenizer, computed on the fly from data/<split>_frames.h5; --k 0: continuous z only
    python scripts/actions/como_actions.py --como-ckpt results/<run>/como/checkpoints/como_step_N --out-dir results/<run>_actions \
        --dataset ZELDA_MORE_TRAIN --splits zelda_test   # multi-file train set: data/zelda_more_train_como_z.npy holds every
        # file's z at its own gap (base 4, 15 fps extras 1) in MultiVideoH5Dataset row order; mean/std and k-means fit on all
"""

import argparse
import json
import os
import time

import h5py
import numpy as np
import torch

from datasets.data_utils import multi_video_files
from datasets.split import segments
from evaluation.action_metrics import kmeans
from models.como import mae_feature_path
from utils.utils import load_como_from_checkpoint, STATE


@torch.no_grad()
def pair_z(idm, feats, gap, batch, device, limit=0):
    # feats: memmap fp16 [N, S, D] -> raw z [N, A] float32 (rows >= N - gap stay 0)
    n = min(len(feats), limit) if limit else len(feats)
    z = np.zeros((n, idm.n_queries * idm.down[-1].out_features), np.float32)
    t0 = time.time()
    for i in range(0, n - gap, batch):
        j = min(i + batch, n - gap)
        fa = torch.from_numpy(np.asarray(feats[i:j])).to(device).float()  # [b, S, D]
        fb = torch.from_numpy(np.asarray(feats[i + gap:j + gap])).to(device).float()
        z[i:j] = idm(fa, fb).flatten(1).cpu().numpy()
        if (i // batch) % 50 == 0:
            print(f'  {j}/{n - gap} pairs, {time.time() - t0:.0f} s', flush=True)
    return z


@torch.no_grad()
def pair_z_live(lam, h5_path, gap, batch, device, limit=0):
    # frames of the .h5 -> features with the CoMo checkpoint's frozen tokenizer (lam.features) -> raw z [N, A] float32
    idm = lam.como.idm
    with h5py.File(h5_path, 'r') as f:
        frames = f['frames']
        n = min(len(frames), limit) if limit else len(frames)
        z = np.zeros((n, idm.n_queries * idm.down[-1].out_features), np.float32)
        t0 = time.time()
        for i in range(0, n - gap, batch):
            j = min(i + batch, n - gap)
            x = torch.from_numpy(frames[i:j + gap]).to(device).permute(0, 3, 1, 2).float() / 127.5 - 1  # [b + gap, C, H, W]
            fx = lam.features(x[:, None]).float()  # [b + gap, S, D]
            z[i:j] = idm(fx[:j - i], fx[gap:]).flatten(1).cpu().numpy()
            if (i // batch) % 50 == 0:
                print(f'  {j}/{n - gap} pairs, {time.time() - t0:.0f} s', flush=True)
    return z


def dataset_z(idm, a):
    # every file of a multi-file dataset, each at its own gap (MAE table next to its .h5) -> (raw z [N, A] concatenated in
    # MultiVideoH5Dataset row order, base file from row 0 so train_dynamics' load_start_index slice lines up; written to
    # <z-dir>/<dataset>_como_z<suffix>.npy) and the fit z [M, A]: pairs inside one segment, base rows from its start index
    parts, fit = [], []
    for h5, gap, start in multi_video_files(a.dataset):
        feats = np.load(mae_feature_path(h5, a.feature_suffix), mmap_mode='r')
        print(f'{h5}: {len(feats)} feature rows, gap {gap}')
        z = pair_z(idm, feats, gap, a.batch, a.device, a.limit)  # [N_file, A], last gap rows 0
        with h5py.File(h5, 'r') as f:
            n_file = len(f['frames'])  # segments() needs the whole file (the table may be a --limit smoke one)
        rows = np.concatenate([np.arange(max(s, start), min(e, len(z)) - gap) for s, e in segments(h5, n_file)
                               if min(e, len(z)) - gap > max(s, start)])  # pairs (r, r + gap) inside one segment
        parts.append(z)
        fit.append(z[rows])
    z = np.concatenate(parts)
    path = f'{a.z_dir}/{a.dataset.lower()}_como_z{a.suffix}.npy'
    np.save(path, z)
    print(f'wrote {path} {z.shape}')
    return z, torch.from_numpy(np.concatenate(fit))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--como-ckpt', required=True)
    p.add_argument('--out-dir', required=True, help='action dirs are <out-dir>_full and <out-dir>_k<K>')
    p.add_argument('--splits', default='zelda_train,zelda_test')
    p.add_argument('--fit-split', default='zelda_train', help='split whose z gives mean/std and the k-means centroids')
    p.add_argument('--dataset', default='', help='multi-file train set (datasets.data_utils.MULTI_VIDEO), fitted instead of --fit-split')
    p.add_argument('--start-index', type=int, default=1000, help='fit rows from here on (ZeldaDataset load_start_index)')
    p.add_argument('--fit-inside-episodes', action='store_true', help='mean/std and k-means from the --fit-split pairs that '
                   'stay inside one episode (short episodes: 1 row in 25 of Push-T pairs two different episodes)')
    p.add_argument('--gap', type=int, default=4)
    p.add_argument('--k', type=int, default=16)
    p.add_argument('--batch', type=int, default=512)
    p.add_argument('--limit', type=int, default=0, help='only the first N rows of each split (smoke)')
    p.add_argument('--suffix', default='', help='output npy suffix (smoke)')
    p.add_argument('--z-dir', default='data', help='where the <split>_como_z<suffix>.npy files go')
    p.add_argument('--feature-suffix', default='', help='MAE npy suffix, e.g. _smoke')
    p.add_argument('--feature-file', default='data/{split}_mae_large{feature_suffix}.npy',
                   help='feature npy per split (format keys split, feature_suffix), e.g. data/{split}_tok_pf_h.npy (STA-43 CoMo)')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--check', type=int, default=0, help='>0: also compare online encode with the npy on N test pairs')
    p.add_argument('--live', action='store_true', help='features from data/<split>_frames.h5 through the CoMo checkpoint\'s own '
                   'frozen tokenizer (per-frame) instead of a feature npy')
    a = p.parse_args()

    lam, _ = load_como_from_checkpoint(a.como_ckpt, a.device)  # CoMoLAM (loads the MAE / tokenizer too, used by --check)
    idm = lam.como.idm.eval()
    zs = {}
    for sp in [s for s in a.splits.split(',') if s]:
        if a.live:
            from models.como import MAEFeatures
            assert not isinstance(lam.features, MAEFeatures) and lam.history == 0, '--live needs a per-frame tokenizer-feature CoMo'
            zs[sp] = pair_z_live(lam, f'data/{sp}_frames.h5', a.gap, a.batch, a.device, a.limit)
        else:
            feats = np.load(a.feature_file.format(split=sp, feature_suffix=a.feature_suffix), mmap_mode='r')
            print(f'{sp}: {len(feats)} feature rows')
            zs[sp] = pair_z(idm, feats, a.gap, a.batch, a.device, a.limit)
        os.makedirs(a.z_dir, exist_ok=True)
        np.save(f'{a.z_dir}/{sp}_como_z{a.suffix}.npy', zs[sp])
        print(f'wrote {a.z_dir}/{sp}_como_z{a.suffix}.npy {zs[sp].shape}')

    if a.dataset:
        a.fit_split = a.dataset.lower()
        zs[a.fit_split], fit = dataset_z(idm, a)
    elif a.fit_inside_episodes:
        z = zs[a.fit_split]
        with h5py.File(f'data/{a.fit_split}_frames.h5', 'r') as f:
            n_file = len(f['frames'])  # segments() needs the whole file (z may be a --limit smoke one)
        rows = np.concatenate([np.arange(max(s, a.start_index), min(e, len(z)) - a.gap) for s, e in segments(f'data/{a.fit_split}_frames.h5', n_file)
                               if min(e, len(z)) - a.gap > max(s, a.start_index)])  # pairs (r, r + gap) inside one episode
        fit = torch.from_numpy(z[rows])  # [M, A]
    else:
        fit = torch.from_numpy(zs[a.fit_split][a.start_index:len(zs[a.fit_split]) - a.gap])  # [M, A] valid pairs only
    mean, std = fit.mean(0), fit.std(0).clamp_min(1e-6)
    centroids = kmeans(fit, a.k, seed=0) if a.k else torch.zeros(0, fit.shape[1])  # [K, A]; --k 0: continuous z only
    summary = {'como_ckpt': a.como_ckpt, 'feature_file': a.feature_file, 'dataset': a.dataset, 'gap': a.gap, 'k': a.k, 'fit_split': a.fit_split, 'fit_rows': len(fit),
               'z_std_mean': float(std.mean()), 'z_std_min': float(std.min()), 'z_std_max': float(std.max())}
    for sp, z in (zs.items() if a.k else ()):
        zz = fit if a.dataset and sp == a.fit_split else torch.from_numpy(z[:len(z) - a.gap])  # dataset: valid pairs only
        codes = torch.cdist(zz, centroids).argmin(1)
        summary[f'{sp}_code_hist'] = torch.bincount(codes, minlength=a.k).tolist()

    if a.check:
        from models.como import CoMoActions
        act = CoMoActions(lam, mean, std, centroids, mode='full').to(a.device)
        sp = [s for s in zs if s != a.fit_split][0] if len(zs) > 1 else a.fit_split
        with h5py.File(f'data/{sp}_frames.h5', 'r') as h5:
            rows = np.arange(min(a.check, len(zs[sp]) - a.gap))
            fr = h5['frames'][:rows[-1] + a.gap + 1]
        x = torch.from_numpy(np.stack([fr[rows], fr[rows + a.gap]], 1)).to(a.device).permute(0, 1, 4, 2, 3).float() / 127.5 - 1
        online = torch.cat([lam.encode(x[i:i + 64]) for i in range(0, len(x), 64)])[:, 0].float().cpu()  # [n, A] raw z
        stored = torch.from_numpy(zs[sp][rows])
        same = (act.codes(online.to(a.device)) == act.codes(stored.to(a.device))).float().mean().item()
        rel = ((online - stored).norm(dim=1) / stored.norm(dim=1)).mean().item()
        summary['check'] = {'split': sp, 'pairs': len(rows), 'code_agreement': same, 'rel_l2': rel}
        print(f'check on {len(rows)} {sp} pairs: k{a.k} code agreement {same:.4f}, mean relative L2 {rel:.4f}')

    for mode in ('full', f'k{a.k}') if a.k else ('full',):
        d = f'{a.out_dir}_{mode}'
        os.makedirs(d, exist_ok=True)
        torch.save({'model_type': 'como_actions', 'como_path': a.como_ckpt, 'mode': mode, 'mean': mean, 'std': std,
                    'centroids': centroids, 'gap': a.gap, 'config': {'model_type': 'como_actions', 'n_actions': a.k}},
                   os.path.join(d, STATE))
        print(f'wrote {d}/{STATE}')
    json.dump(summary, open(f'{a.out_dir}_full/summary.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if 'hist' not in k}))
    for k, v in summary.items():
        if 'hist' in k:
            print(k, v)


if __name__ == '__main__':
    main()
