"""Diagnostics of one joint checkpoint (evaluation only): train vs held-out gap, flow loss per noise level, sampling steps and seeds,
where the error sits. Run from the run folder with PYTHONPATH=$PWD:  python experiments/joint/diagnose.py <checkpoint dir> <out dir>"""

import copy
import json
import os
import sys
import time
from collections import defaultdict

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from PIL import Image

from evaluation.image_metrics import psnr, try_lpips
from evaluation.link_box import judge_boxes, box_lpips, motion_weights, motion_weighted_psnr, overlay_windows
from evaluation.motion import MIN_MOVING_PX, best_shift as eval_shift, motion_box, moving_pixel_mask, revealed_strip_scores
from evaluation.windows import load_window_batch, to_model_range, to_unit
from experiments.joint.data import starts_with_past
from experiments.joint.model import JointModel
from experiments.joint.predictor import EMA_FILE, eval_parts, model_kwargs, shifts_onto_next
from experiments.joint.train import PROBE_LEVELS
from experiments.small_action.dynamics_score import group_masks
from experiments.small_action.eval import LINK_BOXES, TEST_H5, subset_windows
from experiments.small_action.shift import best_shift as pair_shift, known_mse, shift_frames
from experiments.small_action.train import drawable_starts

CKPT, OUT = sys.argv[1], sys.argv[2]
N_LIMIT = int(os.environ.get('LIMIT', 0))  # smoke: the first windows only
os.makedirs(OUT, exist_ok=True)
device = 'cuda'
NAN = float('nan')
T0 = time.time()


def say(*a):
    print(f'[{time.time() - T0:5.0f}s]', *a, flush=True)


# ---------------------------------------------------------------- model: live and averaged flow weights
cfg = OmegaConf.create(torch.load(f'{CKPT}/state.pt', map_location='cpu', weights_only=False)['config'])
model = JointModel(**model_kwargs(cfg))
model.load_state_dict(torch.load(f'{CKPT}/model_state_dict.pt', map_location='cpu', weights_only=True))
model = model.to(device).eval()
FLOW = {'live': copy.deepcopy(model.flow.state_dict()),
        'ema': torch.load(f'{CKPT}/{EMA_FILE}', map_location=device, weights_only=True)}
tok, act, flow = eval_parts(model)
lpips_fn = try_lpips(device)
assert lpips_fn is not None


def use(which):
    model.flow.load_state_dict(FLOW[which])


# ---------------------------------------------------------------- windows: uint8 [N, 4, H, W, C] + the frame one stored row before the next frame
dev = subset_windows('dev')
if N_LIMIT:
    dev = dev[:N_LIMIT]
with h5py.File(TEST_H5, 'r') as f:
    dev_u8 = load_window_batch(f['frames'], dev, 3, 4)
    dev_near = np.stack([f['frames'][s + 11] for _, s in dev])
dev_overlay = np.array(overlay_windows(TEST_H5, dev, 3, 4))
dev_judge = judge_boxes(LINK_BOXES, dev, 128)
dev_groups = group_masks(dev, 'dev')

table = np.load(cfg.train_shifts)
starts, _, limit, _ = drawable_starts(cfg, table)
starts = np.unique(starts)
starts = starts_with_past(starts, cfg.train_h5, len(table['shifts']), table['pair_gap'], cfg.start_index)
ours = starts[(table['source'][starts] == 0) & (table['pair_gap'][starts] == 4)]  # our capture, the test file's video
train_t = ours[np.linspace(0, len(ours) - 1, len(dev)).astype(int)]
with h5py.File(cfg.train_h5, 'r') as f:
    train_u8 = np.stack([f['frames'][[t - 8, t - 4, t, t + 4]] for t in train_t])
    train_near = np.stack([f['frames'][t + 3] for t in train_t])
train_table_error = table['errors'][train_t, 1]
say(f'dev {len(dev)} windows; train {len(train_t)} of {len(ours)} drawable pairs of our capture; error limit {limit:.5f}')


# ---------------------------------------------------------------- sampling and per-window metrics
@torch.no_grad()
def sample(u8, steps, seed, batch=32):
    # -> predicted next frames [N, 3, H, W] in [0, 1] on the CPU, with the weights now in model.flow
    out = []
    for i in range(0, len(u8), batch):
        x = to_model_range(u8[i:i + batch], device)
        g = torch.Generator(device).manual_seed(1000 * seed + i)
        z = flow.forward_inference(tok.encode(x)[:, :-1], 1, steps, conditioning=act.encode(x), generator=g)
        out.append(to_unit(tok.decode(z)[:, -1]).float().cpu())
    return torch.cat(out)


def region_masks(last, tgt, jbox):
    # last, tgt [B, 3, H, W] CPU, jbox [B, 2] -> {name: bool [B, H, W]}. changed = pixels that differ beyond the camera scroll, widened by 2 px
    moved, _ = moving_pixel_mask(last, tgt)
    changed = F.max_pool2d(moved[:, None].float(), 5, 1, 2)[:, 0] > 0
    link = torch.zeros_like(changed)
    for j, (r, c) in enumerate(jbox.tolist()):
        if r >= 0:
            link[j, r:r + 32, c:c + 32] = True
    return {'link': link, 'changed_out': changed & ~link, 'background': ~changed & ~link, 'changed': changed, 'unchanged': ~changed}


@torch.no_grad()
def window_metrics(pred, u8, judge, overlay, batch=32):
    out = defaultdict(list)
    for i in range(0, len(u8), batch):
        x = to_model_range(u8[i:i + batch], device)
        tgt, last, p = to_unit(x[:, -1]), to_unit(x[:, -2]), pred[i:i + batch].to(device)
        tgt_c, last_c, p_c = tgt.cpu(), last.cpu(), p.cpu()
        mbox, n_moving = motion_box(last_c, tgt_c)
        ov = torch.as_tensor(overlay[i:i + batch])
        mbox[ov] = -1
        jbox = judge[i:i + batch].clone() if judge is not None else torch.full_like(mbox, -1)
        jbox[ov] = -1
        moving, still = mbox[:, 0] >= 0, ~ov & (n_moving < MIN_MOVING_PX)
        w = motion_weights(last_c, tgt_c)
        u = lambda f: (f * 255).round().permute(0, 2, 3, 1)  # noqa: E731
        shift = eval_shift(u(last_c), u(tgt_c))
        regions = region_masks(last_c, tgt_c, jbox)
        for pre, img in (('', p), ('copy_', last)):
            ic = img.cpu()
            out[pre + 'psnr'] += psnr(img, tgt).tolist()
            sp, spx, serr = revealed_strip_scores(ic, tgt_c, shift)
            out[pre + 'strip_psnr'] += sp.tolist()
            out[pre + 'strip_err_share'] += torch.where(spx > 0, serr, NAN).tolist()
            out[pre + 'judge_lpips'] += box_lpips(lpips_fn, img, tgt, jbox).tolist()
            out[pre + 'motion_lpips'] += box_lpips(lpips_fn, img, tgt, mbox).tolist()
            out[pre + 'motion_psnr'] += torch.where(moving, motion_weighted_psnr(ic, tgt_c, w), NAN).tolist()
            out[pre + 'still_psnr'] += torch.where(still, psnr(ic, tgt_c), NAN).tolist()
            se = ((ic - tgt_c) ** 2).mean(1)  # [B, H, W]
            for name, m in regions.items():
                out[f'{pre}se_{name}'] += (se * m).flatten(1).sum(1).tolist()
        for name, m in regions.items():
            out[f'px_{name}'] += m.flatten(1).sum(1).tolist()
        out['cam_dy'] += shift[:, 0].tolist()
        out['cam_dx'] += shift[:, 1].tolist()
        out['n_moving'] += n_moving.tolist()
        out['overlay'] += ov.tolist()
        out['has_judge'] += (jbox[:, 0] >= 0).tolist()
        # the pair's error after its measured shift, as the training sampler's drop rule reads it (both pixel ranges kept)
        s = pair_shift(last, tgt)
        out['pair_error'] += known_mse(shift_frames(last, s, (0, 1)), tgt, s).tolist()
    return {k: np.array(v, dtype=np.float64) for k, v in out.items()}


def line(name, m, extra=''):
    mean = lambda k, mask=None: float(np.nanmean(m[k] if mask is None else m[k][mask])) if np.isfinite(m[k] if mask is None else m[k][mask]).any() else NAN  # noqa: E731
    n = lambda k: int(np.isfinite(m[k]).sum())  # noqa: E731
    s = (f'{name}: n {len(m["psnr"])} psnr {mean("psnr"):.2f} copy {mean("copy_psnr"):.2f} | judge_lpips {mean("judge_lpips"):.4f} (n {n("judge_lpips")}) '
         f'| motion_lpips {mean("motion_lpips"):.4f} copy {mean("copy_motion_lpips"):.4f} (n {n("motion_lpips")}) | motion_psnr {mean("motion_psnr"):.2f} '
         f'copy {mean("copy_motion_psnr"):.2f} | still_psnr {mean("still_psnr"):.2f} (n {n("still_psnr")}) | strip_psnr {mean("strip_psnr"):.2f} '
         f'(n {n("strip_psnr")}) strip_err_share {mean("strip_err_share"):.3f} {extra}')
    say(s)


results = {}
arrays = {'train_t': train_t, 'train_table_error': train_table_error, 'dev_start': np.array([s for _, s in dev]),
          **{f'group_{g}': m for g, m in dev_groups.items()}}

# ---------------------------------------------------------------- check 2: flow loss per noise level, train vs held-out, live and averaged weights
@torch.no_grad()
def flow_losses(u8, near, batch=32):
    total = {level: 0.0 for level in PROBE_LEVELS}
    for i in range(0, len(u8), batch):
        x = to_model_range(u8[i:i + batch], device)
        x_near = torch.from_numpy(near[i:i + batch]).to(device).permute(0, 3, 1, 2).float() / 127.5 - 1
        onto = shifts_onto_next(x)
        s_near = pair_shift(to_unit(x[:, -2]), to_unit(x_near))
        for level in PROBE_LEVELS:
            torch.manual_seed(0)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                total[level] += model(x, onto, x_near, s_near, noise_level=level)['flow'].item() * len(x)
    return {str(level): v / len(u8) for level, v in total.items()}


results['flow_loss'] = {}
for which in ('live', 'ema'):
    use(which)
    for name, u8, near in (('train', train_u8, train_near), ('dev', dev_u8, dev_near)):
        results['flow_loss'][f'{which}_{name}'] = flow_losses(u8, near)
        say(f'flow loss {which} {name}: ' + ' '.join(f's{k} {v:.4f}' for k, v in results['flow_loss'][f'{which}_{name}'].items()))

# ---------------------------------------------------------------- check 1: train vs held-out at 32 steps (averaged weights, as the eval)
use('ema')
train_pred = sample(train_u8, 32, 0)
m_train = window_metrics(train_pred, train_u8, None, np.zeros(len(train_u8), bool))
line('train s32', m_train)
arrays.update({f'train_{k}': v for k, v in m_train.items()})

# ---------------------------------------------------------------- check 3: sampling steps, then seeds
dev_preds = {}
for steps in (32, 8, 16, 64):
    dev_preds[steps] = sample(dev_u8, steps, 0)
    m = window_metrics(dev_preds[steps], dev_u8, dev_judge, dev_overlay)
    sw = dev_groups['still_walking'] & np.isfinite(m['judge_lpips'])
    line(f'dev s{steps}', m, f'| still-walk judge_lpips {m["judge_lpips"][sw].mean():.4f} (n {int(sw.sum())})')
    arrays.update({f'dev_s{steps}_{k}': v for k, v in m.items()})
    if steps == 32:
        m_dev = m
        clean = (m['overlay'] == 0) & (m['pair_error'] <= limit)
        say(f'pair error: train table median {np.median(train_table_error):.5f}, train recomputed median {np.median(m_train["pair_error"]):.5f} '
            f'max {m_train["pair_error"].max():.5f}; dev median {np.median(m["pair_error"]):.5f}; dev windows like training ones '
            f'(no overlay, pair error <= the training limit): {int(clean.sum())}, psnr {m["psnr"][clean].mean():.2f} copy {m["copy_psnr"][clean].mean():.2f}')
        arrays['dev_like_train'] = clean

seed_preds = [dev_preds[32]] + [sample(dev_u8, 32, seed) for seed in (1, 2, 3)]
S = torch.stack(seed_preds)  # [4, N, 3, H, W]
x = torch.from_numpy(dev_u8).permute(0, 1, 4, 2, 3).float() / 255
tgt, last = x[:, -1], x[:, -2]
jb = dev_judge.clone()
jb[torch.as_tensor(dev_overlay)] = -1
regions = {}
for i in range(0, len(dev_u8), 64):
    for name, mask in region_masks(last[i:i + 64], tgt[i:i + 64], jb[i:i + 64]).items():
        regions.setdefault(name, []).append(mask)
regions = {k: torch.cat(v) for k, v in regions.items()}
regions['whole'] = torch.ones_like(regions['link'])


def edges(img):
    # [..., 3, H, W] -> [..., H, W] mean |difference to the right and lower neighbour| (0 on the last row and column)
    out = torch.zeros(*img.shape[:-3], *img.shape[-2:])
    out[..., :-1, :-1] = ((img[..., 1:, :-1] - img[..., :-1, :-1]).abs() + (img[..., :-1, 1:] - img[..., :-1, :-1]).abs()).mean(-3)
    return out


mean_img = S.mean(0)
spread = S.var(0, unbiased=True).mean(1)  # [N, H, W] across-seed variance
se_single = ((S - tgt[None]) ** 2).mean(2).mean(0)  # [N, H, W] mean over seeds of each sample's squared error
se_mean = ((mean_img - tgt) ** 2).mean(1)
edge_single, edge_mean, edge_tgt = edges(S).mean(0), edges(mean_img), edges(tgt)
seed_psnr = [float(psnr(S[k], tgt).mean()) for k in range(4)]
say(f'seeds: psnr per seed {seed_psnr}; psnr of the 4-sample mean {float(psnr(mean_img, tgt).mean()):.2f}')
for name, mask in regions.items():
    f = mask.float()
    for key, val in (('seed_se_single', se_single), ('seed_se_mean', se_mean), ('seed_spread', spread), ('seed_edge_single', edge_single),
                     ('seed_edge_mean', edge_mean), ('seed_edge_target', edge_tgt)):
        arrays[f'{key}_{name}'] = (val * f).flatten(1).sum(1).numpy()
    arrays[f'seed_px_{name}'] = f.flatten(1).sum(1).numpy()

still_cam = (m_dev['cam_dy'] == 0) & (m_dev['cam_dx'] == 0) & (m_dev['overlay'] == 0)
for label, keep in (('all dev', np.ones(len(dev), bool)), ('still camera', still_cam)):
    for name in regions:
        px = arrays[f'seed_px_{name}'][keep].sum()
        if px == 0:
            continue
        g = lambda key: arrays[f'{key}_{name}'][keep].sum() / px  # noqa: E731
        say(f'seeds [{label}] {name}: px share {px / (keep.sum() * 128 * 128):.4f} single-sample mse {g("seed_se_single"):.6f} mse of 4-sample mean '
            f'{g("seed_se_mean"):.6f} across-seed variance {g("seed_spread"):.6f} (= {g("seed_spread") / max(g("seed_se_single"), 1e-12):.2f} of the error) '
            f'| edges: sample {g("seed_edge_single"):.4f} mean-of-4 {g("seed_edge_mean"):.4f} target {g("seed_edge_target"):.4f}')

# ---------------------------------------------------------------- check 4: where the error sits, still-camera windows; train too
for label, m, keep in (('dev still camera', m_dev, still_cam),
                       ('dev still camera with a Link box', m_dev, still_cam & (m_dev['has_judge'] == 1)),
                       ('train still camera', m_train, (m_train['cam_dy'] == 0) & (m_train['cam_dx'] == 0)),
                       ('dev all', m_dev, np.ones(len(dev), bool)), ('train all', m_train, np.ones(len(train_u8), bool))):
    total = sum(m[f'se_{r}'][keep].sum() for r in ('link', 'changed_out', 'background'))
    parts = []
    for r in ('link', 'changed_out', 'background', 'changed', 'unchanged'):
        se, px, cse = m[f'se_{r}'][keep].sum(), m[f'px_{r}'][keep].sum(), m[f'copy_se_{r}'][keep].sum()
        if px > 0:
            parts.append(f'{r}: err share {se / total:.3f} px share {px / (keep.sum() * 16384):.4f} psnr {-10 * np.log10(max(se / px, 1e-12)):.2f} copy {-10 * np.log10(max(cse / px, 1e-12)):.2f}')
    say(f'where [{label}] n {int(keep.sum())} | ' + ' | '.join(parts))


def sheet(path, rows):
    # rows: lists of [3, H, W] images in [0, 1] -> one PNG, 3x upscaled
    grid = torch.cat([torch.cat(r, 2) for r in rows], 1)
    img = (grid.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).numpy()
    Image.fromarray(img).resize((img.shape[1] * 3, img.shape[0] * 3), Image.NEAREST).save(path)


rank = np.where(still_cam, m_dev['se_changed_out'], -1)
worst = np.argsort(-rank)[:12]
err = lambda p, t: ((p - t).abs() * 3).clamp(0, 1)  # noqa: E731
sheet(f'{OUT}/worst_outside_link.png', [[last[i], tgt[i], dev_preds[32][i], err(dev_preds[32][i], tgt[i])] for i in worst])
sheet(f'{OUT}/worst_outside_link_seeds.png', [[last[i], tgt[i], *[S[k, i] for k in range(4)], mean_img[i]] for i in worst])
arrays['worst'] = worst
say('worst windows (dev index, start, squared error outside Link, psnr): ' + ', '.join(f'({i}, {dev[i][1]}, {m_dev["se_changed_out"][i]:.2f}, {m_dev["psnr"][i]:.1f})' for i in worst))

np.savez_compressed(f'{OUT}/arrays.npz', **arrays)
json.dump(results, open(f'{OUT}/summary.json', 'w'), indent=1)
say('DIAG DONE')
