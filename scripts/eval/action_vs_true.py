"""Learned actions against the true actions on Push-T: is the agent's move (dx, dy) in the learned action, and is there
anything else in it?

A pair is two frames 5 environment steps apart, as in training. Its true action is the sum of the 5 recorded moves
(rel_actions / 100) between them; its learned action is the action model's raw z. Every read-out is fit on training pairs
and scored on the validation episodes. The true actions are read here only, never by a trainer.

  1. linear z -> (dx, dy)        R^2 per number: is the move in the learned action?
  2. linear (dx, dy) -> z        share of z's variance the move explains: is there anything else in it?
  3. MLP z -> (dx, dy)           above check 1 = the move is there, but not linearly
  4. linear z -> agent position  should be near 0: the action should not carry where the agent is
  5. PCA of z on the validation pairs, coloured by the direction and the length of the true move

Outputs <out-dir>/<name>.json and <out-dir>/<name>.png.

    python scripts/eval/action_vs_true.py --como-ckpt results/pusht_action_model/como/checkpoints/como_step_100000
    python scripts/eval/action_vs_true.py --como-ckpt <ckpt> --fit-pairs 512 --limit 256 --mlp-steps 50 --name smoke
"""

import argparse
import json
import os

import h5py
import numpy as np
import torch

from evaluation.action_metrics import linear_r2, mlp_r2
from evaluation.nanowm import FRAME_INTERVAL, area_resize
from utils.utils import load_como_from_checkpoint

AGENT_RGB = np.array([65, 105, 225])  # the agent's disc (pymunk's RoyalBlue)
AGENT_TOLERANCE = 60  # summed |RGB difference|: 16+ pixels of the disc at 128 px, none of the block or the goal
MIN_AGENT_PIXELS = 3


def training_pairs(h5_path, n_pairs, seed):
    """n_pairs random pairs of consecutive rows inside one episode of the training .h5 (rows are FRAME_INTERVAL env steps
    apart) -> frames uint8 [N, 2, H, W, 3], true action [N, 2] (sum of the 5 moves, un-normalised)."""
    with h5py.File(h5_path, 'r') as f:
        episode = f['episode_index'][:]  # [R]
        starts = np.flatnonzero(episode[:-1] == episode[1:])  # row r and r + 1 in the same episode
        rows = np.sort(np.random.RandomState(seed).choice(starts, size=min(n_pairs, len(starts)), replace=False))
        first, second = f['frames'][rows], f['frames'][rows + 1]  # [N, H, W, 3] each
        chunk = f['actions'][rows]  # [N, 10]: the 5 z-scored moves of steps 5k .. 5k + 4
        mean, std = f.attrs['action_mean'], f.attrs['action_std']  # [2] each
    moves = chunk.reshape(len(rows), FRAME_INTERVAL, 2) * std + mean  # [N, 5, 2] rel_actions / 100
    return np.stack([first, second], 1), moves.sum(1).astype(np.float32)


def validation_pairs(h5_path, size, limit=0):
    """Every pair (t, t + FRAME_INTERVAL) inside one validation episode (native frames, one row per env step)
    -> frames uint8 [N, 2, size, size, 3] (INTER_AREA, as the training frames), true action [N, 2]."""
    with h5py.File(h5_path, 'r') as f:
        episode = f['episode_index'][:]  # [R]
        t = np.flatnonzero(episode[:-FRAME_INTERVAL] == episode[FRAME_INTERVAL:])
        t = t[:limit] if limit else t
        frames = area_resize(f['frames'][:t[-1] + FRAME_INTERVAL + 1], size)  # [R', size, size, 3]
        moves = f['rel_actions'][:t[-1] + FRAME_INTERVAL]  # [R' - 1, 2] rel_actions / 100, not normalised
    true = np.stack([moves[i:i + FRAME_INTERVAL].sum(0) for i in t]).astype(np.float32)  # [N, 2]
    return np.stack([frames[t], frames[t + FRAME_INTERVAL]], 1), true


def agent_position(frames):
    """Centre of the agent's disc in each frame, from its colour: uint8 [N, H, W, 3] -> (xy [N, 2] in pixels, found [N])."""
    mask = np.abs(frames.astype(np.int16) - AGENT_RGB).sum(-1) < AGENT_TOLERANCE  # [N, H, W]
    count = mask.sum((1, 2))  # [N]
    ys, xs = np.mgrid[0:frames.shape[1], 0:frames.shape[2]]
    xy = np.stack([(mask * xs).sum((1, 2)), (mask * ys).sum((1, 2))], 1) / np.maximum(count, 1)[:, None]
    return xy.astype(np.float32), count >= MIN_AGENT_PIXELS


@torch.no_grad()
def learned_actions(lam, pairs, device, batch=256):
    """pairs uint8 [N, 2, H, W, 3] -> raw z [N, A] of the transition first frame -> second frame."""
    z = []
    for i in range(0, len(pairs), batch):
        x = torch.from_numpy(pairs[i:i + batch]).to(device).permute(0, 1, 4, 2, 3).float() / 127.5 - 1  # [b, 2, C, H, W]
        z.append(lam.encode(x)[:, 0].float().cpu())
    return torch.cat(z)


def pca_figure(path, z_fit, z_val, true_val, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    mean, std = z_fit.mean(0), z_fit.std(0).clamp_min(1e-8)
    zn = (z_val - mean) / std  # [N, A] standardised with the training pairs' statistics
    centred = zn - zn.mean(0)
    _, s, vt = torch.linalg.svd(centred, full_matrices=False)  # principal axes = rows of vt
    proj = (centred @ vt[:2].T).numpy()  # [N, 2]
    explained = (s ** 2 / (s ** 2).sum()).numpy()  # share of the variance on each component
    angle = np.degrees(np.arctan2(true_val[:, 1], true_val[:, 0]))  # direction of the true move, degrees
    length = np.linalg.norm(true_val, axis=1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, colour, cmap, label in ((axes[0], angle, 'hsv', 'direction of the true move (degrees)'),
                                    (axes[1], length, 'viridis', 'length of the true move')):
        sc = ax.scatter(proj[:, 0], proj[:, 1], c=colour, cmap=cmap, s=6, linewidths=0)
        fig.colorbar(sc, ax=ax, label=label)
        ax.set_xlabel(f'component 1 ({100 * explained[0]:.0f}% of the variance)')
        ax.set_ylabel(f'component 2 ({100 * explained[1]:.0f}% of the variance)')
        ax.set_aspect('equal', adjustable='datalim')
    fig.suptitle(title, fontsize=10)
    plt.tight_layout()
    plt.savefig(path, dpi=140)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--como-ckpt', required=True, help='action model checkpoint (scripts/actions/train_como.py)')
    p.add_argument('--train-h5', default='data/pusht_frames.h5')
    p.add_argument('--val-h5', default='data/pusht_val_frames.h5')
    p.add_argument('--fit-pairs', type=int, default=20000, help='training pairs the read-outs are fit on')
    p.add_argument('--limit', type=int, default=0, help='first N validation pairs only (smoke)')
    p.add_argument('--mlp-steps', type=int, default=2000)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--out-dir', default='eval_results')
    p.add_argument('--name', default='pusht_action_vs_true')
    a = p.parse_args()

    lam, _ = load_como_from_checkpoint(a.como_ckpt, a.device)
    lam.eval()
    fit_frames, true_fit = training_pairs(a.train_h5, a.fit_pairs, a.seed)
    val_frames, true_val = validation_pairs(a.val_h5, fit_frames.shape[2], a.limit)
    print(f'{len(fit_frames)} training pairs, {len(val_frames)} validation pairs at {fit_frames.shape[2]} px')
    z_fit, z_val = learned_actions(lam, fit_frames, a.device), learned_actions(lam, val_frames, a.device)  # [N, A]
    true_fit, true_val = torch.from_numpy(true_fit), torch.from_numpy(true_val)  # [N, 2]

    # 1. the move from the learned action; 3. the same through an MLP
    r2_move, _ = linear_r2(z_fit, true_fit, z_val, true_val)  # [2]
    r2_move_mlp = mlp_r2(z_fit, true_fit, z_val, true_val, steps=a.mlp_steps, seed=a.seed)  # [2]
    # 2. the learned action from the move: per number, and over all numbers (each weighted by its variance)
    r2_z, z_from_move = linear_r2(true_fit, z_fit, true_val, z_val)  # [A], [N, A]
    residual = (z_val - z_from_move).pow(2).sum()
    explained_share = float(1 - residual / (z_val - z_val.mean(0)).pow(2).sum())
    # 4. the agent's position in the first frame from the learned action
    pos_fit, found_fit = agent_position(fit_frames[:, 0])
    pos_val, found_val = agent_position(val_frames[:, 0])
    r2_position, _ = linear_r2(z_fit[found_fit], torch.from_numpy(pos_fit[found_fit]),
                               z_val[found_val], torch.from_numpy(pos_val[found_val]))  # [2]

    result = {
        'como_ckpt': a.como_ckpt, 'fit_pairs': len(z_fit), 'val_pairs': len(z_val), 'action_numbers': z_fit.shape[1],
        'linear_r2_move': {'dx': float(r2_move[0]), 'dy': float(r2_move[1])},
        'mlp_r2_move': {'dx': float(r2_move_mlp[0]), 'dy': float(r2_move_mlp[1])},
        'linear_r2_learned_from_move': [float(r) for r in r2_z],
        'learned_variance_explained_by_move': explained_share,
        'linear_r2_agent_position': {'x': float(r2_position[0]), 'y': float(r2_position[1])},
        'agent_found': {'fit': int(found_fit.sum()), 'val': int(found_val.sum())},
    }
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, f'{a.name}.json'), 'w') as f:
        json.dump(result, f, indent=1)
    title = (f"learned action -> true move: R² dx {r2_move[0]:.3f}, dy {r2_move[1]:.3f}  |  "
             f"share of the learned action explained by the move: {explained_share:.3f}")
    pca_figure(os.path.join(a.out_dir, f'{a.name}.png'), z_fit, z_val, true_val.numpy(), title)
    print(json.dumps(result, indent=1))


if __name__ == '__main__':
    main()
