"""Score a Push-T joint pixel checkpoint as the three-stage Push-T run was scored.

1. Next frames, NanoWM protocol (scripts/eval/eval_nanowm.py): 256 fixed clips of the 21 validation episodes, frames s + {0, 5, 10, 15}
   env steps; 1 real frame -> 3 predicted frames, each from the model's own last frame only (its one context frame; the three-stage
   model kept every earlier frame as context); the action
   of step k is read by the action encoder from the real pair (frame k, frame k+1), as the three-stage run's learned actions were;
   32 Euler steps, averaged (EMA) flow weights; PSNR / SSIM / LPIPS / FID at 128 and 256 px.
2. Actions against the true moves (scripts/eval/action_vs_true.py): linear and MLP fits of the action to the true (dx, dy), the share
   of the action the move explains, the fit to the agent's position, a PCA figure; fit on 20,000 training pairs, scored on the
   validation pairs.

Outputs <out-dir>/<name>_nanowm.{json,png} and <out-dir>/<name>_actions.{json,png}.

    python experiments/joint/eval_pusht.py --checkpoint results/joint_pixel_pusht_flow_only/joint/checkpoints/step_200000
    python experiments/joint/eval_pusht.py --checkpoint <ckpt> --limit 8 --no-fid --fit-pairs 256 --action-limit 128 --mlp-steps 20   # smoke
"""

import argparse
import json
import os

import h5py
import numpy as np
import torch

from evaluation.action_metrics import linear_r2, mlp_r2
from evaluation.nanowm import RESOLUTIONS, Metrics, ground_truth, load_clips, print_tables, reference_tables, summarise
from experiments.joint.model import JointModel
from experiments.joint.predictor import EMA_FILE, model_kwargs
from scripts.eval.action_vs_true import agent_position, pca_figure, training_pairs, validation_pairs
from scripts.eval.eval_nanowm import rescale, val_clips


def load_model(checkpoint, device):
    # results/<run>/joint/checkpoints/step_N -> the joint model, its flow transformer on the averaged (EMA) weights, frozen
    cfg = torch.load(f'{checkpoint}/state.pt', map_location='cpu', weights_only=False)['config']
    model = JointModel(**model_kwargs(cfg))
    model.load_state_dict(torch.load(f'{checkpoint}/model_state_dict.pt', map_location='cpu', weights_only=True))
    model.flow.load_state_dict(torch.load(f'{checkpoint}/{EMA_FILE}', map_location='cpu', weights_only=True))
    return model.to(device).eval().requires_grad_(False)


@torch.no_grad()
def predict_clips(model, frames, num_steps, batch):
    # frames [B, 4, 3, H, W] in [0, 1], the real clip -> predicted clip [B, 4, 3, H, W] in [0, 1] (frame 0 is the real one)
    out = []
    for i in range(0, len(frames), batch):
        x = frames[i:i + batch].to(next(model.parameters()).device) * 2 - 1  # [b, 4, 3, H, W]
        actions = [model.window_action(x[:, k:k + 2]) for k in range(x.shape[1] - 1)]  # 3 x [b, A], each from a real pair
        frame, clip = x[:, 0], [x[:, 0]]
        for a in actions:
            tokens = model.tokens(frame[:, None])  # [b, 1, P, 48]: the one context frame
            sample = model.flow.forward_inference(tokens, 1, num_steps, conditioning=a[:, None])  # [b, 2, P, 48]
            frame = model.frames_of(sample)[:, -1].clamp(-1, 1)  # [b, 3, H, W]
            clip.append(frame)
        out.append(((torch.stack(clip, 1) + 1) / 2).float().cpu())
    return torch.cat(out)


@torch.no_grad()
def actions_of(model, pairs, device, batch=256):
    # pairs uint8 [N, 2, H, W, 3] -> the action of each pair [N, A]
    out = []
    for i in range(0, len(pairs), batch):
        x = torch.from_numpy(pairs[i:i + batch]).to(device).permute(0, 1, 4, 2, 3).float() / 127.5 - 1  # [b, 2, 3, H, W]
        out.append(model.window_action(x).float().cpu())
    return torch.cat(out)


def next_frames(model, a, device):
    h5 = h5py.File(a.val_h5, 'r')
    clips, n_slices, row_offset, key, mean, std = val_clips(h5, a.num_clips, a.seed)
    clips = clips[:a.limit] if a.limit else clips
    frames, _ = load_clips(h5, row_offset, clips, mean, std, action_key=key)  # [B, 4, H, W, 3] native
    gt = ground_truth(frames)  # {128: INTER_AREA as the training frames, 256: NanoWM's stretch}, each [B, 4, 3, S, S] in [0, 1]
    metrics = Metrics(device, fid=not a.no_fid)
    tables = reference_tables(metrics, gt, not a.no_fid)
    pred = predict_clips(model, gt[128], a.num_steps, a.batch_size)  # [B, 4, 3, 128, 128]
    for res in RESOLUTIONS:
        tables[res]['model'] = summarise(metrics, rescale(pred, res)[:, 1:], gt[res][:, 1:], not a.no_fid)
    print_tables(tables)
    result = {'checkpoint': a.checkpoint, 'n_clips': len(clips), 'n_val_slices': n_slices, 'num_steps': a.num_steps,
              'tables': {str(r): t for r, t in tables.items()}}
    with open(os.path.join(a.out_dir, f'{a.name}_nanowm.json'), 'w') as f:
        json.dump(result, f, indent=1)
    sheet = torch.cat([torch.cat(list(gt[128][:8, k]), 1) for k in range(4)] + [torch.cat(list(pred[:8, k]), 1) for k in range(1, 4)], 2)
    from PIL import Image  # 8 clips as rows: real frames 0-3, then predicted frames 1-3
    Image.fromarray((sheet.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)).save(os.path.join(a.out_dir, f'{a.name}_nanowm.png'))


def actions_vs_true(model, a, device):
    fit_frames, true_fit = training_pairs(a.train_h5, a.fit_pairs, a.fit_seed)
    val_frames, true_val = validation_pairs(a.val_h5, fit_frames.shape[2], a.action_limit)
    z_fit, z_val = actions_of(model, fit_frames, device), actions_of(model, val_frames, device)  # [N, A]
    true_fit, true_val = torch.from_numpy(true_fit), torch.from_numpy(true_val)  # [N, 2]
    r2_move, _ = linear_r2(z_fit, true_fit, z_val, true_val)  # [2]
    r2_move_mlp = mlp_r2(z_fit, true_fit, z_val, true_val, steps=a.mlp_steps, seed=a.fit_seed)  # [2]
    r2_z, z_from_move = linear_r2(true_fit, z_fit, true_val, z_val)  # [A], [N, A]
    explained = float(1 - (z_val - z_from_move).pow(2).sum() / (z_val - z_val.mean(0)).pow(2).sum())
    pos_fit, found_fit = agent_position(fit_frames[:, 0])
    pos_val, found_val = agent_position(val_frames[:, 0])
    r2_position, _ = linear_r2(z_fit[found_fit], torch.from_numpy(pos_fit[found_fit]), z_val[found_val], torch.from_numpy(pos_val[found_val]))
    result = {'checkpoint': a.checkpoint, 'fit_pairs': len(z_fit), 'val_pairs': len(z_val), 'action_numbers': z_fit.shape[1],
              'linear_r2_move': {'dx': float(r2_move[0]), 'dy': float(r2_move[1])},
              'mlp_r2_move': {'dx': float(r2_move_mlp[0]), 'dy': float(r2_move_mlp[1])},
              'linear_r2_learned_from_move': [float(r) for r in r2_z], 'learned_variance_explained_by_move': explained,
              'linear_r2_agent_position': {'x': float(r2_position[0]), 'y': float(r2_position[1])},
              'agent_found': {'fit': int(found_fit.sum()), 'val': int(found_val.sum())}}
    with open(os.path.join(a.out_dir, f'{a.name}_actions.json'), 'w') as f:
        json.dump(result, f, indent=1)
    title = (f"action -> true move: linear R² dx {r2_move[0]:.3f}, dy {r2_move[1]:.3f}; MLP R² dx {r2_move_mlp[0]:.3f}, dy {r2_move_mlp[1]:.3f}"
             f"  |  share of the action explained by the move: {explained:.3f}")
    pca_figure(os.path.join(a.out_dir, f'{a.name}_actions.png'), z_fit, z_val, true_val.numpy(), title)
    print(json.dumps(result, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--train-h5', default='data/pusht_frames.h5')
    p.add_argument('--val-h5', default='data/pusht_val_frames.h5')
    p.add_argument('--num-clips', type=int, default=256)
    p.add_argument('--seed', type=int, default=42, help="NanoWM's clip seed")
    p.add_argument('--fit-seed', type=int, default=0, help='which training pairs the action fits use (0 = those of the three-stage run)')
    p.add_argument('--num-steps', type=int, default=32)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--limit', type=int, default=0, help='first N clips only (smoke)')
    p.add_argument('--no-fid', action='store_true')
    p.add_argument('--fit-pairs', type=int, default=20000)
    p.add_argument('--action-limit', type=int, default=0, help='first N validation pairs only (smoke)')
    p.add_argument('--mlp-steps', type=int, default=2000)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--out-dir', default='eval_results/joint_pusht')
    p.add_argument('--name', help='default: <run>_step_<N>')
    a = p.parse_args()
    parts = os.path.normpath(a.checkpoint).split(os.sep)
    a.name = a.name or f"{parts[-4]}_{parts[-1]}"
    os.makedirs(a.out_dir, exist_ok=True)
    device = torch.device(a.device)
    model = load_model(a.checkpoint, device)
    next_frames(model, a, device)
    actions_vs_true(model, a, device)


if __name__ == '__main__':
    main()
