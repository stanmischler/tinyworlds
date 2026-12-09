"""Sampling speed of a dynamics model: frames per second when it draws one next frame at a time.

Timed per frame, on real test windows: the flow sample of the next frame from the context latents (num_steps Euler steps)
and its decoding to pixels (the tokenizer decoder; for a pixel-space model, joining the patches). Not timed, because at
play time they are not redone per frame: encoding the context frames and reading the actions.

    python scripts/eval/sampling_speed.py --device cuda --test-h5 data/zelda_test_frames.h5 \
        --video-tokenizer-path <tokenizer ckpt> --latent-actions-path <action dir> --dynamics-path <dynamics ckpt> \
        --out eval_results/sampling_speed/<name>.json
"""
import argparse
import json
import os
import time

import h5py
import numpy as np
import torch

from evaluation.windows import test_windows, load_window_batch, to_model_range
from utils.inference_utils import load_models, default_num_steps
from utils.utils import dynamics_config


def wait_for_gpu(device):
    # CUDA calls return before the work is done: wait, so the clock reads the real time
    if device.type == 'cuda':
        torch.cuda.synchronize()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--test-h5', required=True)
    p.add_argument('--video-tokenizer-path'); p.add_argument('--latent-actions-path', required=True)
    p.add_argument('--dynamics-path', required=True)
    p.add_argument('--context', type=int, default=3); p.add_argument('--frame-skip', type=int, default=4)
    p.add_argument('--sample-stride', type=int, default=8)
    p.add_argument('--num-steps', type=int, help='Euler steps (default: 32 for a flow model)')
    p.add_argument('--frames', type=int, default=100, help='timed frames')
    p.add_argument('--warmup', type=int, default=10, help='frames drawn first and not timed')
    p.add_argument('--amp', action='store_true', help='sample under bf16 autocast (CUDA)')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--out', required=True)
    args = p.parse_args()

    device = torch.device(args.device)
    pixel_space = dynamics_config(args.dynamics_path).get('pixel_space', False)
    assert pixel_space or args.video_tokenizer_path, 'a latent dynamics checkpoint needs --video-tokenizer-path'
    tok, actions, dyn = load_models(args.video_tokenizer_path, args.latent_actions_path, args.dynamics_path, device)
    num_steps = default_num_steps(dyn) if args.num_steps is None else args.num_steps
    windows = test_windows(args.test_h5, args.context, args.frame_skip, args.sample_stride)[:args.warmup + args.frames]
    assert len(windows) == args.warmup + args.frames, f'only {len(windows)} test windows'

    seconds = []  # per timed frame
    with h5py.File(args.test_h5, 'r') as h5, torch.no_grad(), \
            torch.autocast('cuda', dtype=torch.bfloat16, enabled=args.amp and device.type == 'cuda'):
        for i, window in enumerate(windows):  # one frame at a time (batch of 1)
            x = to_model_range(load_window_batch(h5['frames'], [window], args.context, args.frame_skip), device)  # [1, T, C, H, W]
            ctx_lat = tok.encode(x)[:, :args.context]  # [1, Tc, P, L]
            cond = actions.encode(x)  # [1, T-1, A]
            wait_for_gpu(device)
            t0 = time.perf_counter()
            lat = dyn.forward_inference(ctx_lat, prediction_horizon=1, num_steps=num_steps, conditioning=cond)  # [1, T, P, L]
            frame = tok.decode(lat)[:, -1]  # [1, C, H, W]
            wait_for_gpu(device)
            if i >= args.warmup:
                seconds.append(time.perf_counter() - t0)

    seconds = np.array(seconds)
    out = {'dynamics_path': args.dynamics_path, 'space': 'pixel' if pixel_space else 'latent', 'num_steps': num_steps, 'frames': len(seconds), 'amp': args.amp,
           'device': torch.cuda.get_device_name(0) if device.type == 'cuda' else str(device),
           'frames_per_second': float(1 / seconds.mean()), 'ms_per_frame_mean': float(1e3 * seconds.mean()),
           'ms_per_frame_median': float(1e3 * np.median(seconds))}
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    json.dump(out, open(args.out, 'w'), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
