"""Rollout evaluation of a Zelda flow dynamics model on one half of the held-out capture (evaluation/zelda_rollout.py).

From 3 real frames the model predicts --horizon frames, one at a time, each prediction fed back as a latent, with the real
action at every step. Rollouts start every --start-stride frames inside each range of the split half and never leave
their range. Per rollout step: whole-frame PSNR and LPIPS, and both on Link's 32 px box, for the rollout and for three
references on the same frames (the model with real context at every step, a copy of the last real context frame, the
tokenizer reconstruction).

    python scripts/eval/eval_zelda_rollout.py --dynamics results/<run>/dynamics/checkpoints/dynamics_step_199999 \
        --tokenizer results/zelda_more_data_tokenizer/video_tokenizer/checkpoints/video_tokenizer_step_59000 \
        --action-file data/zelda_test_small_action_<tag>.npy --action-dir results/small_action_actions_<tag> \
        --split dev --euler-steps 32 --out eval_results/zelda_rollout/<run>_dev_s32
-> <out>.json (per-step means of the four lines, over all rollouts and per range, with the box counts),
   <out>.png (the four metrics against the step), <out>_frames.png (real against predicted frames of a few rollouts),
   and one `SCORE {json}` line with the means at steps 1, 2, 4, 8, 16, 32.
"""

import argparse
import json
import os

import h5py
import numpy as np
import torch

from evaluation.image_metrics import try_lpips
from evaluation.link_box import overlay_rows
from evaluation.zelda_rollout import (CONTEXT, FRAME_SKIP, box_counts, contact_sheet, labelled_link_centres, link_boxes,
                                      plot_curves, reference_frames, rollout_frames, rollout_starts, score_rollouts,
                                      standardised_actions, step_means, summary_at_steps, target_row)
from utils.utils import load_dynamics_from_checkpoint, load_videotokenizer_from_checkpoint

N_SHOWN = 4  # rollouts on the frames sheet, spread over the half


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dynamics', required=True, help='dynamics checkpoint dir (its EMA weights are used)')
    p.add_argument('--tokenizer', required=True, help='video tokenizer checkpoint dir')
    p.add_argument('--action-file', required=True, help='precomputed raw actions of the test file, row r = pair (r, r + 4)')
    p.add_argument('--action-dir', required=True, help='action dir whose state.pt holds the training mean and std')
    p.add_argument('--test-h5', default='data/zelda_test_frames.h5')
    p.add_argument('--split-file', default='eval_results/action_eval/zelda/set/split.json')
    p.add_argument('--split', required=True, choices=['dev', 'confirm'])
    p.add_argument('--link-boxes', default='evaluation/zelda_link_boxes.json')
    p.add_argument('--horizon', type=int, default=32, help='K, frames predicted per rollout')
    p.add_argument('--euler-steps', type=int, required=True, help='Euler steps of the sampler per frame')
    p.add_argument('--context-noise', type=float, default=0.0,
                   help='noise level put on the context latents at play and told to the model (a model trained with context_noise_max)')
    p.add_argument('--start-stride', type=int, default=8, help='frames between two rollout starts inside a range')
    p.add_argument('--limit', type=int, help='only the first N rollouts (smoke test)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--out', required=True, help='output prefix')
    args = p.parse_args()
    device = torch.device(args.device)

    tok, _ = load_videotokenizer_from_checkpoint(args.tokenizer, device)
    dyn, _ = load_dynamics_from_checkpoint(args.dynamics, device)  # EMA weights when the checkpoint has them
    tok.eval()
    dyn.eval()
    dyn.context_noise = args.context_noise  # read by sample_next: the rollout and the teacher-forced line both get it
    lpips_fn = try_lpips(device)
    assert lpips_fn is not None, 'the lpips package is needed'
    actions = standardised_actions(args.action_file, args.action_dir, device)  # [N, A]

    with open(args.split_file) as f:
        ranges = json.load(f)[args.split]
    centres = labelled_link_centres(args.link_boxes)
    starts = rollout_starts(ranges, set(centres), args.horizon, args.start_stride)[:args.limit]
    range_of_rollout = np.array([range_index for range_index, _ in starts])
    start_rows = [start for _, start in starts]
    target_rows = sorted({target_row(start, step) for start in start_rows for step in range(1, args.horizon + 1)})
    print(f'{len(start_rows)} rollouts of {CONTEXT} real + {args.horizon} predicted frames in {len(set(range_of_rollout))} '
          f'ranges of {args.split}; {len(target_rows)} distinct real frames to predict', flush=True)

    with h5py.File(args.test_h5, 'r') as h5:
        frames_dset = h5['frames']
        assert len(actions) == len(frames_dset), 'the action file must have one row per frame of the test file'
        boxes = link_boxes(target_rows, centres, overlay_rows(args.test_h5, FRAME_SKIP), frames_dset.shape[1])  # [M, 2]
        references = reference_frames(tok, dyn, frames_dset, actions, target_rows, args.euler_steps, args.seed,
                                      args.batch_size, device)
        rollouts = rollout_frames(tok, dyn, frames_dset, actions, start_rows, args.horizon, args.euler_steps, args.seed,
                                  args.batch_size, device)  # [N, K, C, H, W]
        reference_index = {row: i for i, row in enumerate(target_rows)}
        scores = score_rollouts(lpips_fn, frames_dset, start_rows, rollouts, references, reference_index, boxes, device)

        everything = np.ones(len(start_rows), dtype=bool)
        means = step_means(scores, everything)
        per_range = [{'range': ranges[r], 'start_rows': [s for i, s in starts if i == r],
                      'n_link_box_rollouts': box_counts(scores, range_of_rollout == r),
                      'mean': step_means(scores, range_of_rollout == r)} for r in sorted(set(range_of_rollout))]
        result = {'config': {**vars(args), 'context': CONTEXT, 'frame_skip': FRAME_SKIP},
                  'n_rollouts': len(start_rows), 'steps': list(range(1, args.horizon + 1)),
                  'n_link_box_rollouts': box_counts(scores, everything), 'mean': means, 'per_range': per_range}
        os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
        with open(f'{args.out}.json', 'w') as f:
            json.dump(result, f, indent=1)

        name = os.path.basename(args.out)
        plot_curves(means, f'{name}: {len(start_rows)} rollouts, {args.split} half, {args.euler_steps} Euler steps',
                    f'{args.out}.png')
        shown = np.linspace(0, len(start_rows) - 1, min(N_SHOWN, len(start_rows))).round().astype(int).tolist()
        contact_sheet(frames_dset, start_rows, rollouts, scores['model']['psnr'], shown, f'{args.out}_frames.png')

    print('SCORE ' + json.dumps({'name': name, 'split': args.split, 'euler_steps': args.euler_steps,
                                 'n_rollouts': len(start_rows), **summary_at_steps(means, args.horizon)}))
    print(f'saved {args.out}.json, {args.out}.png and {args.out}_frames.png')


if __name__ == '__main__':
    main()
