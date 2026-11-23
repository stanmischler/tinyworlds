"""Rollout evaluation of a flow dynamics model on the held-out Zelda capture (scripts/eval/eval_zelda_rollout.py).

A rollout starts from CONTEXT real frames, FRAME_SKIP rows apart as in training, and predicts `horizon` frames one at a
time. The predicted frame's latent becomes the last context latent (sliding window, no re-encoding); every step gets the
real action of the real frame pair it stands for. The tokenizer is temporal, so a predicted latent is decoded together
with the CONTEXT latents it was predicted from, and the last decoded frame is kept (as scripts/eval/eval_next_frame.py).

Four lines are scored on the same real frames, per rollout step:
  model           the rollout
  teacher_forced  the same model given the real context of that step (the next-frame eval's prediction at that frame)
  copy            the last real context frame of the rollout, unchanged
  reconstruction  the tokenizer's encode / decode of the real frame with its real context (the ceiling)
teacher_forced and reconstruction depend only on the real frame, so they are computed once per real frame.

Rows are rows of the test .h5. The frame at row r is predicted from the frames at rows r - 12, r - 8, r - 4.
"""

import json

import numpy as np
import torch

from evaluation.image_grid import render_grid
from evaluation.image_metrics import psnr
from evaluation.link_box import BOX, box_lpips, box_psnr, centred_box
from evaluation.windows import load_window_batch, to_model_range, to_unit

CONTEXT = 3  # real frames a prediction reads; the tokenizer and the dynamics model were trained on clips of CONTEXT + 1
FRAME_SKIP = 4  # rows between two frames (60 fps capture -> 15 fps), as in training and eval_next_frame.py
NOISE_SEED_STRIDE = 1_000_000  # more than the rows of the test file: one noise seed per (seed, row)
LINES = ('model', 'teacher_forced', 'copy', 'reconstruction')
METRICS = ('psnr', 'lpips', 'link_box_psnr', 'link_box_lpips')
SUMMARY_STEPS = (1, 2, 4, 8, 16, 32)


# ----------------------------------------------------------------------------- which frames


def target_row(start, step):
    # row of the frame predicted at rollout step `step` (1-based) of the rollout whose first context frame is `start`
    return start + FRAME_SKIP * (CONTEXT + step - 1)


def rollout_starts(ranges, labelled_rows, horizon, start_stride):
    """ranges: [[first_row, last_row], ...] of one split half; labelled_rows: rows with a judged Link centre;
    start_stride: frames between two starts -> list of (range index, start row). Every row of a rollout (CONTEXT real
    frames + horizon predicted) lies inside its range. Labels sit on every second frame: the first start of a range is
    moved by one frame when that puts the even steps on labelled frames."""
    starts = []
    for range_index, (first_row, last_row) in enumerate(ranges):
        first_start = first_row
        if target_row(first_row, 2) not in labelled_rows and target_row(first_row + FRAME_SKIP, 2) in labelled_rows:
            first_start = first_row + FRAME_SKIP
        last_start = last_row - FRAME_SKIP * (CONTEXT + horizon - 1)
        starts += [(range_index, start) for start in range(first_start, last_start + 1, start_stride * FRAME_SKIP)]
    return starts


def context_rows(target_rows):
    # target_rows [B] -> rows [B, CONTEXT] of the frames a prediction reads
    offsets = FRAME_SKIP * torch.arange(-CONTEXT, 0)  # [CONTEXT]: -12, -8, -4
    return torch.as_tensor(target_rows)[:, None] + offsets


# ----------------------------------------------------------------------------- actions and noise


def standardised_actions(action_file, action_dir, device):
    """Precomputed raw actions of the test file (row r = the frame pair (r, r + FRAME_SKIP)), standardised with the
    training mean and std kept in the action dir, as SmallActions.standardize does in training -> [N, A]."""
    raw = torch.from_numpy(np.load(action_file)).float()  # [N, A]
    state = torch.load(f'{action_dir}/state.pt', map_location='cpu', weights_only=False)
    return ((raw - state['mean'].float()) / state['std'].float()).to(device)


def frame_noise(seed, target_rows, shape, device):
    # starting noise [B, *shape] of the sampler, one draw per (seed, target row): the rollout and the teacher-forced
    # prediction of a frame start from the same noise, on any device and in any batch
    draws = [torch.randn(shape, generator=torch.Generator().manual_seed(seed * NOISE_SEED_STRIDE + int(row)))
             for row in target_rows]
    return torch.stack(draws).to(device)


# ----------------------------------------------------------------------------- predicting and decoding


def sample_frame(dyn, context_latents, actions, target_rows, euler_steps, seed):
    """context_latents: [B, CONTEXT, P, L] latents standing for the frames at context_rows(target_rows); actions: [N, A]
    standardised, by row -> the sampled latent of the frames at target_rows [B, 1, P, L]. The model gets the CONTEXT real
    actions of the pairs (r - 12, r - 8), (r - 8, r - 4), (r - 4, r); it shifts them by one frame itself, so that the last
    one drives the new frame (FlowDynamicsModel._frame_actions)."""
    conditioning = actions[context_rows(target_rows)]  # [B, CONTEXT, A]
    noise = frame_noise(seed, target_rows, context_latents.shape[2:], context_latents.device)  # [B, P, L]
    new = dyn.sample_next(context_latents, conditioning, euler_steps, noise=noise)  # [B, P, L]
    return new[:, None].to(context_latents.dtype)


def decode_last(tok, latents):
    # latents [B, CONTEXT + 1, P, L] of one tokenizer clip -> its last frame [B, C, H, W] in [0, 1], on the CPU
    return to_unit(tok.decode(latents)[:, -1]).float().cpu()


def encode_windows(tok, frames_dset, target_rows, device):
    # -> latents [B, CONTEXT + 1, P, L] of the real windows ending at target_rows, each encoded as one clip
    windows = [(None, row - CONTEXT * FRAME_SKIP) for row in target_rows]
    return tok.encode(to_model_range(load_window_batch(frames_dset, windows, CONTEXT, FRAME_SKIP), device))


@torch.no_grad()
def reference_frames(tok, dyn, frames_dset, actions, target_rows, euler_steps, seed, batch_size, device):
    """For each real frame of target_rows, from its real context: the tokenizer reconstruction and the teacher-forced
    prediction -> {'reconstruction', 'teacher_forced'}, each [M, C, H, W] in [0, 1] on the CPU."""
    frames = {'reconstruction': [], 'teacher_forced': []}
    for i in range(0, len(target_rows), batch_size):
        rows = target_rows[i:i + batch_size]
        latents = encode_windows(tok, frames_dset, rows, device)  # [B, CONTEXT + 1, P, L]
        context = latents[:, :CONTEXT]
        predicted = sample_frame(dyn, context, actions, rows, euler_steps, seed)  # [B, 1, P, L]
        frames['reconstruction'].append(decode_last(tok, latents))
        frames['teacher_forced'].append(decode_last(tok, torch.cat([context, predicted], dim=1)))
        print(f'  real frames {min(i + batch_size, len(target_rows))}/{len(target_rows)}', flush=True)
    return {line: torch.cat(batches) for line, batches in frames.items()}


@torch.no_grad()
def rollout_frames(tok, dyn, frames_dset, actions, start_rows, horizon, euler_steps, seed, batch_size, device):
    """-> the predicted frames of every rollout [N, horizon, C, H, W] in [0, 1] on the CPU."""
    rollouts = []
    for i in range(0, len(start_rows), batch_size):
        starts = start_rows[i:i + batch_size]
        # the real context, encoded as in the next-frame eval: in one clip with the first target (the encoder is causal,
        # so the context latents do not see it)
        context = encode_windows(tok, frames_dset, [target_row(s, 1) for s in starts], device)[:, :CONTEXT]
        steps = []
        for step in range(1, horizon + 1):
            rows = [target_row(s, step) for s in starts]
            predicted = sample_frame(dyn, context, actions, rows, euler_steps, seed)  # [B, 1, P, L]
            steps.append(decode_last(tok, torch.cat([context, predicted], dim=1)))
            context = torch.cat([context[:, 1:], predicted], dim=1)  # slide: the prediction is the last context latent
        rollouts.append(torch.stack(steps, dim=1))  # [B, horizon, C, H, W]
        print(f'  rollouts {min(i + batch_size, len(start_rows))}/{len(start_rows)}', flush=True)
    return torch.cat(rollouts)


def real_rollout_frames(frames_dset, start, horizon):
    # -> the real frames of one rollout [CONTEXT + horizon, C, H, W] in [0, 1]: its context, then its targets
    rows = [start + FRAME_SKIP * k for k in range(CONTEXT + horizon)]
    return to_unit(to_model_range(frames_dset[rows][None], 'cpu'))[0]


# ----------------------------------------------------------------------------- Link boxes


def labelled_link_centres(link_boxes_path):
    """Judge file (evaluation/zelda_link_boxes.json) -> {row of a judged frame: Link's centre (x, y), or None when Link is
    not visible}. A judged frame is the target of a next-frame window: CONTEXT frames after the window's start."""
    with open(link_boxes_path) as f:
        windows = json.load(f)['windows']
    return {w['start'] + CONTEXT * FRAME_SKIP: None if w['x'] is None else (w['x'], w['y']) for w in windows}


def link_boxes(target_rows, centres, overlay, frame_size):
    """Top-left of Link's box on each real frame of target_rows -> [M, 2], (-1, -1) without a box.
    centres: labelled_link_centres; overlay: rows showing a dialog overlay (evaluation.link_box.overlay_rows).
    A judged frame has the box eval_next_frame.py gives it: none when Link is not visible, or when the frame or the frame
    before it shows an overlay (paused game). A frame between two judged frames gets the midpoint of their centres when
    both have a box at most half a box apart and it is not paused itself. (Judged frames start 12 rows into a test block, so the two neighbours
    of a frame are always in its block.)"""
    def paused(row):
        return row in overlay or row - FRAME_SKIP in overlay

    def judged_centre(row):
        return None if paused(row) else centres.get(row)

    def close(a, b):  # farther apart than half a box (a screen change): the midpoint would miss Link
        return max(abs(a[0] - b[0]), abs(a[1] - b[1])) <= BOX // 2

    boxes = []
    for row in target_rows:
        centre = judged_centre(row)
        if row not in centres and not paused(row):
            before, after = judged_centre(row - FRAME_SKIP), judged_centre(row + FRAME_SKIP)
            if before is not None and after is not None and close(before, after):
                centre = ((before[0] + after[0]) / 2, (before[1] + after[1]) / 2)
        boxes.append((-1, -1) if centre is None else centred_box(*centre, frame_size))
    return torch.tensor(boxes)


# ----------------------------------------------------------------------------- scores


def frame_scores(lpips_fn, frames, real, boxes, device):
    # frames, real: [B, C, H, W] in [0, 1]; boxes: [B, 2] -> {metric: [B]}, NaN in the box metrics without a box
    frames, real = frames.to(device), real.to(device)
    return {'psnr': psnr(frames, real).cpu(),
            'lpips': lpips_fn(frames * 2 - 1, real * 2 - 1).flatten().float().cpu(),
            'link_box_psnr': box_psnr(frames, real, boxes),
            'link_box_lpips': box_lpips(lpips_fn, frames, real, boxes)}


@torch.no_grad()
def score_rollouts(lpips_fn, frames_dset, start_rows, rollouts, references, reference_index, boxes, device):
    """rollouts: [N, K, C, H, W]; references: reference_frames() of the M real frames; reference_index: {row: index in
    0..M-1}; boxes: [M, 2] -> {line: {metric: [N, K]}}, every line scored against the same real frames and boxes."""
    n_rollouts, horizon = rollouts.shape[:2]
    scores = {line: {metric: torch.zeros(n_rollouts, horizon) for metric in METRICS} for line in LINES}
    for n, start in enumerate(start_rows):
        real = real_rollout_frames(frames_dset, start, horizon)  # [CONTEXT + K, C, H, W]
        targets = real[CONTEXT:]  # [K, C, H, W]
        index = [reference_index[target_row(start, step)] for step in range(1, horizon + 1)]
        frames = {'model': rollouts[n],
                  'teacher_forced': references['teacher_forced'][index],
                  'copy': real[CONTEXT - 1].expand_as(targets),
                  'reconstruction': references['reconstruction'][index]}
        for line in LINES:
            for metric, values in frame_scores(lpips_fn, frames[line], targets, boxes[index], device).items():
                scores[line][metric][n] = values
    return scores


def step_means(scores, rollout_mask):
    """scores: {line: {metric: [N, K]}}; rollout_mask: [N] bool -> {line: {metric: [K] list}}, the mean over the masked
    rollouts that have a value at that step (None when none has: a box metric on frames without a box)."""
    means = {}
    for line, by_metric in scores.items():
        means[line] = {}
        for metric, values in by_metric.items():
            kept = values[rollout_mask]  # [n, K]
            has_value = ~kept.isnan()
            total = torch.where(has_value, kept, 0.0).sum(0)  # [K]
            count = has_value.sum(0)  # [K]
            means[line][metric] = [float(t) / int(c) if c else None for t, c in zip(total, count)]
    return means


def box_counts(scores, rollout_mask):
    # -> [K] list: how many of the masked rollouts have a Link box at each step (the same for every line)
    return (~scores['model']['link_box_psnr'][rollout_mask].isnan()).sum(0).tolist()


def summary_at_steps(means, horizon):
    # -> {line: {metric: {step: mean}}} at the SUMMARY_STEPS inside the horizon
    steps = [s for s in SUMMARY_STEPS if s <= horizon]
    return {line: {metric: {s: values[s - 1] for s in steps} for metric, values in by_metric.items()}
            for line, by_metric in means.items()}


# ----------------------------------------------------------------------------- figures

LINE_STYLES = {  # label, colour, line style, marker: each line differs by more than its colour
    'model': ('rollout', '#2a78d6', '-', 'o'),
    'teacher_forced': ('real context at every step', '#eb6834', '--', 's'),
    'copy': ('copy of last real context frame', '#1baf7a', ':', '^'),
    'reconstruction': ('tokenizer reconstruction', '#eda100', '-.', 'D'),
}
METRIC_TITLES = {'psnr': 'PSNR, whole frame (dB)', 'lpips': 'LPIPS, whole frame',
                 'link_box_psnr': 'PSNR, Link box (dB)', 'link_box_lpips': 'LPIPS, Link box'}


def plot_curves(means, title, path):
    """means: step_means() over all rollouts -> PNG with one panel per metric, the four lines against the rollout step."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    horizon = len(means['model']['psnr'])
    steps = np.arange(1, horizon + 1)
    ticks = [s for s in SUMMARY_STEPS if s <= horizon]
    fig, axes = plt.subplots(1, len(METRICS), figsize=(15, 3.8))
    for ax, metric in zip(axes, METRICS):
        for line in LINES:
            label, colour, style, marker = LINE_STYLES[line]
            values = np.array([np.nan if v is None else v for v in means[line][metric]])
            ax.plot(steps, values, color=colour, linestyle=style, marker=marker, markersize=3.5, linewidth=1.6, label=label)
        ax.set_title(METRIC_TITLES[metric], fontsize=10)
        ax.set_xlabel('rollout step (frames after the real context)', fontsize=8)
        ax.set_xticks(ticks)
        ax.set_xlim(0.5, horizon + 0.5)
        ax.tick_params(labelsize=8)
        ax.grid(color='#e6e6e6', linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.95), ncol=len(LINES), fontsize=9, frameon=False)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def contact_sheet(frames_dset, start_rows, rollouts, model_psnr, shown, path):
    """Real row above predicted row for the rollouts `shown` (indices), at the SUMMARY_STEPS inside the horizon; the
    whole-frame PSNR of each predicted frame (model_psnr [N, K]) is under it."""
    horizon = rollouts.shape[1]
    steps = [s for s in SUMMARY_STEPS if s <= horizon]
    rows, labels, captions = [], [], []
    for n in shown:
        real = real_rollout_frames(frames_dset, start_rows[n], horizon)[CONTEXT:]  # [K, C, H, W]
        rows += [[real[s - 1] for s in steps], [rollouts[n, s - 1] for s in steps]]
        labels += [f'real, from\nrow {start_rows[n]} ', 'rollout']
        captions += [[''] * len(steps), [f'{model_psnr[n, s - 1]:.1f} dB' for s in steps]]
    render_grid(rows, [f'step {s}' for s in steps], labels, captions).save(path)
