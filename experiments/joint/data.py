"""Training windows of the joint model: 3 past frames + the next frame, with the measured shift of each past frame onto the next.

The last pair (frame t, next frame) is drawn exactly as the action model draws its pairs (experiments/small_action/train.py: the
focus pool, the idle share, no text box, not among the worst 5% by error after the shift). The two frames before t are the same
number of stored rows apart as the pair (4 on our capture, 2 on the YouTube files).

The shift tables hold the shift between two frames one step apart, so the shift of an older frame onto the next frame is the sum of
the one-step shifts along the way (a direct search would leave its +-24 px range after three steps of scroll).
"""

import numpy as np
import torch

from datasets.split import segments
from experiments.small_action.eval import GAP_ROW
from experiments.small_action.train import GAP, pick_starts

N_PAST = 3  # past frames in a window


def starts_with_past(starts, train_h5, n_frames, pair_gap, start_index):
    # starts: rows t a pair can start at -> those whose two earlier frames (t - gap, t - 2 gap) lie in the same stretch of the file,
    # past start_index. pair_gap: stored rows between two frames, per row [N], or None = 4 everywhere
    bounds = np.array(segments(train_h5, n_frames))  # [S, 2] start, end of each stretch
    stretch_start = bounds[np.searchsorted(bounds[:, 0], starts, side='right') - 1, 0]
    gap = GAP if pair_gap is None else pair_gap[starts].astype(np.int64)
    return starts[starts - (N_PAST - 1) * gap >= np.maximum(stretch_start, start_index)]


def sample_windows(frames, shifts, starts, pools, cfg, gen, device, size, pair_gaps=None):
    # frames: uint8 [N, H, W, C] and shifts: [N, 3, 2] on the device; starts, pools: the rows t to draw from ->
    #   window  [size, 4, 3, H, W] in [-1, 1]: frames t - 2g, t - g, t, t + g
    #   onto    [size, 3, 2]: the shift of each of the 3 past frames onto frame t + g
    #   x_near  [size, 3, H, W]: frame t + g - 1 or t + g + 1 (the contrastive positive), s_near [size, 2] its shift from frame t
    t = torch.as_tensor(pick_starts(starts, pools, cfg, gen, size), device=device)
    g = torch.full_like(t, GAP) if pair_gaps is None else pair_gaps[t]
    rows = torch.stack([t - 2 * g, t - g, t, t + g], 1)  # [size, 4]
    window = frames[rows].permute(0, 1, 4, 2, 3).float() / 127.5 - 1  # [size, 4, 3, H, W]
    step = shifts[rows[:, :N_PAST], GAP_ROW]  # [size, 3, 2] one-step shifts: (t-2g -> t-g), (t-g -> t), (t -> t+g)
    onto = step.flip(1).cumsum(1).flip(1)  # [size, 3, 2] each past frame's steps summed up to frame t + g
    delta = torch.randint(0, 2, (size,), generator=gen).to(device) * 2 - 1  # -1 or +1
    x_near = frames[t + g + delta].permute(0, 3, 1, 2).float() / 127.5 - 1
    s_near = shifts[t, delta + 1]  # row 0: one stored frame less than the pair, row 2: one more
    return window, onto, x_near, s_near
