"""The joint pixel model on Push-T: training pairs, the held-out check, and one predicted frame.

Push-T has a fixed camera, so nothing is shifted or cut: a training window is a pair (frame t, frame t+1) of consecutive stored rows
inside one episode (rows are 5 environment steps apart, data/pusht_frames.h5), drawn uniformly. The flow transformer sees frame t
as its only context; the action is read from the pair.

    tokens  = 4x4 pixel patches of (frame t, frame t+1)
    a       = action_encoder(frame t, frame t+1)                       [B, A]
    sample  = flow.forward_inference(tokens of frame t, 1, 32 Euler steps, conditioning=[a])
    frame   = the patches put back
"""

import h5py
import numpy as np
import torch
from PIL import Image

from experiments.small_action.eval import psnr_of_mse

TRAIN_H5 = 'data/pusht_frames.h5'
TEST_H5 = 'data/pusht_test_frames.h5'  # 512 frames of the 21 validation episodes, at the training frames' resolution and interval
CHUNK = 20000  # rows copied to the device at a time (the whole file is ~23 GB as uint8, on every GPU: needs 80 GB cards)


def load_frames(path, device, limit=0):
    # -> frames uint8 [N, H, W, C] on the device, read in chunks so the host never holds the whole file twice
    with h5py.File(path, 'r') as f:
        n = min(limit or len(f['frames']), len(f['frames']))
        out = torch.empty((n, *f['frames'].shape[1:]), dtype=torch.uint8, device=device)
        for i in range(0, n, CHUNK):
            out[i:i + CHUNK] = torch.from_numpy(f['frames'][i:min(i + CHUNK, n)]).to(device)
    return out


def pair_starts(path, n_rows, ahead=1):
    # -> rows t [M] whose row t+ahead is in the same episode (the first n_rows rows only). ahead 2: the InfoNCE positive t+2 exists too
    with h5py.File(path, 'r') as f:
        episode = f['episode_index'][:n_rows]  # [N]
    return np.flatnonzero(episode[:-ahead] == episode[ahead:])


def to_pairs(frames, t):
    # frames uint8 [N, H, W, C]; t: rows [B] -> pairs [B, 2, 3, H, W] in [-1, 1]: (frame t, frame t+1)
    rows = torch.stack([t, t + 1], 1)  # [B, 2]
    return frames[rows].permute(0, 1, 4, 2, 3).float() / 127.5 - 1


def sample_pairs(frames, starts, gen, device, size):
    # a uniform draw of `size` training pairs -> (pairs [size, 2, 3, H, W], shifts [size, 1, 2] all 0: the camera never moves)
    t = torch.as_tensor(starts[torch.randint(len(starts), (size,), generator=gen).numpy()], device=device)
    return to_pairs(frames, t), torch.zeros(size, 1, 2, device=device)


def sample_pairs_near(frames, starts, gen, device, size):
    # as sample_pairs, plus the InfoNCE positive (as the three-stage action model, gap 1 jitter 1: forward only, row t-1+1 = t is
    # the source frame itself) -> (pairs, shifts, x_near [size, 3, H, W] = frame t+2, s_near [size, 2] = 0). starts: pair_starts(ahead=2)
    t = torch.as_tensor(starts[torch.randint(len(starts), (size,), generator=gen).numpy()], device=device)
    x_near = frames[t + 2].permute(0, 3, 1, 2).float() / 127.5 - 1
    return to_pairs(frames, t), torch.zeros(size, 1, 2, device=device), x_near, torch.zeros(size, 2, device=device)


@torch.no_grad()
def predict_pair(model, flow, pairs, num_steps, generator=None):
    # pairs [B, 2, 3, H, W] in [-1, 1] (frame t, the true frame t+1) -> a sample of frame t+1 [B, 3, H, W], the action read from the pair
    tokens = model.tokens(pairs)  # [B, 2, P, 48]
    a = model.window_action(pairs)  # [B, A]
    sample = flow.forward_inference(tokens[:, :1], 1, num_steps, conditioning=model.conditioning(a, 2), generator=generator)
    return model.frames_of(sample)[:, -1].clamp(-1, 1)


@torch.no_grad()
def heldout_check(model, flow_ema, device, path, n_pairs, num_steps, batch=32):
    # samples frame t+1 of evenly spaced held-out pairs with the averaged flow weights -> {heldout_psnr, heldout_copy_psnr}, and saves a
    # sheet of the first 8: frame t | sample | frame t+1 | |sample - frame t+1| x 3
    with h5py.File(TEST_H5, 'r') as f:
        test = torch.from_numpy(f['frames'][:]).to(device)  # uint8 [512, H, W, C]
    starts = pair_starts(TEST_H5, len(test))
    picks = torch.as_tensor(starts[np.linspace(0, len(starts) - 1, n_pairs).round().astype(int)], device=device)
    model.eval()
    psnr, copy_psnr, rows = [], [], []
    for i in range(0, len(picks), batch):
        pairs = to_pairs(test, picks[i:i + batch])  # [b, 2, 3, H, W]
        sample, x_t, x_next = predict_pair(model, flow_ema, pairs, num_steps), pairs[:, 0], pairs[:, 1]
        psnr.append(psnr_of_mse((sample - x_next).pow(2).mean((1, 2, 3))))
        copy_psnr.append(psnr_of_mse((x_t - x_next).pow(2).mean((1, 2, 3))))
        if i == 0:
            error = ((sample - x_next).abs() * 3 - 1).clamp(-1, 1)
            rows = [torch.cat(c, 2) for c in zip(x_t[:8], sample[:8], x_next[:8], error[:8])]  # [3, H, 4W] each
    model.train()
    Image.fromarray(((torch.cat(rows, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()).save(path)
    return {'heldout_psnr': torch.cat(psnr).mean().item(), 'heldout_copy_psnr': torch.cat(copy_psnr).mean().item()}
