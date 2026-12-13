"""The key actions and the 2-D action map of one joint pixel checkpoint -> actions.json and map.json next to this file.

    PYTHONPATH="$PWD" ./.venv/bin/python experiments/joint/play_action_map/build_map.py <checkpoint dir>

On every judged held-out pair (frame t, frame t+4, a judged label such as U / L / STANDING):
    aligned_t = frame t moved by the pair's table shift onto frame t+4
    a         = model.window_action([aligned_t, frame t+4])             [N, 8], the action training computes
actions.json: key = mean of a over the pairs with that label (and over its still-camera pairs when there are >= 8)
map.json:     PCA of the labelled a (mean [8], axes [8, 8], variance share [8]) and every point (its 8 numbers, label, still camera)
"""
import json
import os
import sys

import h5py
import numpy as np
import torch

from experiments.joint.predictor import load_joint
from experiments.small_action.eval import GAP_ROW, SET, TEST_H5, TEST_SHIFTS, subset_rows, to_pixels
from experiments.small_action.shift import shift_frames

HERE = os.path.dirname(os.path.abspath(__file__))
LABELS = ['STANDING', 'U', 'D', 'L', 'R', 'UL', 'UR', 'DL', 'DR', 'ATTACK', 'TURN', 'INTERACT']

checkpoint, device = sys.argv[1], 'cpu'
rows, _ = subset_rows(None)  # dev and confirm halves together
kept = json.load(open(f'{SET}/labels.json'))['kept']
rows = [r for r in rows if kept.get(str(r['id']), '') in LABELS]
s = np.load(TEST_SHIFTS)['shifts'][:, GAP_ROW].astype(np.float32)[[r['a'] for r in rows]]  # [N, 2]
with h5py.File(TEST_H5, 'r') as f:
    frames_a = np.stack([f['frames'][r['a']] for r in rows])
    frames_b = np.stack([f['frames'][r['b']] for r in rows])
model = load_joint(checkpoint, device)[1].model
out = []
with torch.no_grad():
    for i in range(0, len(rows), 64):
        x_a, x_b = to_pixels(frames_a[i:i + 64], device), to_pixels(frames_b[i:i + 64], device)
        aligned_t = shift_frames(x_a, torch.from_numpy(s[i:i + 64]).to(device))
        out.append(model.window_action(torch.stack([aligned_t, x_b], 1)).numpy())
a = np.concatenate(out).astype(np.float64)  # [N, 8]
labels = np.array([kept[str(r['id'])] for r in rows])
still = np.array([tuple(r['shift']) == (0, 0) for r in rows])  # the judges saw no camera move

table = {}
for label in LABELS:
    m = labels == label
    if m.any():
        table[label] = {'mean': a[m].mean(0).round(5).tolist(), 'count': int(m.sum())}
        if (m & still).sum() >= 8:
            table[label]['mean_still'] = a[m & still].mean(0).round(5).tolist()
            table[label]['count_still'] = int((m & still).sum())

# nearest key mean gives back the label? each pair left out of its own mean; distances in units of each number's spread
scale = a.std(0) + 1e-8
names = [l for l in table if table[l]['count'] >= 10]
means = np.stack([a[labels == l].mean(0) for l in names])
counts = np.array([(labels == l).sum() for l in names])
hits = {l: [] for l in names}
for i in np.nonzero(np.isin(labels, names))[0]:
    k = names.index(labels[i])
    m = means.copy()
    m[k] = (means[k] * counts[k] - a[i]) / (counts[k] - 1)
    hits[labels[i]].append(names[int(np.argmin((((m - a[i]) / scale) ** 2).sum(1)))] == labels[i])
for l in names:
    table[l]['recovered'] = round(float(np.mean(hits[l])), 3)
    print(f'{l:9s} n {table[l]["count"]:4d}  still {table[l].get("count_still", 0):4d}  recovered {table[l]["recovered"]:.2f}')
print('all', round(float(np.mean(np.concatenate([hits[l] for l in names]))), 3), 'chance', round(1 / len(names), 3))
table['_range'] = {'min': a.min(0).round(4).tolist(), 'max': a.max(0).round(4).tolist()}
json.dump(table, open(f'{HERE}/actions.json', 'w'), indent=1)

# PCA of the labelled actions: a = mean + coords @ axes
mean = a.mean(0)
_, sing, axes = np.linalg.svd(a - mean, full_matrices=False)  # axes [8, 8], rows = directions
share = sing ** 2 / (sing ** 2).sum()
print('variance share', share.round(3).tolist(), ' std per number', a.std(0).round(3).tolist())
json.dump({'mean': mean.round(6).tolist(), 'axes': axes.round(6).tolist(), 'share': share.round(4).tolist(), 'scale': scale.round(6).tolist(),
           'points': [{'a': a[i].round(4).tolist(), 'label': str(labels[i]), 'still': bool(still[i])} for i in range(len(a))]},
          open(f'{HERE}/map.json', 'w'))
