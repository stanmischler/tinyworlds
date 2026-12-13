"""How much of the judged Link move does the 8-number action carry? Classifiers from the action to the label, for joint pixel checkpoints.

    PYTHONPATH="$PWD" ./.venv/bin/python experiments/joint/action_probe/probe.py <name>=<checkpoint dir> [<name>=<checkpoint dir> ...]

Pairs: every judged pair of the Zelda test video with a kept label (frame t, frame t+4). The action is the one training computes,
as in experiments/joint/play_action_map/build_map.py:
    aligned_t = frame t moved by the pair's table shift onto frame t+4
    a         = model.window_action([aligned_t, frame t+4])                    [N, 8]
Folds: 5, over the pairs' time blocks (a block = one contiguous stretch of the video; all its pairs go to the same fold), blocks
dealt to folds so each label is as even as the blocks allow. Classifiers see standardised actions (mean and spread of the fit folds).
"""
import json
import os
import sys

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from experiments.joint.predictor import load_joint
from experiments.small_action.eval import GAP_ROW, SET, TEST_H5, TEST_SHIFTS, to_pixels
from experiments.small_action.shift import shift_frames

HERE = os.path.dirname(os.path.abspath(__file__))
MOVES = ['STANDING', 'U', 'D', 'L', 'R', 'UL', 'UR', 'DL', 'DR']
OTHER = 'OTHER'  # TURN, ATTACK and INTERACT together (28 pairs)
NAMES = {'STANDING': 'standing', 'U': 'up', 'D': 'down', 'L': 'left', 'R': 'right', 'UL': 'up-left', 'UR': 'up-right',
         'DL': 'down-left', 'DR': 'down-right', OTHER: 'turn / attack / interact'}
N_FOLDS, MLP_SEEDS = 5, (0, 1, 2)


def labelled_pairs():
    rows = json.load(open(f'{SET}/pairs.json'))
    kept = json.load(open(f'{SET}/labels.json'))['kept']
    rows = [r for r in rows if str(r['id']) in kept]
    labels = np.array([kept[str(r['id'])] if kept[str(r['id'])] in MOVES else OTHER for r in rows])
    return rows, labels


def encode(checkpoint, rows):
    # the checkpoint's action for each pair -> [N, 8]
    shifts = np.load(TEST_SHIFTS)['shifts'][:, GAP_ROW].astype(np.float32)[[r['a'] for r in rows]]
    with h5py.File(TEST_H5, 'r') as f:
        frames_a = np.stack([f['frames'][r['a']] for r in rows])
        frames_b = np.stack([f['frames'][r['b']] for r in rows])
    model = load_joint(checkpoint, 'cpu')[1].model
    out = []
    with torch.no_grad():
        for i in range(0, len(rows), 64):
            x_a, x_b = to_pixels(frames_a[i:i + 64], 'cpu'), to_pixels(frames_b[i:i + 64], 'cpu')
            aligned_t = shift_frames(x_a, torch.from_numpy(shifts[i:i + 64]))
            out.append(model.window_action(torch.stack([aligned_t, x_b], 1)).numpy())
    return np.concatenate(out)


def block_folds(blocks, y, n_classes, n_folds=N_FOLDS):
    # deal whole blocks to folds, largest first, each to the fold where it evens the label counts most -> fold index per pair
    ids = np.unique(blocks)
    counts = np.stack([np.bincount(y[blocks == b], minlength=n_classes) for b in ids]).astype(float)
    target, fold_counts, fold_of = counts.sum(0) / n_folds, np.zeros((n_folds, n_classes)), {}
    for k in np.argsort(-counts.sum(1), kind='stable'):
        cost = [(np.abs(fold_counts + counts[k] * (np.arange(n_folds) == f)[:, None] - target) / (target + 1)).sum() for f in range(n_folds)]
        f = int(np.argmin(cost))
        fold_counts[f] += counts[k]
        fold_of[ids[k]] = f
    return np.array([fold_of[b] for b in blocks])


def fit_net(x, y, n_classes, hidden, seed, x_val=None, y_val=None):
    # full-batch Adam on cross-entropy; hidden = () is logistic regression. With a validation set: keep the weights of its best loss.
    torch.manual_seed(seed)
    sizes = [x.shape[1], *hidden, n_classes]
    layers = []
    for i in range(len(sizes) - 1):
        layers += [torch.nn.Linear(sizes[i], sizes[i + 1])] + ([torch.nn.ReLU()] if i < len(sizes) - 2 else [])
    net = torch.nn.Sequential(*layers)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2 if not hidden else 3e-3, weight_decay=1e-4)
    x, y = torch.from_numpy(x).float(), torch.from_numpy(y)
    best, best_state, since = np.inf, None, 0
    for _ in range(2000 if hidden else 500):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(net(x), y).backward()
        opt.step()
        if x_val is not None:
            with torch.no_grad():
                v = torch.nn.functional.cross_entropy(net(torch.from_numpy(x_val).float()), torch.from_numpy(y_val)).item()
            if v < best - 1e-4:
                best, best_state, since = v, {k: t.clone() for k, t in net.state_dict().items()}, 0
            else:
                since += 1
                if since >= 100:
                    break
    if best_state is not None:
        net.load_state_dict(best_state)
    return lambda q: net(torch.from_numpy(q).float()).argmax(1).numpy()


def scores(y, pred, n_classes):
    present = [c for c in range(n_classes) if (y == c).any()]
    f1 = []
    for c in present:
        tp, fp, fn = ((pred == c) & (y == c)).sum(), ((pred == c) & (y != c)).sum(), ((pred != c) & (y == c)).sum()
        f1.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float((pred == y).mean()), float(np.mean(f1))


def cross_validate(a, y, blocks, n_classes):
    # -> {classifier: {'acc': [per fold], 'f1': [per fold]}}, and the MLP's pooled held-out predictions (seed 0)
    folds = block_folds(blocks, y, n_classes)
    out = {k: {'acc': [], 'f1': []} for k in ('majority', 'nearest mean', 'logistic regression', 'MLP 2x64')}
    pooled = np.full(len(y), -1)
    for f in range(N_FOLDS):
        fit, test = folds != f, folds == f
        mean, spread = a[fit].mean(0), a[fit].std(0) + 1e-8
        x_fit, x_test, y_fit, y_test = (a[fit] - mean) / spread, (a[test] - mean) / spread, y[fit], y[test]
        preds = {'majority': np.full(test.sum(), np.bincount(y_fit, minlength=n_classes).argmax())}
        centres = np.stack([x_fit[y_fit == c].mean(0) if (y_fit == c).any() else np.full(a.shape[1], 1e6) for c in range(n_classes)])
        preds['nearest mean'] = ((x_test[:, None] - centres[None]) ** 2).sum(-1).argmin(1)
        preds['logistic regression'] = fit_net(x_fit, y_fit, n_classes, (), 0)(x_test)
        # the MLP's early stopping looks at one inner fold of the fit blocks, never at the test fold
        inner = block_folds(blocks[fit], y_fit, n_classes, 5) == 0
        mlp = [fit_net(x_fit[~inner], y_fit[~inner], n_classes, (64, 64), s, x_fit[inner], y_fit[inner])(x_test) for s in MLP_SEEDS]
        pooled[test] = mlp[0]
        for k, p in preds.items():
            acc, f1 = scores(y_test, p, n_classes)
            out[k]['acc'].append(acc), out[k]['f1'].append(f1)
        per_seed = [scores(y_test, p, n_classes) for p in mlp]
        out['MLP 2x64']['acc'].append(float(np.mean([s[0] for s in per_seed])))
        out['MLP 2x64']['f1'].append(float(np.mean([s[1] for s in per_seed])))
    return out, pooled, folds


def summary(cv):
    return {k: {m: [round(float(np.mean(v[m])), 4), round(float(np.std(v[m])), 4)] for m in ('acc', 'f1')} for k, v in cv.items()}


def confusion_figure(y, pred, classes, title, path):
    n = len(classes)
    m = np.zeros((n, n))
    for t, p in zip(y, pred):
        m[t, p] += 1
    share = m / m.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8.2, 7))
    ax.imshow(share, cmap='Blues', vmin=0, vmax=1)
    ticks = [f'{NAMES[c]} ({int(m[i].sum())})' for i, c in enumerate(classes)]
    ax.set_xticks(range(n), [NAMES[c] for c in classes], rotation=40, ha='right')
    ax.set_yticks(range(n), ticks)
    for i in range(n):
        for j in range(n):
            if share[i, j] >= 0.005:
                ax.text(j, i, f'{share[i, j]:.2f}', ha='center', va='center', fontsize=8, color='white' if share[i, j] > 0.5 else 'black')
    ax.set_xlabel('label predicted from the action (held-out folds)')
    ax.set_ylabel('judged Link move (number of pairs)')
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


if __name__ == '__main__':
    rows, labels = labelled_pairs()
    blocks = np.array([r['block'] for r in rows])
    still = np.array([tuple(r['shift']) == (0, 0) for r in rows])  # the judges saw no camera move
    classes = MOVES + [OTHER]
    y = np.array([classes.index(l) for l in labels])
    print(len(rows), 'pairs,', len(np.unique(blocks)), 'blocks,', int(still.sum()), 'with a still camera')
    results = {}
    for arg in sys.argv[1:]:
        name, checkpoint = arg.split('=', 1)
        slug = name.replace(' ', '_').replace('-', '_')
        a = encode(checkpoint, rows)
        np.savez(f'{HERE}/actions_{slug}.npz', actions=a, labels=labels, block=blocks, still=still, pair_id=[r['id'] for r in rows])
        cv, pooled, folds = cross_validate(a, y, blocks, len(classes))
        res = {'all pairs, 10 labels': summary(cv), 'fold sizes': np.bincount(folds).tolist(),
               'MLP recall per label': {NAMES[c]: round(float((pooled[y == i] == i).mean()), 3) for i, c in enumerate(classes)},
               'pairs per label': {NAMES[c]: int((y == i).sum()) for i, c in enumerate(classes)}}
        for tag, mask, n_cls in (('still camera', still, len(classes)), ('moving camera', ~still, len(classes)), ('9 move labels', y < len(MOVES), len(MOVES))):
            res[f'{tag} ({int(mask.sum())} pairs)'] = summary(cross_validate(a[mask], y[mask], blocks[mask], n_cls)[0])
        results[name] = res
        acc = res['all pairs, 10 labels']['MLP 2x64']['acc'][0]
        confusion_figure(y, pooled, classes, f'Joint pixel model, {name}, 200k steps: judged Link move read from the 8-number action\n'
                         f'MLP (2 x 64), 5 folds over time blocks, {len(y)} test-video pairs, accuracy {acc:.2f}', f'{HERE}/confusion_{slug}.png')
        print(name, json.dumps(res, indent=1))
    json.dump(results, open(f'{HERE}/results.json', 'w'), indent=1)
