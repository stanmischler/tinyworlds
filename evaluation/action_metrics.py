"""Scores of discrete / continuous action codes: entropy, NMI against labels, seeded k-means, held-out linear R^2,
and read-outs fit on one set of pairs and scored on another (linear_r2, mlp_r2)."""

import math

import numpy as np
import torch


def heldout_r2(feats, target):
    # feats: [N, D], target: [N, 2] -> R^2 of least squares (with bias) fit on the first half, scored on the second
    X = torch.cat([feats.double(), torch.ones(len(feats), 1, dtype=torch.double)], 1)
    y = target.double()
    h = len(X) // 2
    w = torch.linalg.lstsq(X[:h], y[:h]).solution
    resid = y[h:] - X[h:] @ w
    return float(1 - resid.pow(2).sum() / (y[h:] - y[h:].mean(0)).pow(2).sum().clamp_min(1e-8))


def r2_per_target(pred, target):
    # pred, target: [N, K] -> R^2 of each target column [K] (1 - residual sum of squares / total sum of squares)
    resid = (target - pred).pow(2).sum(0)  # [K]
    total = (target - target.mean(0)).pow(2).sum(0).clamp_min(1e-12)  # [K]
    return (1 - resid / total).numpy()


def linear_r2(x_fit, y_fit, x_test, y_test):
    # least squares with bias from x [N, D] to y [N, K], fit on one set and scored on another -> (R^2 per target [K],
    # predictions on the test set [M, K])
    def with_bias(x):
        return torch.cat([x.double(), torch.ones(len(x), 1, dtype=torch.double)], 1)  # [N, D + 1]
    w = torch.linalg.lstsq(with_bias(x_fit), y_fit.double()).solution  # [D + 1, K]
    pred = with_bias(x_test) @ w  # [M, K]
    return r2_per_target(pred, y_test.double()), pred.float()


def mlp_r2(x_fit, y_fit, x_test, y_test, hidden=64, steps=2000, lr=1e-3, seed=0):
    # the same read-out through a small MLP (2 hidden layers), inputs and targets standardised with the fit set's
    # statistics, full-batch Adam -> R^2 per target [K]. Above linear_r2: the information is there, but not linearly.
    torch.manual_seed(seed)
    mx, sx = x_fit.mean(0), x_fit.std(0).clamp_min(1e-8)
    my, sy = y_fit.mean(0), y_fit.std(0).clamp_min(1e-8)
    net = torch.nn.Sequential(torch.nn.Linear(x_fit.shape[1], hidden), torch.nn.GELU(), torch.nn.Linear(hidden, hidden),
                              torch.nn.GELU(), torch.nn.Linear(hidden, y_fit.shape[1]))
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    xn, yn = (x_fit - mx) / sx, (y_fit - my) / sy
    for _ in range(steps):
        opt.zero_grad()
        torch.nn.functional.mse_loss(net(xn), yn).backward()
        opt.step()
    with torch.no_grad():
        pred = net((x_test - mx) / sx) * sy + my  # [M, K]
    return r2_per_target(pred.double(), y_test.double())


def entropy_nats(counts):
    p = counts / counts.sum()
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def nmi(table):
    # table: [n_codes, n_classes] joint counts -> I(X;Y) / sqrt(H(X) H(Y))
    pxy = table / table.sum()
    px, py = pxy.sum(1, keepdims=True), pxy.sum(0, keepdims=True)
    nz = pxy > 0
    mi = float((pxy[nz] * np.log(pxy[nz] / (px @ py)[nz])).sum())
    hx, hy = entropy_nats(table.sum(1)), entropy_nats(table.sum(0))
    return mi / math.sqrt(hx * hy) if hx > 0 and hy > 0 else 0.0


def kmeans(z, k, iters=50, seed=0):
    # z: [N, A] -> centres [k, A] (Lloyd, k-means++ init, seeded)
    g = torch.Generator().manual_seed(seed)
    zc = z.cpu().float()
    centres = [zc[torch.randint(len(zc), (1,), generator=g)].squeeze(0)]
    for _ in range(1, k):
        d = torch.cdist(zc, torch.stack(centres)).min(1).values.pow(2)
        if d.sum() == 0:  # fewer distinct vectors than k
            break
        centres.append(zc[torch.multinomial(d / d.sum(), 1, generator=g)].squeeze(0))
    c = torch.stack(centres)
    for _ in range(iters):
        a = torch.cdist(zc, c).argmin(1)
        c = torch.stack([zc[a == j].mean(0) if (a == j).any() else c[j] for j in range(len(c))])
    return c.to(z.device)


def label_table(codes, labels, n_codes, classes):
    # codes [n] ints, labels [n] class names -> joint counts [n_codes, len(classes)]
    tab = np.zeros((n_codes, len(classes)))
    for c, l in zip(codes, labels):
        tab[c, classes.index(l)] += 1
    return tab


def label_metrics(codes, labels, n_codes, classes, extended=False):
    """Codes vs judge labels: NMI, chance NMI (mean over 200 seeded code permutations), chance-corrected NMI_adj, purity,
    majority baseline and the code x label table. extended (scripts/eval/lam_eval.py): {'n': 0} on an empty set, plus
    completeness and codes_used."""
    if extended and not len(codes):
        return {'n': 0}
    tab = label_table(codes, labels, n_codes, classes)
    rng = np.random.default_rng(0)
    perm = np.mean([nmi(label_table(rng.permutation(codes), labels, n_codes, classes)) for _ in range(200)])
    v, n = nmi(tab), tab.sum()
    out = {'n': int(len(codes)), 'nmi': round(v, 4), 'nmi_chance': round(float(perm), 4), 'nmi_adj': round((v - perm) / (1 - perm), 4),
           'purity': round(float(tab.max(1).sum() / max(n, 1)), 4)}
    if extended:
        out['completeness'] = round(float(tab.max(0).sum() / n), 4)
    out['majority_baseline'] = round(float(tab.sum(0).max() / max(n, 1)), 4)
    if extended:
        out['codes_used'] = int((tab.sum(1) > 0).sum())
    out['table'] = {f'code {k}': {cl: int(tab[k, j]) for j, cl in enumerate(classes) if tab[k, j]} for k in range(n_codes) if tab[k].sum()}
    return out
