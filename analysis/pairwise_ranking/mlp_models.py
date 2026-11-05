"""MLP (BCE / pairwise / combo) on the standardized 100-d abl_md features.

All variants share one architecture and one drug-grouped batch sampler, so the
objective is the only difference. Outputs are logits (relative scores).
Run in its own process (see worker.py): torch and xgboost crash when loaded together.
"""

from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn

from util import val_within_auc

torch.use_deterministic_algorithms(True)


class Net(nn.Module):
    def __init__(self, in_dim=100, h1=64, h2=32, dropout=0.1):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(in_dim, h1), nn.ReLU(), nn.Dropout(dropout),
                               nn.Linear(h1, h2), nn.ReLU(), nn.Dropout(dropout),
                               nn.Linear(h2, 1))

    def forward(self, x):
        return self.f(x).squeeze(-1)


def pair_loss(s, y, g):
    """Mean softplus(-(s_pos - s_neg)) over within-group (pos, neg) pairs; 0 if none."""
    mask = (g[:, None] == g[None, :]) & (y[:, None] == 1) & (y[None, :] == 0)
    n = mask.sum()
    if n == 0:
        return s.sum() * 0.0
    diff = s[:, None] - s[None, :]
    return (nn.functional.softplus(-diff) * mask).sum() / n


def _loss(kind, lam, s, y, g, pos_weight):
    bce = nn.functional.binary_cross_entropy_with_logits(s, y, pos_weight=pos_weight)
    if kind == "bce":
        return bce
    pl = pair_loss(s, y, g)
    return pl if kind == "pair" else bce + lam * pl


def _batches(drug_ids, gen, target=256):
    """Pack whole drugs into batches of >= `target` rows (indices into the row array)."""
    groups = {}
    for i, d in enumerate(drug_ids):
        groups.setdefault(d, []).append(i)
    keys = list(groups)
    order = torch.randperm(len(keys), generator=gen).tolist()
    batch = []
    for o in order:
        batch.extend(groups[keys[o]])
        if len(batch) >= target:
            yield np.array(batch)
            batch = []
    if batch:
        yield np.array(batch)


def fit_mlp(d: dict, kind: str, seed: int, *, lam=1.0, lr=1e-3, weight_decay=1e-4,
            max_epochs=300, patience=20):
    torch.manual_seed(seed)
    net = Net(d["Xs_inner"].shape[1])
    T = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt)
    X, y = T(d["Xs_inner"]), T(d["y_inner"])
    Xv, yv = T(d["Xs_val"]), T(d["y_val"])
    _, gi = np.unique(d["drug_inner"], return_inverse=True)
    _, gv = np.unique(d["drug_val"], return_inverse=True)
    gi_t, gv_t = torch.as_tensor(gi), torch.as_tensor(gv)
    pw = torch.tensor(float((y == 0).sum() / max((y == 1).sum(), 1)))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    gen = torch.Generator().manual_seed(seed)

    best, best_ep, best_state, bad = float("inf"), -1, None, 0
    for ep in range(max_epochs):
        net.train()
        for idx in _batches(d["drug_inner"], gen):
            ix = torch.as_tensor(idx)
            loss = _loss(kind, lam, net(X[ix]), y[ix], gi_t[ix], pw)
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = _loss(kind, lam, net(Xv), yv, gv_t, pw).item()
        if vl < best - 1e-6:
            best, best_ep, bad = vl, ep, 0
            best_state = copy.deepcopy(net.state_dict())
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()

    def predict(Xs):
        with torch.no_grad():
            return net(T(Xs)).numpy()

    info = {"best_epoch": best_ep, "best_val_loss": best,
            "val_within_auc": val_within_auc(predict(d["Xs_val"]), d["y_val"], d["drug_val"])}
    return predict, info
