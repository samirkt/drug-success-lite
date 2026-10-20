"""Drug-only / disease-only / additive / bilinear networks for approval prediction.

Each used block (drug, disease) goes through a small tower to an embedding z.
Logits per kind (b is one shared scalar bias):

  drug_only     head_d(z_d) + b
  disease_only  head_s(z_s) + b
  additive      head_d(z_d) + head_s(z_s) + b
  bilinear      additive + (z_d @ W * z_s).sum(-1),   W (emb x emb) zero-init

Init-equivalence guarantee: `build_model` seeds torch and creates parameters in
a fixed order (tower_d, head_d, tower_s, head_s, bias, W). W is zeros and draws
no RNG, so for the same seed `bilinear` has exactly the same tower/head weights
as `additive` and the same output at init; the interaction term is the only
difference. Training uses identical batch orders for the same seed.
"""

from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn

torch.use_deterministic_algorithms(True)

KINDS = ("drug_only", "disease_only", "additive", "bilinear")


class Tower(nn.Module):
    def __init__(self, in_dim: int, hidden: int, emb: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, emb), nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class Net(nn.Module):
    def __init__(self, use_d, use_s, use_w, in_d, in_s, hidden, emb, dropout):
        super().__init__()
        self.use_d, self.use_s, self.use_w = use_d, use_s, use_w
        # Fixed construction order (see module docstring).
        if use_d:
            self.tower_d = Tower(in_d, hidden, emb, dropout)
            self.head_d = nn.Linear(emb, 1, bias=False)
        if use_s:
            self.tower_s = Tower(in_s, hidden, emb, dropout)
            self.head_s = nn.Linear(emb, 1, bias=False)
        self.bias = nn.Parameter(torch.zeros(()))
        if use_w:
            self.W = nn.Parameter(torch.zeros(emb, emb))

    def forward(self, x_d, x_s):
        logit, z_d, z_s = self.bias, None, None
        if self.use_d:
            z_d = self.tower_d(x_d)
            logit = logit + self.head_d(z_d).squeeze(-1)
        if self.use_s:
            z_s = self.tower_s(x_s)
            logit = logit + self.head_s(z_s).squeeze(-1)
        if self.use_w:
            logit = logit + (z_d @ self.W * z_s).sum(-1)
        return logit


def build_model(kind: str, *, in_d: int = 50, in_s: int = 50, hidden: int = 32,
                emb: int = 32, dropout: float = 0.1, seed: int = 0) -> nn.Module:
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}; expected one of {KINDS}")
    torch.manual_seed(seed)
    flags = dict(
        drug_only=(True, False, False), disease_only=(False, True, False),
        additive=(True, True, False), bilinear=(True, True, True),
    )[kind]
    return Net(*flags, in_d, in_s, hidden, emb, dropout)


def _wbce(logits, y, pos_weight):
    return nn.functional.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight)


def train_model(model, Xd_tr, Xs_tr, y_tr, Xd_val, Xs_val, y_val, *, lr=1e-3,
                weight_decay=1e-4, batch_size=256, max_epochs=300, patience=20,
                w_l2=0.0, seed=0, device="cpu"):
    torch.manual_seed(seed)
    model = model.to(device)
    t = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt, device=device)
    Xd_tr, Xs_tr, y_tr = t(Xd_tr), t(Xs_tr), t(y_tr)
    Xd_val, Xs_val, y_val = t(Xd_val), t(Xs_val), t(y_val)

    n_pos = float(y_tr.sum())
    pos_weight = torch.tensor((len(y_tr) - n_pos) / max(n_pos, 1.0), device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    gen = torch.Generator().manual_seed(seed)

    best_loss, best_epoch, best_state, bad = float("inf"), -1, None, 0
    epochs_run = 0
    for epoch in range(max_epochs):
        epochs_run = epoch + 1
        model.train()
        perm = torch.randperm(len(y_tr), generator=gen).to(device)
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            loss = _wbce(model(Xd_tr[idx], Xs_tr[idx]), y_tr[idx], pos_weight)
            if w_l2 > 0 and model.use_w:
                loss = loss + w_l2 * (model.W ** 2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            val_loss = _wbce(model(Xd_val, Xs_val), y_val, pos_weight).item()
        if val_loss < best_loss - 1e-6:
            best_loss, best_epoch, bad = val_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(best_state)
    info = {"best_epoch": best_epoch, "best_val_loss": best_loss, "epochs_run": epochs_run}
    return model, info


def predict_proba(model, Xd, Xs, device="cpu") -> np.ndarray:
    model.eval()
    with torch.no_grad():
        xd = torch.as_tensor(np.asarray(Xd), dtype=torch.float32, device=device)
        xs = torch.as_tensor(np.asarray(Xs), dtype=torch.float32, device=device)
        return torch.sigmoid(model(xd, xs)).cpu().numpy()
