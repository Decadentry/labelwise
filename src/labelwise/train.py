"""Training and prediction for the hierarchical coders (CPU friendly)."""

from __future__ import annotations

import copy
import random
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch

from .label_embedding import train_label_embeddings
from .metrics import evaluate
from .models import MODELS, HierarchicalCoder


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass
class TrainConfig:
    model: str = "hlan"
    label_embedding_init: bool = False
    emb_dim: int = 100
    hidden: int = 64
    dropout: float = 0.3
    lr: float = 2e-3
    batch_size: int = 32
    max_epochs: int = 15
    patience: int = 3
    seed: int = 0
    threads: int = 2


def predict(model: HierarchicalCoder, x: np.ndarray, batch_size: int = 64) -> np.ndarray:
    """Sigmoid probabilities (n_docs, n_labels)."""
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            out.append(torch.sigmoid(model(torch.from_numpy(x[i : i + batch_size]))).numpy())
    return np.concatenate(out) if out else np.zeros((0, model.n_labels), dtype=np.float32)


def train_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    vocab_size: int,
    cfg: TrainConfig | None = None,
    verbose: bool = False,
) -> tuple[HierarchicalCoder, dict]:
    """Train with Adam + BCE, early stopping on validation micro-F1 (ties: micro-AUC).

    Returns the best model (by validation) and a history dict.
    """
    cfg = cfg or TrainConfig()
    if cfg.model not in MODELS:
        raise ValueError(f"unknown model {cfg.model!r}; choose from {sorted(MODELS)}")
    torch.set_num_threads(cfg.threads)
    set_seed(cfg.seed)
    n_labels = y_train.shape[1]
    model = MODELS[cfg.model](vocab_size, n_labels, emb_dim=cfg.emb_dim, hidden=cfg.hidden, dropout=cfg.dropout)
    if cfg.label_embedding_init:
        le = train_label_embeddings(y_train, dim=model.dim, seed=cfg.seed)
        model.init_label_embeddings(le)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    best, best_key, bad = None, (-1.0, -1.0), 0
    hist: dict = {"config": asdict(cfg), "epochs": []}
    rng = np.random.default_rng(cfg.seed)
    t0 = time.time()
    for ep in range(cfg.max_epochs):
        model.train()
        order = rng.permutation(len(x_train))
        tot = 0.0
        for i in range(0, len(order), cfg.batch_size):
            idx = order[i : i + cfg.batch_size]
            xb = torch.from_numpy(x_train[idx])
            yb = torch.from_numpy(y_train[idx])
            loss = loss_fn(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item() * len(idx)
        m = evaluate(y_val, predict(model, x_val))
        auc = m["micro_auc"] if np.isfinite(m["micro_auc"]) else -1.0
        key = (m["micro_f1"], auc)
        hist["epochs"].append({"epoch": ep + 1, "train_loss": tot / len(order), **{k: m[k] for k in ("micro_f1", "micro_auc")}})
        if verbose:
            print(hist["epochs"][-1], flush=True)
        if key > best_key:
            best_key, best, bad = key, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    assert best is not None
    model.load_state_dict(best)
    model.eval()
    hist["best_val_micro_f1"], hist["best_val_micro_auc"] = best_key
    hist["seconds"] = round(time.time() - t0, 1)
    return model, hist
