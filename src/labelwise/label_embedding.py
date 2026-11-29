"""Label embeddings learned from label co-occurrence (for LE initialisation).

Following the idea in Dong et al. (2021), each training document's label set is treated as a
"sentence" of label tokens and a skip-gram model with negative sampling is trained on all
ordered pairs of co-occurring labels. The paper used gensim word2vec; this is a small, exact
PyTorch re-implementation of skip-gram with negative sampling (SGNS) over label sets.
"""

from __future__ import annotations

import numpy as np
import torch


def cooccurrence_pairs(y: np.ndarray) -> np.ndarray:
    """All ordered (centre, context) label pairs from a multi-hot matrix ``y``."""
    pairs = []
    for row in y:
        idx = np.flatnonzero(row > 0.5)
        for i in idx:
            for j in idx:
                if i != j:
                    pairs.append((i, j))
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2)


def train_label_embeddings(
    y: np.ndarray,
    dim: int,
    epochs: int = 200,
    negatives: int = 5,
    lr: float = 0.02,
    seed: int = 0,
    return_context: bool = False,
):
    """Train SGNS label embeddings of size ``dim`` from multi-hot labels ``y`` (n_docs, n_labels).

    Labels that never co-occur with another label keep their random initial vector.
    Returns the centre embedding matrix ``(n_labels, dim)`` (and the context matrix if
    ``return_context``). Co-occurring labels i, j get a high centre_i . context_j score.
    """
    g = torch.Generator().manual_seed(seed)
    n_labels = y.shape[1]
    centre = torch.nn.Embedding(n_labels, dim)
    context = torch.nn.Embedding(n_labels, dim)
    with torch.no_grad():
        centre.weight.uniform_(-0.5 / dim, 0.5 / dim, generator=g)
        context.weight.zero_()
    pairs = torch.from_numpy(cooccurrence_pairs(y))
    if len(pairs) == 0:
        c0 = centre.weight.detach().clone()
        return (c0, context.weight.detach().clone()) if return_context else c0
    freq = torch.from_numpy(y.sum(0).astype(np.float64)) ** 0.75
    noise = (freq / freq.sum()).float()
    opt = torch.optim.Adam([centre.weight, context.weight], lr=lr)
    bs = 256
    for _ in range(epochs):
        perm = torch.randperm(len(pairs), generator=g)
        for k in range(0, len(pairs), bs):
            p = pairs[perm[k : k + bs]]
            c, o = centre(p[:, 0]), context(p[:, 1])
            neg = torch.multinomial(noise, len(p) * negatives, replacement=True, generator=g).view(len(p), negatives)
            pos_loss = torch.nn.functional.logsigmoid((c * o).sum(-1))
            neg_loss = torch.nn.functional.logsigmoid(-(context(neg) * c.unsqueeze(1)).sum(-1)).sum(-1)
            loss = -(pos_loss + neg_loss).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    c, o = centre.weight.detach().clone(), context.weight.detach().clone()
    return (c, o) if return_context else c
