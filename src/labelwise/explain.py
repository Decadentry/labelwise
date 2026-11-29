"""Label-wise token importance for hierarchical coders.

Every explainer returns an array of shape ``(S, W)`` with one score per token position of a
single document for one label (padding positions are ``-inf``). Higher = more important for
predicting that label.

Methods
-------
``attention``    word attention x sentence attention of that label (HLAN's own explanation).
``grad_input``   gradient of the label logit w.r.t. the word embedding, dot embedding.
``occlusion``    drop in label probability when the token is deleted (leave-one-out).
``random``       uniform random scores (reference).
"""

from __future__ import annotations

import numpy as np
import torch

from .models import HierarchicalCoder

METHODS = ("attention", "grad_input", "occlusion", "random")


def delete_tokens(doc: np.ndarray, remove: np.ndarray) -> np.ndarray:
    """Delete tokens where ``remove`` is True; words shift left, emptied sentences move to the end.

    ``doc`` and ``remove`` have shape (S, W). Deletion (not masking) matches the ERASER protocol.
    """
    remove = np.asarray(remove, dtype=bool)
    if remove.shape != doc.shape:
        raise ValueError("remove must have the same shape as doc")
    s, w = doc.shape
    out = np.zeros_like(doc)
    r = 0
    for i in range(s):
        kept = doc[i][(doc[i] > 0) & ~remove[i]]
        if len(kept):
            out[r, : len(kept)] = kept
            r += 1
    return out


def _valid(doc: np.ndarray) -> np.ndarray:
    return doc > 0


def attention_scores(model: HierarchicalCoder, doc: np.ndarray, label: int) -> np.ndarray:
    with torch.no_grad():
        _, a_w, a_s = model(torch.from_numpy(doc[None]), return_attention=True)
    sc = (a_w[0, label] * a_s[0, label].unsqueeze(-1)).numpy().astype(np.float64)
    return np.where(_valid(doc), sc, -np.inf)


def grad_input_scores(model: HierarchicalCoder, doc: np.ndarray, label: int) -> np.ndarray:
    model.eval()
    x = torch.from_numpy(doc[None])
    e = model.embed(x).detach().requires_grad_(True)
    logit = model.forward_from_embeddings(e, x)[0, label]
    (g,) = torch.autograd.grad(logit, e)
    sc = (g * e).sum(-1)[0].detach().numpy().astype(np.float64)
    return np.where(_valid(doc), sc, -np.inf)


def occlusion_scores(model: HierarchicalCoder, doc: np.ndarray, label: int, batch_size: int = 128) -> np.ndarray:
    pos = np.argwhere(_valid(doc))
    variants = []
    for i, j in pos:
        rm = np.zeros_like(doc, dtype=bool)
        rm[i, j] = True
        variants.append(delete_tokens(doc, rm))
    with torch.no_grad():
        p0 = torch.sigmoid(model(torch.from_numpy(doc[None])))[0, label].item()
        ps = []
        for k in range(0, len(variants), batch_size):
            xb = torch.from_numpy(np.stack(variants[k : k + batch_size]))
            ps.append(torch.sigmoid(model(xb))[:, label].numpy())
    sc = np.full(doc.shape, -np.inf)
    if len(pos):
        sc[pos[:, 0], pos[:, 1]] = p0 - np.concatenate(ps)
    return sc


def random_scores(doc: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return np.where(_valid(doc), rng.random(doc.shape), -np.inf)


def explain(
    model: HierarchicalCoder, doc: np.ndarray, label: int, method: str, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Token importance ``(S, W)`` for one document and label with the chosen ``method``."""
    if not (0 <= label < model.n_labels):
        raise ValueError(f"label index {label} out of range 0..{model.n_labels - 1}")
    if not (doc > 0).any():
        raise ValueError("document has no tokens to explain")
    model.eval()
    if method == "attention":
        return attention_scores(model, doc, label)
    if method == "grad_input":
        return grad_input_scores(model, doc, label)
    if method == "occlusion":
        return occlusion_scores(model, doc, label)
    if method == "random":
        return random_scores(doc, rng or np.random.default_rng(0))
    raise ValueError(f"unknown method {method!r}; choose from {METHODS}")


def top_tokens(scores: np.ndarray, doc: np.ndarray, itos: list[str], k: int = 10) -> list[tuple[str, float]]:
    """The ``k`` highest-scoring tokens as (word, score) pairs."""
    flat = np.argsort(-scores, axis=None)[:k]
    out = []
    for f in flat:
        i, j = np.unravel_index(f, scores.shape)
        if np.isfinite(scores[i, j]):
            out.append((itos[doc[i, j]], float(scores[i, j])))
    return out
