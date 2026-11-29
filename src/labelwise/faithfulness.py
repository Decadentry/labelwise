"""ERASER-style faithfulness and plausibility metrics for label-wise explanations.

Faithfulness (DeYoung et al., ACL 2020), for a document ``x``, label ``l`` and the top-k% most
important tokens ``r_k``:

* comprehensiveness_k = p_l(x) - p_l(x without r_k)  (higher = rationale was needed)
* sufficiency_k       = p_l(x) - p_l(r_k only)       (lower = rationale is enough)

AOPC versions average over the bins k in {1, 5, 10, 20, 50}% (ERASER default). Tokens are
deleted, not masked (see :func:`labelwise.explain.delete_tokens`).

Plausibility on documents with known evidence tokens: token-level AUPRC of the importance
scores against the evidence mask, and precision of the top-|evidence| tokens.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from .explain import delete_tokens

BINS = (0.01, 0.05, 0.10, 0.20, 0.50)


def _topk_mask(scores: np.ndarray, frac: float) -> np.ndarray:
    valid = np.isfinite(scores)
    n = int(valid.sum())
    k = max(1, math.ceil(frac * n)) if n else 0
    order = np.argsort(-np.where(valid, scores, -np.inf), axis=None, kind="stable")[:k]
    m = np.zeros(scores.shape, dtype=bool)
    m[np.unravel_index(order, scores.shape)] = True
    return m & valid


def faithfulness(model, doc: np.ndarray, label: int, scores: np.ndarray, bins=BINS) -> dict:
    """Comprehensiveness and sufficiency per bin plus their AOPC for one (doc, label)."""
    if not (doc > 0).any():
        raise ValueError("document has no tokens")
    variants = [doc]
    for b in bins:
        m = _topk_mask(scores, b)
        variants.append(delete_tokens(doc, m))  # without rationale
        variants.append(delete_tokens(doc, (doc > 0) & ~m))  # rationale only
    with torch.no_grad():
        p = torch.sigmoid(model(torch.from_numpy(np.stack(variants))))[:, label].numpy().astype(float)
    p0 = p[0]
    comp = [p0 - p[1 + 2 * i] for i in range(len(bins))]
    suff = [p0 - p[2 + 2 * i] for i in range(len(bins))]
    return {
        "p_full": float(p0),
        "comprehensiveness": [float(c) for c in comp],
        "sufficiency": [float(s) for s in suff],
        "aopc_comprehensiveness": float(np.mean(comp)),
        "aopc_sufficiency": float(np.mean(suff)),
    }


def plausibility(scores: np.ndarray, evidence: np.ndarray) -> dict:
    """Token AUPRC and top-|evidence| precision against a boolean evidence mask (S, W)."""
    valid = np.isfinite(scores)
    y = evidence[valid].astype(int)
    s = scores[valid]
    if y.sum() == 0 or y.sum() == len(y):
        return {"auprc": float("nan"), "precision_at_evidence": float("nan"), "n_evidence": int(y.sum())}
    k = int(y.sum())
    top = np.argsort(-s, kind="stable")[:k]
    return {
        "auprc": float(average_precision_score(y, s)),
        "precision_at_evidence": float(y[top].mean()),
        "n_evidence": k,
    }


def summarise(rows: list[dict], keys=("aopc_comprehensiveness", "aopc_sufficiency")) -> dict:
    """Mean and 95% normal-approximation CI over (doc, label) rows for each key."""
    out = {"n_pairs": len(rows)}
    for k in keys:
        v = np.array([r[k] for r in rows if np.isfinite(r[k])], dtype=float)
        if len(v) == 0:
            out[k] = {"mean": float("nan"), "ci95": [float("nan")] * 2, "n": 0}
            continue
        se = v.std(ddof=1) / math.sqrt(len(v)) if len(v) > 1 else 0.0
        out[k] = {"mean": float(v.mean()), "ci95": [float(v.mean() - 1.96 * se), float(v.mean() + 1.96 * se)], "n": len(v)}
    return out
