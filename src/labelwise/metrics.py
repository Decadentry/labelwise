"""Multi-label evaluation metrics (micro/macro AUC and F1, precision@k)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def _f1(tp: float, fp: float, fn: float) -> float:
    d = 2 * tp + fp + fn
    return float(2 * tp / d) if d > 0 else 0.0


def precision_at_k(y: np.ndarray, p: np.ndarray, k: int) -> float:
    """Mean fraction of the top-``k`` scored labels per document that are correct."""
    k = min(k, p.shape[1])
    top = np.argsort(-p, axis=1)[:, :k]
    return float(np.take_along_axis(y, top, axis=1).sum(1).mean() / k)


def evaluate(y: np.ndarray, p: np.ndarray, threshold: float = 0.5, ks: tuple[int, ...] = (1, 3)) -> dict:
    """Return micro/macro AUC, micro/macro F1 at ``threshold`` and P@k.

    Macro scores average over labels that have both classes in ``y`` (AUC) or any positive
    gold/predicted case (F1); the number of labels used is reported.
    """
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    yhat = (p >= threshold).astype(float)
    tp = (yhat * y).sum(0)
    fp = (yhat * (1 - y)).sum(0)
    fn = ((1 - yhat) * y).sum(0)
    out: dict = {
        "n_docs": int(y.shape[0]),
        "micro_f1": _f1(tp.sum(), fp.sum(), fn.sum()),
        "threshold": threshold,
    }
    f1s = [_f1(tp[j], fp[j], fn[j]) for j in range(y.shape[1]) if (tp[j] + fp[j] + fn[j]) > 0]
    out["macro_f1"] = float(np.mean(f1s)) if f1s else 0.0
    out["micro_auc"] = float(roc_auc_score(y.ravel(), p.ravel())) if 0 < y.sum() < y.size else float("nan")
    valid = [j for j in range(y.shape[1]) if 0 < y[:, j].sum() < y.shape[0]]
    out["macro_auc"] = float(np.mean([roc_auc_score(y[:, j], p[:, j]) for j in valid])) if valid else float("nan")
    out["n_labels_macro_auc"] = len(valid)
    for k in ks:
        out[f"p_at_{k}"] = precision_at_k(y, p, k)
    return out


def per_label(y: np.ndarray, p: np.ndarray, labels: list[str], threshold: float = 0.5) -> list[dict]:
    """Per-label support, F1 and AUC."""
    rows = []
    for j, name in enumerate(labels):
        yj, pj = y[:, j], p[:, j]
        yh = pj >= threshold
        tp = float((yh & (yj > 0.5)).sum())
        fp = float((yh & (yj < 0.5)).sum())
        fn = float((~yh & (yj > 0.5)).sum())
        auc = float(roc_auc_score(yj, pj)) if 0 < yj.sum() < len(yj) else float("nan")
        rows.append({"label": name, "support": int(yj.sum()), "f1": _f1(tp, fp, fn), "auc": auc})
    return rows
