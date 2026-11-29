"""ERASER faithfulness of label-wise explanations on the PubMed dental test years (2023-2024).

Loads the seed-0 checkpoints written by run_pubmed_performance.py and evaluates every
(document, gold-positive label) pair of a fixed random sample of test documents.
Writes results/pubmed_faithfulness.json (and a few example explanations).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from common import LABELS, RESULTS, ROOT, load_splits  # noqa: E402

from labelwise.explain import METHODS, explain, top_tokens  # noqa: E402
from labelwise.faithfulness import BINS, faithfulness  # noqa: E402
from labelwise.models import MODELS  # noqa: E402
from labelwise.text import Vocab  # noqa: E402

N_DOCS = 60
CHECKPOINTS = ("hlan_s0", "hlan_le_s0", "hagru_s0", "han_s0")


def _mean_ci(v):
    v = np.asarray(v, dtype=float)
    se = v.std(ddof=1) / np.sqrt(len(v))
    return {"mean": float(v.mean()), "ci95": [float(v.mean() - 1.96 * se), float(v.mean() + 1.96 * se)], "n": len(v)}


def main() -> None:
    torch.set_num_threads(2)
    d, vocab = load_splits()
    x, y = d["test"]["x"], d["test"]["y"]
    idx = np.random.default_rng(7).choice(len(x), size=N_DOCS, replace=False)
    out = {"n_docs": N_DOCS, "bins": list(BINS), "sample_seed": 7, "models": {}, "examples": []}
    for name in CHECKPOINTS:
        ck = torch.load(ROOT / "data" / "checkpoints" / f"{name}.pt", map_location="cpu", weights_only=True)
        assert ck["vocab"] == vocab.itos
        cfg = ck["config"]
        m = MODELS[cfg["model"]](len(vocab), len(LABELS), emb_dim=cfg["emb_dim"], hidden=cfg["hidden"])
        m.load_state_dict(ck["state_dict"])
        m.eval()
        rng = np.random.default_rng(0)
        rows = {meth: [] for meth in METHODS}
        for i in idx:
            for lab in np.flatnonzero(y[i]):
                for meth in METHODS:
                    sc = explain(m, x[i], int(lab), meth, rng)
                    f = faithfulness(m, x[i], int(lab), sc)
                    rows[meth].append(f)
                    if name == "hlan_s0" and len(out["examples"]) < 8 and meth == "attention":
                        out["examples"].append({"pmid": d["test"]["records"][i]["pmid"], "label": LABELS[lab],
                                                "p": round(f["p_full"], 3),
                                                "top_tokens": [w for w, _ in top_tokens(sc, x[i], Vocab(vocab.itos).itos, 8)]})
        res = {}
        for meth, rs in rows.items():
            res[meth] = {
                "aopc_comprehensiveness": _mean_ci([r["aopc_comprehensiveness"] for r in rs]),
                "aopc_sufficiency": _mean_ci([r["aopc_sufficiency"] for r in rs]),
                "comprehensiveness_by_bin": [float(np.mean([r["comprehensiveness"][b] for r in rs])) for b in range(len(BINS))],
                "sufficiency_by_bin": [float(np.mean([r["sufficiency"][b] for r in rs])) for b in range(len(BINS))],
                "mean_p_full": float(np.mean([r["p_full"] for r in rs])),
            }
        out["models"][name] = res
        (RESULTS / "pubmed_faithfulness.json").write_text(json.dumps(out, indent=2))
        print(name, {k: round(v["aopc_comprehensiveness"]["mean"], 3) for k, v in res.items()}, flush=True)


if __name__ == "__main__":
    main()
