"""Explanation plausibility and faithfulness on synthetic dental notes with planted evidence.

Writes results/synthetic.json. Models: HLAN, HA-GRU, HAN (seed 0). For every
(test note, positive label) pair and explainer: ERASER AOPC comprehensiveness/sufficiency and
token AUPRC against that label's planted evidence. Pairs from notes with >= 2 positive labels
are reported separately, because label-specific explanations matter most there.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import RESULTS  # noqa: E402

from labelwise.explain import METHODS, explain  # noqa: E402
from labelwise.faithfulness import faithfulness, plausibility  # noqa: E402
from labelwise.metrics import evaluate  # noqa: E402
from labelwise.synthetic import SYN_LABELS, evidence_mask, evidence_sentence_mask, generate  # noqa: E402
from labelwise.text import Vocab, encode, multi_hot  # noqa: E402
from labelwise.train import TrainConfig, predict, train_model  # noqa: E402

S, W = 16, 24
N_EXPLAIN = 120


def _mean_ci(v):
    v = np.asarray([x for x in v if np.isfinite(x)], dtype=float)
    if len(v) < 2:
        return {"mean": float(v.mean()) if len(v) else float("nan"), "n": len(v)}
    se = v.std(ddof=1) / np.sqrt(len(v))
    return {"mean": float(v.mean()), "ci95": [float(v.mean() - 1.96 * se), float(v.mean() + 1.96 * se)], "n": len(v)}


def main() -> None:
    tr, va, te = generate(2000, seed=101), generate(300, seed=102), generate(400, seed=103)
    vocab = Vocab.build([n.sentences for n in tr], min_freq=1)

    def enc(ns):
        return encode([n.sentences for n in ns], vocab, S, W), multi_hot([n.labels for n in ns], SYN_LABELS)

    (xtr, ytr), (xva, yva), (xte, yte) = enc(tr), enc(va), enc(te)
    out = {
        "data": {
            "n": {"train": len(tr), "val": len(va), "test": len(te)},
            "labels": list(SYN_LABELS),
            "prevalence": 0.3,
            "p_negated": 0.3,
            "n_explained_notes": N_EXPLAIN,
        },
        "runs": {},
    }
    prev = RESULTS / "synthetic.json"
    if prev.exists():
        old = json.loads(prev.read_text()).get("runs", {})
        out["runs"] = {k: v for k, v in old.items() if "sentence_evidence_auprc" in v["explanations"]["attention"]}
    for model in ("hlan", "hagru", "han"):
        for seed in (0,):
            if f"{model}_s{seed}" in out["runs"]:
                continue
            cfg = TrainConfig(model=model, seed=seed, max_epochs=8, patience=2, hidden=32, emb_dim=50)
            m, hist = train_model(xtr, ytr, xva, yva, len(vocab), cfg)
            perf = evaluate(yte, predict(m, xte))
            rng = np.random.default_rng(seed)
            rows = []
            for i in range(N_EXPLAIN):
                multi = int(yte[i].sum()) >= 2
                for lab in np.flatnonzero(yte[i]):
                    ev = evidence_mask(te[i], SYN_LABELS[lab], S, W)
                    evs = evidence_sentence_mask(te[i], SYN_LABELS[lab], S, W)
                    for meth in METHODS:
                        sc = explain(m, xte[i], int(lab), meth, rng)
                        f = faithfulness(m, xte[i], int(lab), sc)
                        p = plausibility(sc, ev)
                        ps = plausibility(sc, evs)
                        rows.append({"method": meth, "multi": multi, "comp": f["aopc_comprehensiveness"],
                                     "suff": f["aopc_sufficiency"], "auprc": p["auprc"], "p_at_ev": p["precision_at_evidence"],
                                     "auprc_sent": ps["auprc"], "p_at_ev_sent": ps["precision_at_evidence"]})
            summ = {}
            for meth in METHODS:
                r = [x for x in rows if x["method"] == meth]
                rm = [x for x in r if x["multi"]]
                summ[meth] = {
                    "aopc_comprehensiveness": _mean_ci([x["comp"] for x in r]),
                    "aopc_sufficiency": _mean_ci([x["suff"] for x in r]),
                    "token_auprc": _mean_ci([x["auprc"] for x in r]),
                    "precision_at_evidence": _mean_ci([x["p_at_ev"] for x in r]),
                    "token_auprc_multilabel_notes": _mean_ci([x["auprc"] for x in rm]),
                    "sentence_evidence_auprc": _mean_ci([x["auprc_sent"] for x in r]),
                    "sentence_evidence_precision": _mean_ci([x["p_at_ev_sent"] for x in r]),
                    "sentence_evidence_auprc_multilabel_notes": _mean_ci([x["auprc_sent"] for x in rm]),
                }
            name = f"{model}_s{seed}"
            out["runs"][name] = {"model": model, "seed": seed, "test": perf, "explanations": summ,
                                 "epochs_trained": len(hist["epochs"])}
            (RESULTS / "synthetic.json").write_text(json.dumps(out, indent=2))
            print(name, round(perf["micro_f1"], 4), {k: round(v["token_auprc"]["mean"], 3) for k, v in summ.items()}, flush=True)


if __name__ == "__main__":
    main()
