"""Coding performance on the PubMed dental MeSH corpus (temporal split).

Writes results/pubmed_performance.json and saves model checkpoints to data/checkpoints/
(checkpoints are trained on copyrighted abstracts and are NOT published).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from common import LABELS, RESULTS, ROOT, label_prevalence, load_splits  # noqa: E402

from labelwise.baselines import TfidfLogReg  # noqa: E402
from labelwise.metrics import evaluate, per_label  # noqa: E402
from labelwise.train import TrainConfig, predict, train_model  # noqa: E402

RUNS = [("hlan", False, s) for s in (0, 1, 2)] + [("hlan", True, s) for s in (0, 1, 2)]
RUNS += [("hagru", False, 0), ("han", False, 0)]


def main() -> None:
    d, vocab = load_splits()
    ck = ROOT / "data" / "checkpoints"
    ck.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS / "pubmed_performance.json"
    res = json.loads(out_path.read_text()) if out_path.exists() else {}
    res["data"] = {
        "n": {k: len(v["x"]) for k, v in d.items()},
        "years": {"train": "2015-2021", "val": "2022", "test": "2023-2024"},
        "labels": LABELS,
        "prevalence_test": label_prevalence(d["test"]["y"]),
        "vocab_size": len(vocab),
        "max_sents": int(d["test"]["x"].shape[1]),
        "max_words": int(d["test"]["x"].shape[2]),
    }
    runs = res.setdefault("runs", {})
    if "tfidf_logreg" not in runs:
        t = time.time()
        lr = TfidfLogReg().fit(d["train"]["texts"], d["train"]["y"])
        p = lr.predict_proba(d["test"]["texts"])
        runs["tfidf_logreg"] = {"test": evaluate(d["test"]["y"], p), "seconds": round(time.time() - t, 1)}
        out_path.write_text(json.dumps(res, indent=2))
    for model, le, seed in RUNS:
        name = f"{model}{'_le' if le else ''}_s{seed}"
        if name in runs:
            continue
        cfg = TrainConfig(model=model, label_embedding_init=le, seed=seed, max_epochs=10, patience=2)
        m, hist = train_model(d["train"]["x"], d["train"]["y"], d["val"]["x"], d["val"]["y"], len(vocab), cfg)
        p = predict(m, d["test"]["x"])
        runs[name] = {
            "model": model,
            "label_embedding_init": le,
            "seed": seed,
            "test": evaluate(d["test"]["y"], p),
            "test_per_label": per_label(d["test"]["y"], p, LABELS),
            "history": hist,
        }
        torch.save({"state_dict": m.state_dict(), "config": hist["config"], "vocab": vocab.itos}, ck / f"{name}.pt")
        out_path.write_text(json.dumps(res, indent=2))
        print(name, runs[name]["test"]["micro_f1"], runs[name]["test"]["micro_auc"], hist["seconds"], flush=True)


if __name__ == "__main__":
    main()
