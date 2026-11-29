"""Command-line interface: ``labelwise {demo,download,train,explain}``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import __version__

DISCLAIMER = "labelwise is for research and education only; it is not a medical device."


def _cmd_demo(a: argparse.Namespace) -> int:
    from .explain import explain, top_tokens
    from .faithfulness import faithfulness, plausibility
    from .metrics import evaluate
    from .synthetic import SYN_LABELS, evidence_mask, generate
    from .text import Vocab, encode, multi_hot
    from .train import TrainConfig, predict, train_model

    tr, va, te = generate(a.n_train, seed=a.seed), generate(200, seed=a.seed + 1), generate(200, seed=a.seed + 2)
    vocab = Vocab.build([n.sentences for n in tr], min_freq=1)

    def enc(ns):
        return encode([n.sentences for n in ns], vocab, 16, 24), multi_hot([n.labels for n in ns], SYN_LABELS)

    (xtr, ytr), (xva, yva), (xte, yte) = enc(tr), enc(va), enc(te)
    cfg = TrainConfig(model=a.model, label_embedding_init=a.le, max_epochs=a.epochs, seed=a.seed, hidden=32, emb_dim=50)
    model, _ = train_model(xtr, ytr, xva, yva, len(vocab), cfg)
    perf = evaluate(yte, predict(model, xte))
    i = int(np.flatnonzero(yte.sum(1) > 0)[0])
    lab = int(np.flatnonzero(yte[i])[0])
    s = explain(model, xte[i], lab, a.method, np.random.default_rng(a.seed))
    out = {
        "synthetic_test": {k: round(perf[k], 4) for k in ("micro_f1", "micro_auc", "macro_f1")},
        "example": {
            "label": SYN_LABELS[lab],
            "method": a.method,
            "note": " | ".join(" ".join(t) for t in te[i].sentences),
            "top_tokens": [(w, round(v, 4)) for w, v in top_tokens(s, xte[i], vocab.itos, 8)],
            "faithfulness": {k: round(v, 4) for k, v in faithfulness(model, xte[i], lab, s).items() if not isinstance(v, list)},
            "plausibility": plausibility(s, evidence_mask(te[i], SYN_LABELS[lab], 16, 24)),
        },
        "note": DISCLAIMER,
    }
    print(json.dumps(out, indent=2))
    return 0


def _cmd_download(a: argparse.Namespace) -> int:
    from .pubmed import build_corpus

    print(json.dumps(build_corpus(a.out, per_label_year=a.per_label_year, seed=a.seed), indent=2))
    return 0


def _cmd_train(a: argparse.Namespace) -> int:
    import torch

    from .metrics import evaluate
    from .pubmed import DENTAL_LABELS, document_text, load_corpus
    from .text import Vocab, encode, multi_hot, to_hierarchy
    from .train import TrainConfig, predict, train_model

    if not Path(a.data).exists():
        print(f"error: corpus not found: {a.data}", file=sys.stderr)
        return 2
    recs = load_corpus(a.data)
    labels = list(DENTAL_LABELS)
    tr = [r for r in recs if r["year"] <= a.train_until]
    va = [r for r in recs if r["year"] == a.train_until + 1]
    if not tr or not va:
        print("error: need training years <= --train-until and validation year --train-until+1", file=sys.stderr)
        return 2
    htr = [to_hierarchy(document_text(r)) for r in tr]
    hva = [to_hierarchy(document_text(r)) for r in va]
    vocab = Vocab.build(htr, min_freq=3)
    xtr, xva = encode(htr, vocab, a.max_sents, a.max_words), encode(hva, vocab, a.max_sents, a.max_words)
    ytr, yva = multi_hot([r["labels"] for r in tr], labels), multi_hot([r["labels"] for r in va], labels)
    cfg = TrainConfig(model=a.model, label_embedding_init=a.le, max_epochs=a.epochs, seed=a.seed)
    model, hist = train_model(xtr, ytr, xva, yva, len(vocab), cfg, verbose=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": hist["config"],
            "vocab": vocab.itos,
            "labels": labels,
            "max_sents": a.max_sents,
            "max_words": a.max_words,
        },
        a.out,
    )
    print(json.dumps({"saved": str(a.out), "val": evaluate(yva, predict(model, xva))}, indent=2))
    return 0


def _cmd_explain(a: argparse.Namespace) -> int:
    import torch

    from .explain import explain, top_tokens
    from .faithfulness import faithfulness
    from .models import MODELS
    from .text import Vocab, encode, to_hierarchy

    if not Path(a.checkpoint).exists():
        print(f"error: checkpoint not found: {a.checkpoint}", file=sys.stderr)
        return 2
    if a.k < 1:
        print("error: --k must be >= 1", file=sys.stderr)
        return 2
    try:
        ck = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    except Exception as exc:  # corrupt or foreign file
        print(f"error: cannot read checkpoint {a.checkpoint}: {type(exc).__name__}", file=sys.stderr)
        return 2
    labels = ck.get("labels")
    if not labels:
        print("error: checkpoint has no label list (create it with `labelwise train`)", file=sys.stderr)
        return 2
    if a.label not in labels:
        print(f"error: unknown label {a.label!r}; choose from {labels}", file=sys.stderr)
        return 2
    cfg = ck["config"]
    vocab = Vocab(ck["vocab"])
    model = MODELS[cfg["model"]](len(vocab), len(labels), emb_dim=cfg["emb_dim"], hidden=cfg["hidden"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    if a.text_file and not Path(a.text_file).exists():
        print(f"error: text file not found: {a.text_file}", file=sys.stderr)
        return 2
    text = Path(a.text_file).read_text() if a.text_file else a.text
    if not text or not to_hierarchy(text):
        print("error: empty text", file=sys.stderr)
        return 2
    x = encode([to_hierarchy(text)], vocab, ck["max_sents"], ck["max_words"])[0]
    lab = labels.index(a.label)
    s = explain(model, x, lab, a.method, np.random.default_rng(0))
    f = faithfulness(model, x, lab, s)
    print(
        json.dumps(
            {
                "label": a.label,
                "probability": round(f["p_full"], 4),
                "method": a.method,
                "top_tokens": [(w, round(v, 4)) for w, v in top_tokens(s, x, vocab.itos, a.k)],
                "aopc_comprehensiveness": round(f["aopc_comprehensiveness"], 4),
                "aopc_sufficiency": round(f["aopc_sufficiency"], 4),
                "note": DISCLAIMER,
            },
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    from .explain import METHODS
    from .models import MODELS

    p = argparse.ArgumentParser(prog="labelwise", description=f"Label-wise explainable text coding. {DISCLAIMER}")
    p.add_argument("--version", action="version", version=f"labelwise {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="train a small model on synthetic dental notes and explain one prediction")
    d.add_argument("--model", choices=sorted(MODELS), default="hlan")
    d.add_argument("--method", choices=METHODS, default="attention")
    d.add_argument("--le", action="store_true", help="label-embedding initialisation")
    d.add_argument("--n-train", type=int, default=600)
    d.add_argument("--epochs", type=int, default=4)
    d.add_argument("--seed", type=int, default=0)
    d.set_defaults(func=_cmd_demo)

    g = sub.add_parser("download", help="download the PubMed dental MeSH corpus (NCBI E-utilities)")
    g.add_argument("--out", default="data/pubmed_dental.jsonl")
    g.add_argument("--per-label-year", type=int, default=50)
    g.add_argument("--seed", type=int, default=13)
    g.set_defaults(func=_cmd_download)

    t = sub.add_parser("train", help="train on a downloaded corpus (temporal split by year)")
    t.add_argument("--data", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--model", choices=sorted(MODELS), default="hlan")
    t.add_argument("--le", action="store_true")
    t.add_argument("--train-until", type=int, default=2021)
    t.add_argument("--epochs", type=int, default=10)
    t.add_argument("--max-sents", type=int, default=16)
    t.add_argument("--max-words", type=int, default=40)
    t.add_argument("--seed", type=int, default=0)
    t.set_defaults(func=_cmd_train)

    e = sub.add_parser("explain", help="explain one label for a text with a trained checkpoint")
    e.add_argument("--checkpoint", required=True)
    e.add_argument("--label", required=True)
    src = e.add_mutually_exclusive_group(required=True)
    src.add_argument("--text")
    src.add_argument("--text-file")
    e.add_argument("--method", choices=METHODS, default="attention")
    e.add_argument("--k", type=int, default=10)
    e.set_defaults(func=_cmd_explain)
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    return a.func(a)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
