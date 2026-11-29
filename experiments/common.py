"""Shared data preparation for the experiments (PubMed dental corpus, temporal split)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from labelwise.pubmed import DENTAL_LABELS, document_text, load_corpus
from labelwise.text import Vocab, encode, multi_hot, to_hierarchy

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "pubmed_dental.jsonl"
RESULTS = ROOT / "results"
MAX_SENTS, MAX_WORDS = 16, 40
LABELS = list(DENTAL_LABELS)
SPLITS = {"train": range(2015, 2022), "val": range(2022, 2023), "test": range(2023, 2025)}


def load_splits():
    recs = load_corpus(DATA)
    out = {}
    for name, yrs in SPLITS.items():
        rs = [r for r in recs if r["year"] in yrs]
        out[name] = {
            "records": rs,
            "texts": [document_text(r) for r in rs],
            "hier": [to_hierarchy(document_text(r)) for r in rs],
            "y": multi_hot([r["labels"] for r in rs], LABELS),
        }
    vocab = Vocab.build(out["train"]["hier"], min_freq=3)
    for d in out.values():
        d["x"] = encode(d["hier"], vocab, MAX_SENTS, MAX_WORDS)
    return out, vocab


def label_prevalence(y: np.ndarray) -> dict:
    return {lab: int(v) for lab, v in zip(LABELS, y.sum(0), strict=True)}
