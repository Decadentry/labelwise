"""Tokenisation, vocabulary and hierarchical (sentence x word) encoding."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np

_SENT = re.compile(r"(?<=[.!?;])\s+(?=[A-Z0-9(\[])")
_TOK = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")

PAD, UNK = "<pad>", "<unk>"


def split_sentences(text: str) -> list[str]:
    """Split text into sentences on terminal punctuation followed by a capital/digit."""
    parts = [s.strip() for s in _SENT.split(text.strip())]
    return [p for p in parts if p]


def tokenize(sentence: str) -> list[str]:
    """Lower-case word tokens (letters/digits, inner hyphens and apostrophes kept)."""
    return _TOK.findall(sentence.lower())


def to_hierarchy(text: str) -> list[list[str]]:
    """Text -> list of sentences, each a list of tokens (empty sentences dropped)."""
    out = [tokenize(s) for s in split_sentences(text)]
    return [s for s in out if s]


@dataclass
class Vocab:
    """Word <-> index mapping with ``<pad>`` = 0 and ``<unk>`` = 1."""

    itos: list[str] = field(default_factory=lambda: [PAD, UNK])

    def __post_init__(self) -> None:
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    @classmethod
    def build(cls, docs: Iterable[list[list[str]]], min_freq: int = 2, max_size: int | None = 30000) -> Vocab:
        c: Counter[str] = Counter()
        for d in docs:
            for s in d:
                c.update(s)
        words = [w for w, n in sorted(c.items(), key=lambda x: (-x[1], x[0])) if n >= min_freq]
        if max_size is not None:
            words = words[: max_size - 2]
        return cls([PAD, UNK, *words])

    def __len__(self) -> int:
        return len(self.itos)

    def index(self, w: str) -> int:
        return self.stoi.get(w, 1)


def encode(
    docs: Sequence[list[list[str]]], vocab: Vocab, max_sents: int = 16, max_words: int = 48
) -> np.ndarray:
    """Encode hierarchical docs into an int64 array of shape (n_docs, max_sents, max_words).

    Long sentences are truncated and extra sentences dropped; padding index is 0.
    """
    x = np.zeros((len(docs), max_sents, max_words), dtype=np.int64)
    for i, d in enumerate(docs):
        for j, s in enumerate(d[:max_sents]):
            ids = [vocab.index(w) for w in s[:max_words]]
            x[i, j, : len(ids)] = ids
    return x


def multi_hot(label_lists: Sequence[Sequence[str]], labels: Sequence[str]) -> np.ndarray:
    """Label-name lists -> float32 multi-hot matrix (n_docs, n_labels)."""
    pos = {name: k for k, name in enumerate(labels)}
    y = np.zeros((len(label_lists), len(labels)), dtype=np.float32)
    for i, ls in enumerate(label_lists):
        for name in ls:
            if name in pos:
                y[i, pos[name]] = 1.0
    return y
