"""Synthetic dental clinical notes with planted, label-specific evidence.

Used to test explanation *plausibility* with known ground truth. No real patient data. Each
note mixes neutral sentences with one evidence sentence per positive label; words inside
``[...]`` in a template are the label's evidence tokens. With probability ``p_negated`` a
negative label gets a *negated* mention ("no signs of ...") that shares vocabulary with the
evidence but must not trigger the label - a hard case for explanations.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .text import tokenize

SYN_LABELS = ("periodontitis", "caries", "pulpitis", "peri_implantitis", "tmd", "oral_lesion")

EVIDENCE: dict[str, list[str]] = {
    "periodontitis": [
        "Charting showed [probing depths] of {n} mm with [bleeding on probing] at the molar sites.",
        "Radiographs confirm [horizontal bone loss] around the lower incisors.",
        "There is [attachment loss] of {n} mm and [furcation involvement] on tooth {t}.",
    ],
    "caries": [
        "A [cavitated lesion] is present on the occlusal surface of tooth {t}.",
        "Bitewings show [proximal radiolucency] reaching dentine on tooth {t}.",
        "The patient has [active caries] with soft [demineralised dentine].",
    ],
    "pulpitis": [
        "The patient reports [lingering pain] to cold on tooth {t}.",
        "Pain is [spontaneous] and [throbbing] and keeps the patient awake at night.",
        "Cold testing gives an [exaggerated response] that persists for {n} seconds.",
    ],
    "peri_implantitis": [
        "The implant at site {t} shows [suppuration] and [progressive bone loss] around the fixture.",
        "[Peri-implant pockets] of {n} mm with [bleeding] were recorded at the implant.",
    ],
    "tmd": [
        "She describes [jaw clicking] and [limited opening] of {n} mm.",
        "Palpation of the [masseter] is [tender] on the left side.",
        "There is [joint pain] on chewing with [deviation] on opening.",
    ],
    "oral_lesion": [
        "A [white patch] that does not rub off is seen on the lateral border of the tongue.",
        "An [ulcer] of {n} mm with [indurated margins] is present on the floor of the mouth.",
        "[Reticular striae] are visible on both buccal mucosae.",
    ],
}

NEGATED: dict[str, list[str]] = {
    "periodontitis": ["No probing depths above 3 mm and no bone loss were found.", "There are no signs of attachment loss."],
    "caries": ["No cavitated lesion or radiolucency is visible on the bitewings.", "Caries risk is low with no active lesions."],
    "pulpitis": ["Cold testing is within normal limits with no lingering pain.", "There is no spontaneous pain."],
    "peri_implantitis": ["The implants are stable with no suppuration or bleeding.", "No peri-implant bone loss is seen."],
    "tmd": ["No jaw clicking, joint pain or limited opening is reported.", "The masseter is not tender."],
    "oral_lesion": ["The oral mucosa is normal with no ulcer or white patch.", "No mucosal lesions are present."],
}

NEUTRAL = [
    "The patient attended for a routine review appointment.",
    "Medical history is unchanged since the last visit.",
    "Oral hygiene instructions were reinforced today.",
    "The patient brushes twice daily with a fluoride toothpaste.",
    "Blood pressure was recorded before treatment.",
    "Consent was obtained after discussing the options.",
    "A review appointment was booked for {n} weeks.",
    "The patient is a non smoker and drinks coffee daily.",
    "Local anaesthetic was not required for the examination.",
    "Full mouth photographs were taken for the records.",
    "The patient is anxious about treatment and prefers short visits.",
    "Previous restorations are intact and well adapted.",
]

_BR = re.compile(r"\[([^\]]+)\]")


@dataclass
class SyntheticNote:
    sentences: list[list[str]]
    labels: list[str]
    evidence: dict[str, list[list[bool]]]  # label -> per-sentence per-token evidence flags


def _fill(tpl: str, rng: np.random.Generator) -> str:
    return tpl.replace("{n}", str(int(rng.integers(2, 12)))).replace("{t}", str(int(rng.choice([16, 26, 36, 46, 11, 21]))))


def _tokens_with_flags(sentence: str) -> tuple[list[str], list[bool]]:
    toks, flags = [], []
    pos = 0
    for m in _BR.finditer(sentence):
        for t in tokenize(sentence[pos : m.start()]):
            toks.append(t)
            flags.append(False)
        for t in tokenize(m.group(1)):
            toks.append(t)
            flags.append(True)
        pos = m.end()
    for t in tokenize(sentence[pos:]):
        toks.append(t)
        flags.append(False)
    return toks, flags


def generate(
    n: int,
    seed: int = 0,
    prevalence: float = 0.3,
    p_negated: float = 0.3,
    n_neutral: tuple[int, int] = (3, 7),
    labels: tuple[str, ...] = SYN_LABELS,
) -> list[SyntheticNote]:
    """Generate ``n`` notes; each label is positive independently with ``prevalence``."""
    rng = np.random.default_rng(seed)
    notes = []
    for _ in range(n):
        pos = [lab for lab in labels if rng.random() < prevalence]
        items: list[tuple[str, str | None]] = []
        for _k in range(int(rng.integers(n_neutral[0], n_neutral[1] + 1))):
            items.append((_fill(str(rng.choice(NEUTRAL)), rng), None))
        for lab in pos:
            items.append((_fill(str(rng.choice(EVIDENCE[lab])), rng), lab))
        for lab in labels:
            if lab not in pos and rng.random() < p_negated:
                items.append((str(rng.choice(NEGATED[lab])), None))
        order = rng.permutation(len(items))
        sents, ev = [], {lab: [] for lab in pos}
        for i in order:
            text, lab = items[i]
            toks, flags = _tokens_with_flags(text)
            sents.append(toks)
            for p in pos:
                ev[p].append(flags if p == lab else [False] * len(toks))
        notes.append(SyntheticNote(sents, sorted(pos), ev))
    return notes


def evidence_mask(note: SyntheticNote, label: str, max_sents: int, max_words: int) -> np.ndarray:
    """Boolean (max_sents, max_words) evidence mask aligned with :func:`labelwise.text.encode`."""
    m = np.zeros((max_sents, max_words), dtype=bool)
    for i, flags in enumerate(note.evidence.get(label, [])[:max_sents]):
        f = flags[:max_words]
        m[i, : len(f)] = f
    return m


def evidence_sentence_mask(note: SyntheticNote, label: str, max_sents: int, max_words: int) -> np.ndarray:
    """Like :func:`evidence_mask` but marks every token of the label's evidence sentence(s)."""
    m = np.zeros((max_sents, max_words), dtype=bool)
    for i, flags in enumerate(note.evidence.get(label, [])[:max_sents]):
        if any(flags):
            m[i, : min(len(flags), max_words)] = True
    return m
