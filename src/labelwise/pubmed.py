"""Build a multi-label dental literature corpus from PubMed (NCBI E-utilities).

Each document is a PubMed title + abstract. Labels are MeSH *major topic* descriptors
(PubMed ``[majr]`` search, which includes narrower descriptors). Label membership is exact:
for every label and publication year the complete PMID set is retrieved, so a sampled
document carries every label whose set contains it.

Abstract text is copyright of the publishers. This module downloads it for local research
use only; the corpus is never redistributed with the package (see DATA_LICENCE notice in
``scripts/download_pubmed_dental.py``).
"""

from __future__ import annotations

import json
import random
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"

#: Label name -> MeSH major-topic query term (each is a MeSH descriptor).
DENTAL_LABELS: dict[str, str] = {
    "periodontitis": "Periodontitis",
    "gingivitis": "Gingivitis",
    "dental_caries": "Dental Caries",
    "dental_implants": "Dental Implants",
    "peri_implantitis": "Peri-Implantitis",
    "malocclusion": "Malocclusion",
    "orthodontic_appliances": "Orthodontic Appliances",
    "mouth_neoplasms": "Mouth Neoplasms",
    "oral_lichen_planus": "Lichen Planus, Oral",
    "tmj_disorders": "Temporomandibular Joint Disorders",
    "root_canal_therapy": "Root Canal Therapy",
    "pulpitis": "Pulpitis",
    "third_molar": "Molar, Third",
    "dentin_sensitivity": "Dentin Sensitivity",
    "tooth_erosion": "Tooth Erosion",
    "cleft_palate": "Cleft Palate",
}


def _get(endpoint: str, params: dict[str, str | int], retries: int = 4) -> bytes:
    url = EUTILS + endpoint + "?" + urllib.parse.urlencode(params)
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:  # noqa: S310 (fixed https host)
                data = r.read()
            time.sleep(0.36)  # stay below 3 requests/s (NCBI policy without API key)
            return data
        except Exception:  # pragma: no cover - network
            if attempt == retries - 1:
                raise
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError("unreachable")  # pragma: no cover


def label_query(term: str, year: int) -> str:
    """PubMed query for one label and publication year (English, has abstract)."""
    return f'"{term}"[majr] AND hasabstract AND english[la] AND {year}[dp]'


def esearch_all(query: str, retmax: int = 10000) -> list[str]:
    """Return all PMIDs for ``query`` (up to ``retmax``)."""
    xml = _get("esearch.fcgi", {"db": "pubmed", "term": query, "retmax": retmax})
    root = ET.fromstring(xml)
    return [e.text or "" for e in root.iter("Id")]


def parse_efetch(xml: bytes) -> list[dict]:
    """Parse efetch PubMed XML into ``{pmid, year, title, abstract}`` records."""
    out = []
    root = ET.fromstring(xml)
    for art in root.iter("PubmedArticle"):
        pmid = art.findtext(".//MedlineCitation/PMID") or ""
        title = "".join(art.find(".//ArticleTitle").itertext()) if art.find(".//ArticleTitle") is not None else ""
        parts = []
        for ab in art.iter("AbstractText"):
            txt = "".join(ab.itertext()).strip()
            if txt:
                parts.append(txt)
        out.append({"pmid": pmid, "title": title.strip(), "abstract": " ".join(parts)})
    return out


def build_corpus(
    out_path: str | Path,
    years: range = range(2015, 2025),
    per_label_year: int = 50,
    labels: dict[str, str] | None = None,
    seed: int = 13,
) -> dict:
    """Download the corpus to ``out_path`` (JSON lines) and return a summary dict.

    The function is resumable: label sets are cached next to ``out_path``.
    """
    labels = labels or DENTAL_LABELS
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sets_path = out_path.with_suffix(".labelsets.json")
    sets: dict[str, dict[str, list[str]]] = {}
    if sets_path.exists():
        sets = json.loads(sets_path.read_text())
    for name, term in labels.items():
        for y in years:
            key = str(y)
            if key in sets.get(name, {}):
                continue
            sets.setdefault(name, {})[key] = esearch_all(label_query(term, y))
        sets_path.write_text(json.dumps(sets))
    rng = random.Random(seed)
    pmid_year: dict[str, int] = {}
    pmid_labels: dict[str, set[str]] = {}
    for name in labels:
        for y in years:
            for p in sets[name][str(y)]:
                pmid_year[p] = y
                pmid_labels.setdefault(p, set()).add(name)
    chosen: set[str] = set()
    for name in labels:
        for y in years:
            pool = sorted(sets[name][str(y)])
            rng.shuffle(pool)
            chosen.update(pool[:per_label_year])
    chosen_sorted = sorted(chosen, key=int)
    records = []
    for i in range(0, len(chosen_sorted), 200):
        batch = chosen_sorted[i : i + 200]
        xml = _get("efetch.fcgi", {"db": "pubmed", "id": ",".join(batch), "retmode": "xml"})
        records.extend(parse_efetch(xml))
    n = 0
    with out_path.open("w") as f:
        for r in records:
            if not r["abstract"]:
                continue
            r["year"] = pmid_year[r["pmid"]]
            r["labels"] = sorted(pmid_labels[r["pmid"]])
            f.write(json.dumps(r) + "\n")
            n += 1
    summary = {
        "n_documents": n,
        "labels": list(labels),
        "years": [years.start, years.stop - 1],
        "per_label_year": per_label_year,
        "seed": seed,
        "set_sizes": {k: sum(len(v) for v in d.values()) for k, d in sets.items()},
    }
    out_path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def load_corpus(path: str | Path) -> list[dict]:
    """Read a JSON-lines corpus written by :func:`build_corpus`."""
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


_WS = re.compile(r"\s+")


def document_text(rec: dict) -> str:
    """Title and abstract joined as one document."""
    return _WS.sub(" ", f"{rec['title']} {rec['abstract']}").strip()
