"""Download the PubMed dental MeSH corpus used in the labelwise experiments.

DATA LICENCE NOTICE: PubMed citation data are provided by the US National Library of Medicine
(NCBI E-utilities; see https://www.ncbi.nlm.nih.gov/home/about/policies/). Abstracts may be
protected by the publishers' copyright. The corpus is downloaded for local research and
education use only and is NOT redistributed with this repository. Please respect the NCBI
usage policy (max 3 requests/second without an API key).

Usage: python scripts/download_pubmed_dental.py [--out data/pubmed_dental.jsonl]
"""

from __future__ import annotations

import argparse
import json

from labelwise.pubmed import build_corpus


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="data/pubmed_dental.jsonl")
    ap.add_argument("--per-label-year", type=int, default=50)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    print(json.dumps(build_corpus(a.out, per_label_year=a.per_label_year, seed=a.seed), indent=2))


if __name__ == "__main__":
    main()
