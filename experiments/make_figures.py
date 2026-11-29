"""Figures and Markdown tables from results/*.json (no training)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
FIG = ROOT / "docs" / "figures"
METHODS = ("attention", "grad_input", "occlusion", "random")
COLORS = {"attention": "#0E7C7B", "grad_input": "#D17A22", "occlusion": "#5B5EA6", "random": "#9AA0A6"}
NAMES = {"hlan_s0": "HLAN", "hlan_le_s0": "HLAN+LE", "hagru_s0": "HA-GRU", "han_s0": "HAN"}


def perf_table() -> str:
    p = json.loads((R / "pubmed_performance.json").read_text())["runs"]
    groups: dict[str, list[dict]] = {}
    for name, r in p.items():
        key = "tfidf_logreg" if name == "tfidf_logreg" else name.rsplit("_s", 1)[0]
        groups.setdefault(key, []).append(r["test"])
    rows = ["| Model | Seeds | Micro-F1 | Macro-F1 | Micro-AUC | Macro-AUC | P@1 |", "|---|---|---|---|---|---|---|"]
    for key in ("tfidf_logreg", "han", "hagru", "hlan", "hlan_le"):
        if key not in groups:
            continue
        g = groups[key]

        def f(k, g=g):
            v = np.array([x[k] for x in g])
            return f"{v.mean():.3f}" + (f" ± {v.std(ddof=1):.3f}" if len(v) > 1 else "")

        label = {"tfidf_logreg": "TF-IDF + logistic regression", "han": "HAN", "hagru": "HA-GRU", "hlan": "HLAN",
                 "hlan_le": "HLAN + LE"}[key]
        seeds = "-" if key == "tfidf_logreg" else str(len(g))
        cells = [f(k) for k in ("micro_f1", "macro_f1", "micro_auc", "macro_auc", "p_at_1")]
        rows.append(f"| {label} | {seeds} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def faith_table_and_figure() -> str:
    f = json.loads((R / "pubmed_faithfulness.json").read_text())
    rows = ["| Model | Explainer | AOPC comprehensiveness (95% CI) | AOPC sufficiency (95% CI) |", "|---|---|---|---|"]
    for name, res in f["models"].items():
        for m in METHODS:
            c, s = res[m]["aopc_comprehensiveness"], res[m]["aopc_sufficiency"]
            rows.append(f"| {NAMES.get(name, name)} | {m} | {c['mean']:.3f} ({c['ci95'][0]:.3f} to {c['ci95'][1]:.3f}) | "
                        f"{s['mean']:.3f} ({s['ci95'][0]:.3f} to {s['ci95'][1]:.3f}) |")
    bins = [int(b * 100) for b in f["bins"]]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    res = f["models"]["hlan_s0"]
    for m in METHODS:
        axes[0].plot(bins, res[m]["comprehensiveness_by_bin"], "o-", color=COLORS[m], label=m)
        axes[1].plot(bins, res[m]["sufficiency_by_bin"], "o-", color=COLORS[m], label=m)
    axes[0].set_title("HLAN: comprehensiveness (higher = more faithful)")
    axes[1].set_title("HLAN: sufficiency (lower = more faithful)")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(bins, [f"{b}%" for b in bins])
        ax.set_xlabel("tokens in rationale (% of document)")
        ax.set_ylabel("drop in label probability")
        ax.grid(alpha=0.3)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle(f"PubMed dental test years 2023-2024, {f['n_docs']} documents, gold-positive labels", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "faithfulness_bins_hlan.png", dpi=150)
    plt.close(fig)
    # model comparison bar chart
    fig, ax = plt.subplots(figsize=(8, 3.6))
    models = list(f["models"])
    w = 0.2
    for k, m in enumerate(METHODS):
        vals = [f["models"][n][m]["aopc_comprehensiveness"]["mean"] for n in models]
        err = [[v - f["models"][n][m]["aopc_comprehensiveness"]["ci95"][0] for n, v in zip(models, vals, strict=True)],
               [f["models"][n][m]["aopc_comprehensiveness"]["ci95"][1] - v for n, v in zip(models, vals, strict=True)]]
        ax.bar(np.arange(len(models)) + (k - 1.5) * w, vals, w, yerr=err, color=COLORS[m], label=m, capsize=2)
    ax.set_xticks(range(len(models)), [NAMES.get(n, n) for n in models])
    ax.set_ylabel("AOPC comprehensiveness")
    ax.legend(frameon=False, fontsize=9, ncol=4)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "faithfulness_models.png", dpi=150)
    plt.close(fig)
    return "\n".join(rows)


def synthetic_table() -> str:
    s = json.loads((R / "synthetic.json").read_text())["runs"]
    rows = ["| Model | Explainer | Comprehensiveness | Sufficiency | AUPRC (evidence tokens) | AUPRC (evidence sentence) | "
            "AUPRC (evidence sentence, notes with >=2 labels) |", "|---|---|---|---|---|---|---|"]
    for name, r in s.items():
        for m in METHODS:
            e = r["explanations"][m]
            rows.append(f"| {NAMES.get(name, name)} | {m} | {e['aopc_comprehensiveness']['mean']:.3f} | "
                        f"{e['aopc_sufficiency']['mean']:.3f} | {e['token_auprc']['mean']:.3f} | "
                        f"{e['sentence_evidence_auprc']['mean']:.3f} | "
                        f"{e['sentence_evidence_auprc_multilabel_notes']['mean']:.3f} |")
    return "\n".join(rows)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    md = ["# Results tables (generated by experiments/make_figures.py from results/*.json)", "",
          "## Coding performance, PubMed dental MeSH corpus (test 2023-2024)", "", perf_table(), "",
          "## ERASER faithfulness, PubMed test sample", "", faith_table_and_figure(), "",
          "## Synthetic notes with planted evidence", "", synthetic_table(), ""]
    (ROOT / "docs" / "results_tables.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
