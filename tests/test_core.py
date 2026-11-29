import json

import numpy as np
import pytest
import torch

from labelwise import (
    HAGRU,
    HAN,
    HLAN,
    TrainConfig,
    delete_tokens,
    explain,
    faithfulness,
    plausibility,
    predict,
    train_model,
)
from labelwise.cli import main
from labelwise.faithfulness import _topk_mask, summarise
from labelwise.label_embedding import cooccurrence_pairs, train_label_embeddings
from labelwise.metrics import evaluate, per_label, precision_at_k
from labelwise.pubmed import label_query, parse_efetch
from labelwise.synthetic import SYN_LABELS, evidence_mask, evidence_sentence_mask, generate
from labelwise.text import Vocab, encode, multi_hot, split_sentences, to_hierarchy, tokenize


# ----------------------------------------------------------------- text
def test_tokenize_and_sentences():
    assert tokenize("Peri-implant pockets of 6 mm.") == ["peri-implant", "pockets", "of", "6", "mm"]
    assert split_sentences("First one. Second one! 3 teeth.") == ["First one.", "Second one!", "3 teeth."]
    assert split_sentences("Values e.g. high") == ["Values e.g. high"]
    assert to_hierarchy("   ") == []


def test_vocab_encode_truncation():
    docs = [[["a", "b", "b"], ["c"]], [["b"] * 10]]
    v = Vocab.build(docs, min_freq=1)
    assert v.itos[:2] == ["<pad>", "<unk>"] and v.itos[2] == "b"
    x = encode(docs + [[["zzz"]]], v, max_sents=1, max_words=4)
    assert x.shape == (3, 1, 4)
    assert (x[1, 0] == v.index("b")).all()
    assert x[2, 0, 0] == 1  # unknown
    assert x[0, 0, 3] == 0  # padding


def test_multi_hot_ignores_unknown():
    y = multi_hot([["a"], ["b", "x"], []], ["a", "b"])
    assert y.tolist() == [[1, 0], [0, 1], [0, 0]]


# ----------------------------------------------------------------- models
@pytest.mark.parametrize("ctor", [HLAN, HAGRU, HAN])
def test_model_shapes_and_attention_normalised(ctor):
    torch.manual_seed(0)
    m = ctor(30, 4, emb_dim=8, hidden=6)
    x = torch.randint(1, 30, (3, 5, 7))
    x[0, 3:] = 0
    x[1, :, 4:] = 0
    logits, aw, a_s = m(x, return_attention=True)
    assert logits.shape == (3, 4) and aw.shape == (3, 4, 5, 7) and a_s.shape == (3, 4, 5)
    assert torch.allclose(a_s.sum(-1), torch.ones(3, 4), atol=1e-5)
    assert torch.allclose(aw[1].sum(-1), torch.ones(4, 5), atol=1e-5)
    assert aw[1, :, :, 4:].abs().max() == 0  # padded words get no attention
    assert a_s[0, :, 3:].abs().max() == 0  # padded sentences get no attention


def test_labelwise_attention_differs_only_for_hlan():
    torch.manual_seed(0)
    x = torch.randint(1, 30, (2, 4, 6))
    for ctor, differs in [(HLAN, True), (HAN, False)]:
        _, aw, _ = ctor(30, 3, emb_dim=8, hidden=6)(x, return_attention=True)
        assert (not torch.allclose(aw[:, 0], aw[:, 1])) == differs


def test_invalid_variant():
    from labelwise.models import HierarchicalCoder

    with pytest.raises(ValueError):
        HierarchicalCoder(10, 2, word_labelwise=True, sent_labelwise=False)


def test_padding_invariance():
    torch.manual_seed(0)
    m = HLAN(30, 3, emb_dim=8, hidden=6).eval()
    x = torch.zeros(1, 6, 9, dtype=torch.long)
    x[0, :2, :5] = torch.randint(1, 30, (2, 5))
    small = x[:, :2, :5].clone()
    # GRUs are bidirectional, so trailing pad changes the backward pass slightly; attention masks keep it small
    assert torch.allclose(torch.sigmoid(m(x)), torch.sigmoid(m(small)), atol=0.15)


def test_label_embedding_init():
    m = HLAN(20, 3, emb_dim=8, hidden=4)
    e = torch.randn(3, 8)
    m.init_label_embeddings(e)
    cos = torch.nn.functional.cosine_similarity(m.word_ctx, e, dim=1)
    assert torch.allclose(cos, torch.ones(3), atol=1e-5)
    assert torch.allclose(torch.nn.functional.cosine_similarity(m.out_w, e, dim=1), torch.ones(3), atol=1e-5)
    with pytest.raises(ValueError):
        m.init_label_embeddings(torch.randn(2, 8))
    h = HAN(20, 3, emb_dim=8, hidden=4)
    h.init_label_embeddings(e)
    assert torch.allclose(torch.nn.functional.cosine_similarity(h.out.weight, e, dim=1), torch.ones(3), atol=1e-5)


def test_sgns_label_embeddings_capture_cooccurrence():
    rng = np.random.default_rng(0)
    y = np.zeros((400, 4), dtype=np.float32)
    for i in range(400):
        if rng.random() < 0.5:
            y[i, [0, 1]] = 1  # 0 and 1 always together
        else:
            y[i, rng.choice([2, 3])] = 1
            if rng.random() < 0.3:
                y[i, [2, 3]] = 1
    assert len(cooccurrence_pairs(y[:1])) in (0, 2)
    c, o = train_label_embeddings(y, dim=8, epochs=20, seed=0, return_context=True)
    s = c @ o.T
    assert s[0, 1] > s[0, 2] and s[0, 1] > s[0, 3] and s[2, 3] > s[2, 0]
    assert train_label_embeddings(np.eye(3, dtype=np.float32), dim=4).shape == (3, 4)


# ----------------------------------------------------------------- metrics
def test_metrics_known_values():
    y = np.array([[1, 0], [0, 1], [1, 1], [0, 0]], dtype=float)
    p = np.array([[0.9, 0.1], [0.2, 0.8], [0.7, 0.4], [0.1, 0.3]])
    m = evaluate(y, p)
    # tp=3 (0,0)(1,1)(2,0) fn=1 (2,1) fp=0 -> micro F1 = 6/7
    assert m["micro_f1"] == pytest.approx(6 / 7)
    assert m["micro_auc"] == pytest.approx(1.0)
    assert m["p_at_1"] == pytest.approx(3 / 4)
    assert precision_at_k(y, p, 2) == pytest.approx((1 + 1 + 2 + 0) / 8)
    rows = per_label(y, p, ["a", "b"])
    assert rows[0]["f1"] == 1.0 and rows[1]["support"] == 2


def test_metrics_degenerate():
    y = np.zeros((3, 2))
    m = evaluate(y, np.full((3, 2), 0.2))
    assert np.isnan(m["micro_auc"]) and m["n_labels_macro_auc"] == 0 and m["macro_f1"] == 0.0


# ----------------------------------------------------------------- deletion + faithfulness
def test_delete_tokens_compacts():
    doc = np.array([[3, 4, 5, 0], [6, 0, 0, 0], [7, 8, 0, 0]])
    rm = np.zeros_like(doc, dtype=bool)
    rm[0, 1] = True
    rm[1, 0] = True
    out = delete_tokens(doc, rm)
    assert out.tolist() == [[3, 5, 0, 0], [7, 8, 0, 0], [0, 0, 0, 0]]
    assert (delete_tokens(doc, np.zeros_like(rm)) == doc).all()


def test_topk_mask_counts():
    s = np.array([[0.1, 0.9, -np.inf], [0.5, 0.2, -np.inf]])
    m = _topk_mask(s, 0.5)
    assert m.sum() == 2 and m[0, 1] and m[1, 0]
    assert _topk_mask(s, 0.01).sum() == 1  # at least one token


class _BagModel(torch.nn.Module):
    """Probability rises with the count of token 5 (a transparent model for metric checks)."""

    n_labels = 1

    def forward(self, x):
        return ((x == 5).sum((1, 2)).float() * 2.0 - 2.0).unsqueeze(1)


def test_faithfulness_with_transparent_model():
    doc = np.array([[5, 2, 3, 5], [4, 6, 7, 8]])
    good = np.where(doc == 5, 1.0, 0.0)
    bad = np.where(doc == 5, 0.0, 1.0)
    fg = faithfulness(_BagModel(), doc, 0, good)
    fb = faithfulness(_BagModel(), doc, 0, bad)
    assert fg["aopc_comprehensiveness"] > fb["aopc_comprehensiveness"]
    assert fg["aopc_sufficiency"] < fb["aopc_sufficiency"]
    assert len(fg["comprehensiveness"]) == 5
    # removing both 5s at the 50% bin drops the logit from 2 to -2
    p = 1 / (1 + np.exp(-2.0))
    assert fg["comprehensiveness"][-1] == pytest.approx(p - 1 / (1 + np.exp(2.0)))


def test_plausibility():
    s = np.array([[0.9, 0.1, -np.inf], [0.8, 0.2, -np.inf]])
    ev = np.array([[True, False, False], [True, False, False]])
    r = plausibility(s, ev)
    assert r["auprc"] == pytest.approx(1.0) and r["precision_at_evidence"] == 1.0 and r["n_evidence"] == 2
    assert np.isnan(plausibility(s, np.zeros_like(ev))["auprc"])


def test_summarise():
    rows = [{"aopc_comprehensiveness": v, "aopc_sufficiency": 0.0} for v in (0.1, 0.2, 0.3)]
    s = summarise(rows)
    assert s["n_pairs"] == 3 and s["aopc_comprehensiveness"]["mean"] == pytest.approx(0.2)
    assert s["aopc_comprehensiveness"]["ci95"][0] < 0.2 < s["aopc_comprehensiveness"]["ci95"][1]


# ----------------------------------------------------------------- synthetic + end-to-end
def test_synthetic_generator():
    notes = generate(50, seed=1)
    assert notes[0].sentences == generate(50, seed=1)[0].sentences  # deterministic
    for n in notes:
        assert set(n.labels) <= set(SYN_LABELS)
        for lab in n.labels:
            m = evidence_mask(n, lab, 16, 24)
            assert m.sum() >= 1
            ms = evidence_sentence_mask(n, lab, 16, 24)
            assert (ms | ~m).all() and ms.sum() > m.sum()  # sentence mask contains the evidence tokens
            assert len(n.evidence[lab]) == len(n.sentences)


@pytest.fixture(scope="module")
def tiny():
    tr, va, te = generate(600, seed=1), generate(80, seed=2), generate(60, seed=3)
    v = Vocab.build([n.sentences for n in tr], min_freq=1)

    def enc(ns):
        return encode([n.sentences for n in ns], v, 16, 24), multi_hot([n.labels for n in ns], SYN_LABELS)

    (xtr, ytr), (xva, yva), (xte, yte) = enc(tr), enc(va), enc(te)
    cfg = TrainConfig(max_epochs=4, hidden=32, emb_dim=50, lr=5e-3, seed=0, label_embedding_init=True)
    m, h = train_model(xtr, ytr, xva, yva, len(v), cfg)
    return m, h, xte, yte, te


def test_training_learns_synthetic(tiny):
    m, h, xte, yte, _ = tiny
    assert evaluate(yte, predict(m, xte))["micro_auc"] > 0.85
    assert h["epochs"] and h["config"]["label_embedding_init"]


def test_explainers_beat_random(tiny):
    m, _, xte, yte, te = tiny
    rng = np.random.default_rng(0)
    res = {k: [] for k in ("attention", "grad_input", "occlusion", "random")}
    for i in range(12):
        for lab in np.flatnonzero(yte[i]):
            for meth in res:
                s = explain(m, xte[i], int(lab), meth, rng)
                assert s.shape == xte[i].shape and np.isneginf(s[xte[i] == 0]).all()
                res[meth].append(faithfulness(m, xte[i], int(lab), s)["aopc_comprehensiveness"])
    for meth in ("attention", "grad_input", "occlusion"):
        assert np.mean(res[meth]) > np.mean(res["random"])
    with pytest.raises(ValueError):
        explain(m, xte[0], 0, "nope")


def test_train_rejects_unknown_model():
    with pytest.raises(ValueError):
        train_model(np.zeros((2, 1, 1), dtype=np.int64), np.zeros((2, 1), dtype=np.float32),
                    np.zeros((2, 1, 1), dtype=np.int64), np.zeros((2, 1), dtype=np.float32), 3, TrainConfig(model="x"))


# ----------------------------------------------------------------- pubmed parsing (offline)
def test_parse_efetch_and_query():
    xml = b"""<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>1</PMID><Article>
    <ArticleTitle>Caries <i>risk</i></ArticleTitle><Abstract><AbstractText Label="A">One.</AbstractText>
    <AbstractText>Two.</AbstractText></Abstract></Article></MedlineCitation></PubmedArticle></PubmedArticleSet>"""
    r = parse_efetch(xml)
    assert r == [{"pmid": "1", "title": "Caries risk", "abstract": "One. Two."}]
    assert label_query("Dental Caries", 2020) == '"Dental Caries"[majr] AND hasabstract AND english[la] AND 2020[dp]'


# ----------------------------------------------------------------- CLI
def test_cli_demo(capsys):
    assert main(["demo", "--n-train", "150", "--epochs", "1"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert "faithfulness" in out["example"] and "not a medical device" in out["note"]


def test_cli_explain_errors(tmp_path, capsys):
    assert main(["explain", "--checkpoint", str(tmp_path / "none.pt"), "--label", "x", "--text", "a"]) == 2
    with pytest.raises(SystemExit):
        main(["demo", "--method", "bogus"])


def test_cli_train_explain_roundtrip(tmp_path, capsys):
    recs = []
    rng = np.random.default_rng(0)
    for i, n in enumerate(generate(120, seed=4)):
        recs.append({"pmid": str(i), "year": 2020 if i < 90 else 2021, "title": "Note.",
                     "abstract": ". ".join(" ".join(s).capitalize() for s in n.sentences) + ".",
                     "labels": ["periodontitis"] if "periodontitis" in n.labels else ["dental_caries"]})
    data = tmp_path / "c.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in recs))
    ck = tmp_path / "m.pt"
    assert main(["train", "--data", str(data), "--out", str(ck), "--train-until", "2020", "--epochs", "1"]) == 0
    capsys.readouterr()
    assert main(["explain", "--checkpoint", str(ck), "--label", "periodontitis", "--text",
                 "Charting showed probing depths of 7 mm. Review booked."]) == 0
    out = json.loads(capsys.readouterr().out)
    assert 0 <= out["probability"] <= 1 and out["top_tokens"]
    assert main(["explain", "--checkpoint", str(ck), "--label", "nope", "--text", "x"]) == 2
    assert main(["explain", "--checkpoint", str(ck), "--label", "periodontitis", "--text", "  "]) == 2
    assert main(["train", "--data", str(data), "--out", str(ck), "--train-until", "2030"]) == 2
    assert main(["explain", "--checkpoint", str(ck), "--label", "periodontitis", "--text-file", str(tmp_path / "no.txt")]) == 2
    _ = rng


def test_input_validation():
    torch.manual_seed(0)
    m = HLAN(20, 2, emb_dim=8, hidden=4)
    doc = np.zeros((2, 3), dtype=np.int64)
    with pytest.raises(ValueError):
        explain(m, doc, 0, "attention")  # no tokens
    doc[0, :2] = [3, 4]
    for bad in (-1, 2):
        with pytest.raises(ValueError):
            explain(m, doc, bad, "attention")
    with pytest.raises(ValueError):
        faithfulness(m, np.zeros((2, 3), dtype=np.int64), 0, np.zeros((2, 3)))
    # integer masks are treated as booleans
    assert delete_tokens(doc, np.array([[1, 0, 0], [0, 0, 0]])).tolist() == [[4, 0, 0], [0, 0, 0]]
    with pytest.raises(ValueError):
        delete_tokens(doc, np.zeros((1, 3), dtype=bool))
    assert precision_at_k(np.ones((2, 1)), np.ones((2, 1)), 3) == 1.0


def test_cli_file_errors(tmp_path):
    assert main(["train", "--data", str(tmp_path / "nope.jsonl"), "--out", str(tmp_path / "m.pt")]) == 2
    bad = tmp_path / "bad.pt"
    bad.write_bytes(b"not a checkpoint")
    assert main(["explain", "--checkpoint", str(bad), "--label", "x", "--text", "a"]) == 2
    assert main(["explain", "--checkpoint", str(bad), "--label", "x", "--text", "a", "--k", "0"]) == 2
