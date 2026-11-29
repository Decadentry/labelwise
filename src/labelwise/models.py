"""Hierarchical attention models for multi-label text coding (PyTorch).

* ``HLAN``  - hierarchical *label-wise* attention: every label has its own word-level and
  sentence-level attention context vector (Dong et al., J Biomed Inform 2021).
* ``HAGRU`` - shared word attention, label-wise sentence attention (HA-GRU style).
* ``HAN``   - shared word and sentence attention, one document vector (Yang et al. 2016).

All three expose ``forward(x) -> logits`` and ``forward(x, return_attention=True)`` returning
word attention ``(B, L, S, W)`` and sentence attention ``(B, L, S)`` (for models with shared
attention the same weights are repeated over labels). Label-embedding (LE) initialisation is
applied with :meth:`HierarchicalCoder.init_label_embeddings`.
"""

from __future__ import annotations

import torch
from torch import nn


def _masked_softmax(scores: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    scores = scores.masked_fill(~mask, -1e9)
    w = torch.softmax(scores, dim=dim) * mask
    return w / w.sum(dim=dim, keepdim=True).clamp_min(1e-12)


class HierarchicalCoder(nn.Module):
    """Shared implementation; ``word_labelwise``/``sent_labelwise`` select the variant."""

    def __init__(
        self,
        vocab_size: int,
        n_labels: int,
        emb_dim: int = 100,
        hidden: int = 64,
        word_labelwise: bool = True,
        sent_labelwise: bool = True,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if word_labelwise and not sent_labelwise:
            raise ValueError("label-wise word attention requires label-wise sentence attention")
        self.n_labels = n_labels
        self.word_labelwise = word_labelwise
        self.sent_labelwise = sent_labelwise
        d = 2 * hidden
        self.dim = d
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.word_rnn = nn.GRU(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.word_proj = nn.Linear(d, d)
        self.sent_rnn = nn.GRU(d, hidden, batch_first=True, bidirectional=True)
        self.sent_proj = nn.Linear(d, d)
        nw = n_labels if word_labelwise else 1
        ns = n_labels if sent_labelwise else 1
        self.word_ctx = nn.Parameter(torch.randn(nw, d) * 0.1)
        self.sent_ctx = nn.Parameter(torch.randn(ns, d) * 0.1)
        if sent_labelwise:
            self.out_w = nn.Parameter(torch.randn(n_labels, d) * 0.1)
            self.out_b = nn.Parameter(torch.zeros(n_labels))
        else:
            self.out = nn.Linear(d, n_labels)
        self.drop = nn.Dropout(dropout)

    # ------------------------------------------------------------------ LE init
    @torch.no_grad()
    def init_label_embeddings(self, label_emb: torch.Tensor) -> None:
        """Initialise label-wise context vectors and output weights with label embeddings.

        ``label_emb`` has shape ``(n_labels, dim)``; rows are L2-normalised and scaled to the
        norm of the current random initialisation, as only directions carry co-occurrence
        information.
        """
        if label_emb.shape != (self.n_labels, self.dim):
            raise ValueError(f"label_emb must have shape ({self.n_labels}, {self.dim})")
        e = label_emb / label_emb.norm(dim=1, keepdim=True).clamp_min(1e-12)
        if self.word_labelwise:
            self.word_ctx.copy_(e * self.word_ctx.norm(dim=1, keepdim=True).mean())
        if self.sent_labelwise:
            self.sent_ctx.copy_(e * self.sent_ctx.norm(dim=1, keepdim=True).mean())
            self.out_w.copy_(e * self.out_w.norm(dim=1, keepdim=True).mean())
        else:
            self.out.weight.copy_(e * self.out.weight.norm(dim=1, keepdim=True).mean())

    # ------------------------------------------------------------------ forward
    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.emb(x)

    def forward_from_embeddings(self, e: torch.Tensor, x: torch.Tensor, return_attention: bool = False):
        b, s, w = x.shape
        word_mask = x > 0  # (B,S,W)
        sent_mask = word_mask.any(-1)  # (B,S)
        h, _ = self.word_rnn(self.drop(e).view(b * s, w, -1))
        h = h.view(b, s, w, self.dim)
        u = torch.tanh(self.word_proj(h))  # (B,S,W,d)
        scores = torch.einsum("bswd,ld->blsw", u, self.word_ctx)  # (B,Lw,S,W)
        a_w = _masked_softmax(scores, word_mask.unsqueeze(1), dim=-1)
        sent_vec = torch.einsum("blsw,bswd->blsd", a_w, h)  # (B,Lw,S,d)
        lw = sent_vec.shape[1]
        g, _ = self.sent_rnn(self.drop(sent_vec).reshape(b * lw, s, self.dim))
        g = g.view(b, lw, s, self.dim)
        v = torch.tanh(self.sent_proj(g))
        if self.word_labelwise:
            s_scores = torch.einsum("blsd,ld->bls", v, self.sent_ctx)
        else:
            s_scores = torch.einsum("bsd,ld->bls", v[:, 0], self.sent_ctx)
            g = g.expand(b, self.sent_ctx.shape[0], s, self.dim)
        a_s = _masked_softmax(s_scores, sent_mask.unsqueeze(1), dim=-1)  # (B,Ls,S)
        doc = torch.einsum("bls,blsd->bld", a_s, g)  # (B,Ls,d)
        doc = self.drop(doc)
        if self.sent_labelwise:
            logits = (doc * self.out_w).sum(-1) + self.out_b
        else:
            logits = self.out(doc[:, 0])
        if not return_attention:
            return logits
        L = self.n_labels
        a_w_full = a_w.expand(b, L, s, w) if a_w.shape[1] == 1 else a_w
        a_s_full = a_s.expand(b, L, s) if a_s.shape[1] == 1 else a_s
        return logits, a_w_full, a_s_full

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        return self.forward_from_embeddings(self.embed(x), x, return_attention)


def HLAN(vocab_size: int, n_labels: int, **kw) -> HierarchicalCoder:
    """Hierarchical label-wise attention network."""
    return HierarchicalCoder(vocab_size, n_labels, word_labelwise=True, sent_labelwise=True, **kw)


def HAGRU(vocab_size: int, n_labels: int, **kw) -> HierarchicalCoder:
    """Shared word attention, label-wise sentence attention."""
    return HierarchicalCoder(vocab_size, n_labels, word_labelwise=False, sent_labelwise=True, **kw)


def HAN(vocab_size: int, n_labels: int, **kw) -> HierarchicalCoder:
    """Hierarchical attention network with shared attention."""
    return HierarchicalCoder(vocab_size, n_labels, word_labelwise=False, sent_labelwise=False, **kw)


MODELS = {"hlan": HLAN, "hagru": HAGRU, "han": HAN}
