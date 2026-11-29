# Changelog

## 1.0.0 - 2026-11-29
First public release.
- HLAN (label-wise word and sentence attention), HA-GRU-style and HAN models in PyTorch; label-embedding
  initialisation via skip-gram with negative sampling over label sets.
- Explainers: attention, gradient x input, leave-one-out occlusion, random; ERASER comprehensiveness,
  sufficiency and AOPC with token deletion; plausibility (token AUPRC) against known evidence.
- Synthetic dental notes with planted evidence and negated distractors; PubMed dental MeSH corpus builder.
- CLI (`demo`, `download`, `train`, `explain`); experiments, results JSON, figures and technical note.
