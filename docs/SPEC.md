# labelwise - specification (S1)

Source paper: Dong H, Suárez-Paniagua V, Whiteley W, Wu H. Explainable automated coding of clinical notes using
hierarchical label-wise attention networks and label embedding initialisation. J Biomed Inform 2021;116:103728.
doi:10.1016/j.jbi.2021.103728.

Problem: multi-label coding of free text with an explanation per label. HLAN gives every label its own word- and
sentence-level attention; label-embedding (LE) initialisation injects label co-occurrence into the label-wise layers.

What labelwise adds (the "edges"):
1. Independent, tested PyTorch implementation of HLAN, HA-GRU-style and HAN variants + LE initialisation (SGNS over label sets), CPU-trainable.
2. Quantitative faithfulness of label-wise explanations (ERASER comprehensiveness / sufficiency, AOPC over 1-50% bins),
   comparing attention with gradient x input, leave-one-out occlusion and random.
3. Plausibility with ground truth: synthetic dental notes with planted, label-specific evidence and negated distractors.
4. Public, re-buildable benchmark: PubMed dental abstracts labelled by 16 MeSH major topics (download script; not
   redistributed), temporal split train 2015-2021 / val 2022 / test 2023-2024.
5. CLI (demo / download / train / explain), CI on Python 3.10-3.12.

Not done: MIMIC-III (credentialed access) - results are therefore not comparable in absolute terms with the paper.

Acceptance: tests + ruff pass; every number in README/tech note comes from results/*.json; README states
"research and education use only".
Repo: labelwise. One line: "Hierarchical label-wise attention (HLAN) for explainable multi-label coding, with label-embedding
initialisation and ERASER faithfulness tests". Topics: explainable-ai, clinical-coding, attention, multi-label-classification,
faithfulness, dental-ai, oral-health, pytorch, nlp, medical-informatics.
