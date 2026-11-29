# Simulated review of technical_note.pdf (v1.0.0), review v0

Panel: 3 reviewers + area chair (PaperOrchestra rubric, benign expert persona). JSON: scratchpad `rev/` (r1-r3, meta, review.json).

| | R1 (method) | R2 (evidence) | R3 (clarity/positioning) | Aggregate |
|---|---|---|---|---|
| Overall (1-10) | 6 | 5 | 6 | **6** |
| Soundness / Presentation / Contribution (1-4) | 3/3/2 | 2/3/2 | 3/3/2 | 3/3/2 |
| Originality / Quality / Clarity / Significance (1-4) | 2/3/3/2 | 2/2/3/2 | 2/3/3/2 | 2/3/3/2 |
| Confidence (1-5) | 4 | 4 | 3 | 4 |
| Decision | Accept | Accept | Accept | Accept |

## Reviewer 1 (method soundness)
Strengths: nearly complete method spec; random + alternative explainer references with CIs; honest negative results and confounds.
Weaknesses: no parity check or deviation list vs. original HLAN TensorFlow code; "28 unit tests" content unstated; token deletion creates out-of-distribution inputs and negative sufficiency (probability rises when only top tokens kept) is not interpreted; cross-model attention AOPC comparison conflates explainer and model (starting probability given only for HLAN); HLAN seed and 60-document selection for Table 2 unstated.

## Reviewer 2 (experimental evidence)
Strengths: temporal split with consistent counts; per-seed LE deltas; synthetic test isolates label specificity (HAN 0.223 vs random 0.206).
Weaknesses: HAN/HA-GRU single seed and epoch-capped vs. 3-seed early-stopped HLAN (cheap to rerun on CPU); faithfulness on only 65 pairs; headline synthetic AUPRC 0.897 is mostly sentence localisation, qualified only in Limitations (key phrase 0.14-0.40); TF-IDF threshold explanation untested; synthetic per-explainer numbers given only as a range; AUPRC pooling (per label vs pooled) unstated.

## Reviewer 3 (clarity and positioning)
Strengths: good positioning in the attention-as-explanation debate; non-endorsement and not-a-medical-device statements; readable Figure 1.
Weaknesses: software DOI "assigned at release" and no commit/version hash; no URL or citation for original TensorFlow code; "answered qualitatively" lacks pointer into [1]; MIMIC-III 91.9%/64.1% should state HLAN vs HLAN+LE and the table; ref [10] year likely 2017 (TNNLS vol. 28); Figure 1 legend "grad_input" vs. text "gradient x input"; title long, breaks awkwardly.

## Area chair
Careful, calibrated software note; acceptable as a Zenodo technical note (Overall 6). Main gaps: unverified re-implementation, unequal baseline training, missing protocol details for Table 2, and incomplete release metadata. All fixable cheaply.

Top questions: (1) How were the 60 documents and the HLAN seed chosen? (2) What do the unit tests verify, and what deviates from the original HLAN? (3) Why is sufficiency negative?
