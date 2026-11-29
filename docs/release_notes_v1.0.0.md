labelwise v1.0.0 - first public release.

Independent PyTorch implementation of hierarchical label-wise attention networks (HLAN) and label-embedding initialisation (Dong et al., J Biomed Inform 2021, doi:10.1016/j.jbi.2021.103728), with HA-GRU-style and HAN variants, four token-importance methods per label, ERASER comprehensiveness/sufficiency (AOPC) with token deletion, synthetic dental notes with planted evidence, and a re-buildable PubMed dental MeSH benchmark.

Highlights (results/*.json):
- PubMed dental test years 2023-2024: HLAN micro-F1 0.905 (3 seeds), HLAN + LE 0.913, HAN 0.921, HA-GRU 0.920, TF-IDF 0.809.
- Faithfulness (60 test documents): deleting the top tokens of HLAN's attention lowered the label probability by 0.748 on average (random 0.052).
- Synthetic notes: HLAN attention located each label's evidence sentence with AUPRC 0.897 (HAN shared attention 0.223).

28 unit tests, CI on Python 3.10-3.12. Technical note attached. Research and education use only; not a medical device.
