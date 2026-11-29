"""Non-neural reference: TF-IDF (uni+bigrams) + one-vs-rest logistic regression."""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier


class TfidfLogReg:
    def __init__(self, C: float = 4.0, seed: int = 0) -> None:
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=100000)
        self.clf = OneVsRestClassifier(LogisticRegression(C=C, max_iter=2000, random_state=seed))

    def fit(self, texts: list[str], y: np.ndarray) -> TfidfLogReg:
        self.clf.fit(self.vec.fit_transform(texts), y)
        return self

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return self.clf.predict_proba(self.vec.transform(texts))
