"""Candidate machine-learning pipelines."""
from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

SEED = 42


def features() -> FeatureUnion:
    # Word n-grams capture phrases; character n-grams cope with typos and hashtags.
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)),
    ])


def candidates() -> dict[str, Pipeline]:
    models = {}
    for c in (0.5, 1.0, 3.0):
        models[f"LogisticRegression C={c}"] = LogisticRegression(C=c, class_weight="balanced", max_iter=3000)
    for c in (0.1, 0.3, 1.0):
        models[f"LinearSVC C={c}"] = LinearSVC(C=c, class_weight="balanced", random_state=SEED)
    models["ComplementNB"] = ComplementNB()
    return {name: Pipeline([("features", features()), ("classifier", m)]) for name, m in models.items()}
