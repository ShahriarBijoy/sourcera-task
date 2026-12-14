"""The topic classifier, and classify_topic(), the function the agent's search uses."""
from functools import lru_cache

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from newsroom import ROOT

MODEL_PATH = ROOT / "models" / "topic_model.joblib"


def _words() -> TfidfVectorizer:
    return TfidfVectorizer(min_df=2, sublinear_tf=True)


def _pieces() -> TfidfVectorizer:
    # German glues words together. Pieces let "Abgasskandal" and "VW-Skandal" share "skandal".
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, sublinear_tf=True)


def _classifier(C: float) -> LogisticRegression:
    # "balanced" gives small topics the same weight in training as big ones.
    # C says how far the model may follow the training data. scikit-learn 1.10 renamed it: alpha = 1 / C.
    return LogisticRegression(alpha=1 / C, class_weight="balanced", max_iter=1000)


def build_baseline(C: float) -> Pipeline:
    """TF-IDF on words, then logistic regression."""
    return Pipeline([("features", _words()), ("classifier", _classifier(C))])


def build_improved(C: float) -> Pipeline:
    """The same model with character pieces next to the words."""
    features = FeatureUnion([("words", _words()), ("pieces", _pieces())])
    return Pipeline([("features", features), ("classifier", _classifier(C))])


@lru_cache(maxsize=1)
def load_model() -> Pipeline:
    if not MODEL_PATH.exists():
        raise FileNotFoundError("No saved classifier. Run `uv run part1_topics.py` first.")
    # joblib can run code from a file it loads. This file is only ever written by part1_topics.py.
    return joblib.load(MODEL_PATH)


def classify_many(texts: list[str]) -> list[dict]:
    """Topic and probability for each text."""
    model = load_model()
    return [
        {"topic": str(model.classes_[row.argmax()]), "confidence": float(row.max())}
        for row in model.predict_proba(texts)
    ]


def classify_topic(text: str) -> dict:
    """Return {"topic": ..., "confidence": ...} for one text."""
    return classify_many([text])[0]
