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
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, sublinear_tf=True)


def _classifier(C: float) -> LogisticRegression:
    # scikit-learn 1.10 deprecated C. The new parameter is alpha = 1 / C.
    return LogisticRegression(alpha=1 / C, class_weight="balanced", max_iter=1000)


def build_baseline(C: float) -> Pipeline:
    return Pipeline([("features", _words()), ("classifier", _classifier(C))])


def build_improved(C: float) -> Pipeline:
    features = FeatureUnion([("words", _words()), ("pieces", _pieces())])
    return Pipeline([("features", features), ("classifier", _classifier(C))])


@lru_cache(maxsize=1)
def load_model() -> Pipeline:
    if not MODEL_PATH.exists():
        raise FileNotFoundError("No saved classifier. Run `uv run part1_topics.py` first.")
    return joblib.load(MODEL_PATH)


def classify_many(texts: list[str]) -> list[dict]:
    model = load_model()
    return [
        {"topic": str(model.classes_[row.argmax()]), "confidence": float(row.max())}
        for row in model.predict_proba(texts)
    ]


def classify_topic(text: str) -> dict:
    """Return {"topic": ..., "confidence": ...} for one text."""
    return classify_many([text])[0]
