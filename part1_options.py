"""Which classifier? The same 5 folds of the training split for every option. The test split is not used.

uv run part1_options.py
"""
import json

import numpy as np
from joblib import Parallel, delayed
from scipy.sparse import csr_matrix, hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.naive_bayes import ComplementNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC

from newsroom import ROOT
from newsroom.archive import SURE
from newsroom.data import load_splits
from newsroom.topic_model import _classifier, _pieces, _words
from part1_topics import FOLDS

OURS = "logistic regression, words and pieces"


def svm() -> LinearSVC:
    return LinearSVC(C=1.0, class_weight="balanced")


def calibrated_svm() -> CalibratedClassifierCV:
    """An SVM gives scores and no probabilities. Calibration learns a curve from score to probability."""
    return CalibratedClassifierCV(svm(), method="sigmoid", cv=5)


def logistic_regression() -> LogisticRegression:
    return _classifier(10.0)


OPTIONS = {  # name: (make the classifier, use the character pieces too)
    "logistic regression, words": (logistic_regression, False),
    OURS: (logistic_regression, True),
    "linear SVM, words": (svm, False),
    "linear SVM, words and pieces": (svm, True),
    "calibrated SVM, words": (calibrated_svm, False),
    "calibrated SVM, words and pieces": (calibrated_svm, True),
    "naive Bayes, words": (lambda: ComplementNB(alpha=0.1), False),
    "nearest neighbours, words": (lambda: KNeighborsClassifier(n_neighbors=15), False),
}


def run_fold(texts: np.ndarray, topics: np.ndarray, train: np.ndarray, held_out: np.ndarray) -> dict:
    """Fit every option on four parts and score it on the fifth."""
    words, pieces = _words(), _pieces()
    word_train, word_test = words.fit_transform(texts[train]), words.transform(texts[held_out])
    both_train = csr_matrix(hstack([word_train, pieces.fit_transform(texts[train])]))
    both_test = csr_matrix(hstack([word_test, pieces.transform(texts[held_out])]))

    result = {}
    for name, (make, use_pieces) in OPTIONS.items():
        x_train, x_test = (both_train, both_test) if use_pieces else (word_train, word_test)
        model = make().fit(x_train, topics[train])
        answers = model.predict(x_test)
        result[name] = float(f1_score(topics[held_out], answers, average="macro"))
        if name == OURS:
            confidence = model.predict_proba(x_test).max(axis=1)
            result["sure"] = (confidence >= SURE).tolist()
            result["right"] = (answers == topics[held_out]).tolist()
    return result


def main() -> None:
    articles = load_splits()["train"]
    texts = np.array([article.text for article in articles], dtype=object)
    topics = np.array([article.topic for article in articles])
    folds = Parallel(n_jobs=5)(delayed(run_fold)(texts, topics, *split) for split in FOLDS.split(texts, topics))

    scores = {name: [fold[name] for fold in folds] for name in OPTIONS}
    sure = np.concatenate([fold["sure"] for fold in folds])
    right = np.concatenate([fold["right"] for fold in folds])
    result = {
        "macro_f1": {name: {"mean": float(np.mean(s)), "folds": s} for name, s in scores.items()},
        "confidence_of_our_model": {
            "threshold": SURE,
            "share_of_articles_above": float(sure.mean()),
            "right_when_above": float(right[sure].mean()),
            "right_when_below": float(right[~sure].mean()),
        },
    }
    (ROOT / "results" / "part1_options.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for name, row in sorted(result["macro_f1"].items(), key=lambda item: -item[1]["mean"]):
        print(f"{name:40} {row['mean']:.3f}")
    print(result["confidence_of_our_model"])


if __name__ == "__main__":
    main()
