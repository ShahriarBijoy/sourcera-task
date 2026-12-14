"""Part 1: choose the classifier on the training split, then open the test split once."""
import json
import time

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from newsroom import ROOT
from newsroom.data import load_splits
from newsroom.metrics import accuracy, bootstrap_interval, macro_f1, smallest_within_one_se
from newsroom.topic_model import MODEL_PATH, build_baseline, build_improved

FOLDS = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def cross_validate(model, texts, topics) -> list[float]:
    """Macro-F1 on five folds of the training split. The vectorizer is refitted in every fold."""
    start = time.perf_counter()
    scores = cross_val_score(model, texts, topics, cv=FOLDS, scoring="f1_macro", n_jobs=5)
    print(f"  {np.mean(scores):.4f}  ({time.perf_counter() - start:.0f} s)", flush=True)
    return [float(score) for score in scores]


def report(truth, predicted) -> dict:
    return {
        "macro_f1": macro_f1(truth, predicted),
        "macro_f1_95": bootstrap_interval(macro_f1, truth, predicted),
        "accuracy": accuracy(truth, predicted),
        "accuracy_95": bootstrap_interval(accuracy, truth, predicted),
    }


def main() -> None:
    splits = load_splits()
    texts = [article.text for article in splits["train"]]
    topics = [article.topic for article in splits["train"]]

    print("Choosing C for the baseline, training split only")
    scores = {}
    for c in (1.0, 10.0, 100.0):
        print(f"C = {c:g}", flush=True)
        scores[c] = cross_validate(build_baseline(c), texts, topics)
    chosen_c = smallest_within_one_se(scores)

    print(f"Words and pieces, C = {chosen_c:g}", flush=True)
    improved_scores = cross_validate(build_improved(chosen_c), texts, topics)

    print("Linear SVM on words, for comparison", flush=True)
    svm = Pipeline([
        ("features", TfidfVectorizer(min_df=2, sublinear_tf=True)),
        ("classifier", LinearSVC(C=1.0, class_weight="balanced")),
    ])
    svm_scores = cross_validate(svm, texts, topics)

    # Every choice is made here, before the test split is used.
    use_improved = np.mean(improved_scores) > np.mean(scores[chosen_c])

    print("Opening the test split", flush=True)
    baseline = build_baseline(chosen_c).fit(texts, topics)
    improved = build_improved(chosen_c).fit(texts, topics)
    test_texts = [article.text for article in splits["test"]]
    truth = [article.topic for article in splits["test"]]
    baseline_answers = baseline.predict(test_texts)
    improved_answers = improved.predict(test_texts)
    biggest = max(set(topics), key=topics.count)

    final_model, final_answers = (improved, improved_answers) if use_improved else (baseline, baseline_answers)
    names = sorted(set(topics))
    precision, recall, f1, support = precision_recall_fscore_support(truth, final_answers, labels=names)

    results = {
        "cross_validation": {
            "baseline_by_C": {f"{c:g}": {"mean": float(np.mean(s)), "folds": s} for c, s in scores.items()},
            "chosen_C": chosen_c,
            "improved": {"mean": float(np.mean(improved_scores)), "folds": improved_scores},
            "linear_svm_words": {"mean": float(np.mean(svm_scores)), "folds": svm_scores},
        },
        "test": {
            "articles": len(truth),
            "always_biggest_topic": {"topic": biggest, **report(truth, [biggest] * len(truth))},
            "baseline": report(truth, baseline_answers),
            "improved": report(truth, improved_answers),
            "improved_minus_baseline": {
                "macro_f1": macro_f1(truth, improved_answers) - macro_f1(truth, baseline_answers),
                "macro_f1_95": bootstrap_interval(macro_f1, truth, improved_answers, baseline_answers),
                "accuracy": accuracy(truth, improved_answers) - accuracy(truth, baseline_answers),
                "accuracy_95": bootstrap_interval(accuracy, truth, improved_answers, baseline_answers),
            },
        },
        "saved_model": "improved" if use_improved else "baseline",
        "per_topic": {
            name: {"precision": float(p), "recall": float(r), "f1": float(f), "articles": int(n)}
            for name, p, r, f, n in zip(names, precision, recall, f1, support)
        },
        "confusion": {"order": names, "rows_are_truth": confusion_matrix(truth, final_answers, labels=names).tolist()},
    }

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(final_model, MODEL_PATH)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "part1.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results["test"], indent=2, ensure_ascii=False))
    for name, row in results["per_topic"].items():
        print(f"{name:15} P {row['precision']:.3f}  R {row['recall']:.3f}  F1 {row['f1']:.3f}  n {row['articles']}")


if __name__ == "__main__":
    main()
