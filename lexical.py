"""Train and evaluate a weighted TF-IDF reviewer-assistance baseline."""

import argparse
import json
import warnings
from collections import Counter

import joblib
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from source import fetch_sample


def fit_lexical(records):
    rows = sorted(records, key=lambda item: item.received)
    if len(rows) < 300:
        raise ValueError("need at least 300 records")
    boundary = rows[len(rows) * 6 // 10].received
    holdout = rows[len(rows) * 8 // 10].received
    train = [row for row in rows if row.received < boundary]
    test = [row for row in rows if row.received >= holdout]
    if min(len(train), len(test)) < 30 or boundary >= holdout:
        raise ValueError("insufficient distinct received dates")

    bundle = {}
    results = {}
    for field in ("product", "issue"):
        labels = [getattr(row, field) for row in train]
        actual = [getattr(row, field) for row in test]
        if len(set(labels)) < 2:
            raise ValueError(f"need at least two training labels for {field}")
        model = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=25000, sublinear_tf=True),
            LinearSVC(C=2, class_weight="balanced", random_state=42),
        )
        model.fit([r.narrative for r in train], labels)
        predictions = model.predict([r.narrative for r in test])
        # Balanced accuracy is the mean recall over classes actually present in holdout.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
            warnings.simplefilter("ignore", UndefinedMetricWarning)
            balanced = balanced_accuracy_score(actual, predictions)
        results[field] = {
            "accuracy": accuracy_score(actual, predictions),
            "balanced_accuracy": balanced,
            "majority_accuracy": actual.count(Counter(labels).most_common(1)[0][0]) / len(actual),
        }
        bundle[field] = model
    return bundle, {"holdout_start": holdout.isoformat(), "holdout_rows": len(test), **results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    models, report = fit_lexical(fetch_sample())
    joblib.dump(models, args.output)
    print(json.dumps(report, indent=2, allow_nan=False))
