"""Evaluation utilities shared by every model we compare."""
import statistics
import time

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score


def score(y_true, y_pred) -> dict:
    """Headline quality numbers: accuracy and macro-F1."""
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
    }


def per_category(y_true, y_pred) -> pd.DataFrame:
    """Precision, recall and F1 for each category, weakest first."""
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    rows = {k: v for k, v in report.items() if k not in ("accuracy", "macro avg", "weighted avg")}
    return pd.DataFrame(rows).T.sort_values("f1-score").round(3)


def latency_ms(predict_one, texts) -> dict:
    """Time one message at a time, the way real requests arrive."""
    times = []
    for text in texts:
        start = time.perf_counter()
        predict_one(text)
        times.append((time.perf_counter() - start) * 1000)
    times.sort()
    return {
        "median_ms": round(statistics.median(times), 3),
        "p95_ms": round(times[int(0.95 * (len(times) - 1))], 3),
    }