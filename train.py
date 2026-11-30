"""Train, evaluate and report:  python train.py"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from src import insights
from src.data import LABELS, load_raw, modelling_frame, unique_tweets
from src.lexicon import vader_label
from src.model import SEED, candidates

ROOT = Path(__file__).resolve().parent


def scores(truth, predicted) -> dict:
    return {"accuracy": accuracy_score(truth, predicted),
            "macro_f1": f1_score(truth, predicted, average="macro")}


def main() -> None:
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    raw = load_raw()
    data = modelling_frame(raw)
    train, test = train_test_split(data, test_size=0.2, stratify=data.airline_sentiment, random_state=SEED)
    y_train, y_test = train.airline_sentiment, test.airline_sentiment

    # Model selection uses the training set only.
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv = {}
    for name, model in candidates().items():
        result = cross_val_score(model, train.clean, y_train, cv=folds, scoring="f1_macro", n_jobs=-1)
        cv[name] = {"mean": result.mean(), "std": result.std()}
        print(f"{name:<28} CV macro-F1 {result.mean():.4f} +/- {result.std():.4f}")
    best = max(cv, key=lambda n: cv[n]["mean"])
    model = candidates()[best].fit(train.clean, y_train)
    predicted = model.predict(test.clean)

    dummy = DummyClassifier(strategy="most_frequent").fit(train.clean, y_train)
    comparison = {
        "Majority-class baseline": scores(y_test, dummy.predict(test.clean)),
        "VADER lexicon": scores(y_test, test.text.map(vader_label)),
        f"TF-IDF + {best}": scores(y_test, predicted),
    }
    metrics = {
        "rows_raw": len(raw), "rows_modelling": len(data), "train_rows": len(train), "test_rows": len(test),
        "selected_model": best, "cross_validation": cv, "test": comparison,
        "per_class": classification_report(y_test, predicted, output_dict=True),
    }
    (reports / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(pd.DataFrame(comparison).T.round(4))
    print(classification_report(y_test, predicted, digits=3))

    ConfusionMatrixDisplay.from_predictions(y_test, predicted, labels=LABELS, normalize="true",
                                            values_format=".0%", cmap="Blues")
    plt.title("Confusion matrix on the test set (row %)")
    plt.tight_layout()
    plt.savefig(reports / "confusion_matrix.png", dpi=170)
    plt.close()

    errors = test.assign(predicted=predicted).query("predicted != airline_sentiment")
    errors[["text", "airline_sentiment", "predicted", "airline_sentiment_confidence"]].to_csv(
        reports / "test_errors.csv", index=False)
    confidence = test.assign(correct=predicted == y_test.to_numpy())
    clear = confidence.airline_sentiment_confidence >= 0.99
    print(f"Accuracy when annotators fully agreed: {confidence[clear].correct.mean():.3f} (n={clear.sum()}); "
          f"otherwise: {confidence[~clear].correct.mean():.3f} (n={(~clear).sum()})")

    tweets = unique_tweets(raw)
    summary = insights.airline_summary(tweets)
    summary.to_csv(reports / "airline_summary.csv", index=False)
    emotion = insights.emotion_table(tweets)
    emotion.to_csv(reports / "emotions_by_sentiment.csv")
    insights.plot_airlines(tweets, reports / "sentiment_by_airline.png")
    insights.plot_complaints(tweets, reports / "complaint_reasons.png")
    insights.plot_emotions(emotion, reports / "emotions.png")
    insights.plot_daily(tweets, reports / "daily_trend.png")
    print(summary.round(1).to_string(index=False))
    print(emotion.round(1).to_string())

    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(model, ROOT / "models" / "sentiment.joblib")


if __name__ == "__main__":
    main()
