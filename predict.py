"""Score new text.

    python predict.py "The crew was amazing, thank you!"
    python predict.py --file reviews.csv --column text --output scored.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

from src.lexicon import emotions, vader_score
from src.text import normalize

MODEL_PATH = Path(__file__).resolve().parent / "models" / "sentiment.joblib"


def analyse(texts: list[str], model) -> pd.DataFrame:
    clean = [normalize(t) for t in texts]
    found = [emotions(t) for t in texts]
    labels = model.predict(clean)
    return pd.DataFrame({
        "text": texts,
        # Text with nothing left after cleaning gives no evidence either way.
        "sentiment": [label if c else "neutral" for label, c in zip(labels, clean)],
        "vader_score": [vader_score(t) for t in texts],
        "emotions": [", ".join(sorted(e)) or "-" for e in found],
    })


def main(argv: list[str] | None = None) -> int:
    cli = argparse.ArgumentParser(description="Classify sentiment and detect emotions.")
    cli.add_argument("text", nargs="*", help="one or more sentences")
    cli.add_argument("--file", type=Path, help="CSV file to score")
    cli.add_argument("--column", default="text", help="text column in the CSV")
    cli.add_argument("--output", type=Path, default=Path("scored.csv"))
    args = cli.parse_args(argv)

    if bool(args.text) == bool(args.file):
        cli.error("give either sentences or --file")
    if not MODEL_PATH.exists():
        print("No trained model found. Run: python train.py", file=sys.stderr)
        return 1
    model = joblib.load(MODEL_PATH)        # only load model files that you trained yourself

    if args.file:
        table = pd.read_csv(args.file)
        if args.column not in table.columns:
            cli.error(f"column {args.column!r} not found; available: {list(table.columns)}")
        result = analyse(table[args.column].fillna("").astype(str).tolist(), model)
        result.to_csv(args.output, index=False)
        print(f"Saved {len(result)} rows to {args.output}")
    else:
        for row in analyse(args.text, model).itertuples(index=False):
            print(f"{row.text}\n  sentiment: {row.sentiment} | VADER {row.vader_score:+.2f} | emotions: {row.emotions}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
