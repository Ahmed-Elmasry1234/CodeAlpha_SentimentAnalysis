"""Load the Twitter US Airline Sentiment data and prepare it for modelling."""
from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import pandas as pd

from .text import normalize

# Public GitHub mirror of CrowdFlower's "Twitter US Airline Sentiment" dataset.
DATA_URL = ("https://raw.githubusercontent.com/satyajeetkrjha/"
            "kaggle-Twitter-US-Airline-Sentiment-/master/Tweets.csv")
SHA256 = "ea94b23f41892b290dec3330bb8cf9cb6b8bc669eaae5f3a84c40f7b0de8f15e"
DEFAULT_PATH = Path(__file__).resolve().parents[1] / "data" / "Tweets.csv"
LABELS = ["negative", "neutral", "positive"]


def load_raw(path: Path = DEFAULT_PATH) -> pd.DataFrame:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".part")
        urllib.request.urlretrieve(DATA_URL, temporary)
        temporary.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"Checksum mismatch for {path}. Delete the file and download it again.")
    return pd.read_csv(path)


def unique_tweets(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per tweet id. Used for descriptive insights."""
    df = raw.drop_duplicates(subset="tweet_id").copy()
    df["clean"] = df["text"].map(normalize)
    return df.reset_index(drop=True)


def modelling_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Remove empty and repeated texts so no text can appear in both train and test.

    Texts that were given different labels by annotators are dropped completely.
    """
    df = unique_tweets(raw)
    df = df[df["clean"] != ""]
    labels_per_text = df.groupby("clean")["airline_sentiment"].transform("nunique")
    return df[labels_per_text == 1].drop_duplicates(subset="clean").reset_index(drop=True)
