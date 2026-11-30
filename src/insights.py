"""Business-level aggregation and charts."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import LABELS
from .lexicon import EMOTIONS, emotions

BLUE, GREY, RED = "#257de0", "#c2c2c2", "#ec4647"
COLORS = {"negative": RED, "neutral": GREY, "positive": BLUE}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for a proportion."""
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(centre - half), float(centre + half)


def airline_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for airline, group in df.groupby("airline"):
        negative = int((group.airline_sentiment == "negative").sum())
        low, high = wilson_interval(negative, len(group))
        reasons = group.negativereason.dropna()
        reasons = reasons[reasons != "Can't Tell"].value_counts()
        rows.append({
            "airline": airline, "tweets": len(group),
            "negative_pct": 100 * negative / len(group),
            "ci_low": 100 * low, "ci_high": 100 * high,
            "positive_pct": 100 * (group.airline_sentiment == "positive").mean(),
            "top_complaint": reasons.index[0] if len(reasons) else "-",
            "second_complaint": reasons.index[1] if len(reasons) > 1 else "-",
        })
    return pd.DataFrame(rows).sort_values("negative_pct", ascending=False).reset_index(drop=True)


def emotion_table(df: pd.DataFrame) -> pd.DataFrame:
    """Percentage of tweets in each sentiment class that mention each emotion."""
    found = pd.DataFrame([{e: int(c[e] > 0) for e in EMOTIONS} for c in df.text.map(emotions)], index=df.index)
    return found.groupby(df.airline_sentiment).mean().loc[LABELS] * 100


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def plot_airlines(df: pd.DataFrame, path: Path) -> None:
    share = pd.crosstab(df.airline, df.airline_sentiment, normalize="index")[LABELS] * 100
    share = share.sort_values("negative")
    fig, ax = plt.subplots(figsize=(9, 4.6))
    left = np.zeros(len(share))
    for label in LABELS:
        bars = ax.barh(share.index, share[label], left=left, color=COLORS[label], label=label,
                       edgecolor="white", linewidth=1.5)
        ax.bar_label(bars, fmt="%.0f%%", label_type="center",
                     color="#191919" if label == "neutral" else "white", fontsize=9)
        left += share[label].to_numpy()
    ax.set(xlim=(0, 100), xticks=[])
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("Sentiment share of tweets by airline (human labels)", loc="left", fontweight="bold", pad=30)
    ax.legend(ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(0, 1))
    _save(fig, path)


def plot_complaints(df: pd.DataFrame, path: Path) -> None:
    counts = df.negativereason.dropna()
    counts = (counts[counts != "Can't Tell"].replace({"longlines": "Long Lines"})
              .value_counts().sort_values())
    fig, ax = plt.subplots(figsize=(9, 4.8))
    bars = ax.barh(counts.index, counts.values, color=BLUE, height=0.65)
    ax.bar_label(bars, labels=[f"{v:,}" for v in counts], padding=3)
    ax.set(xticks=[], xlim=(0, counts.max() * 1.12))
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("What negative tweets complain about (unclear reasons excluded)", loc="left", fontweight="bold")
    _save(fig, path)


def plot_emotions(table: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 3.4))
    image = ax.imshow(table.to_numpy(), cmap="Blues", aspect="auto", vmin=0)
    ax.set_xticks(range(len(table.columns)), table.columns)
    ax.set_yticks(range(len(table.index)), table.index)
    for (i, j), value in np.ndenumerate(table.to_numpy()):
        ax.text(j, i, f"{value:.0f}%", ha="center", va="center",
                color="white" if value > table.to_numpy().max() * 0.55 else "#191919")
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_title("Tweets with a word linked to each emotion (NRC lexicon)",
                 loc="left", fontweight="bold")
    fig.colorbar(image, ax=ax, label="% of tweets")
    _save(fig, path)


def plot_daily(df: pd.DataFrame, path: Path) -> None:
    day = pd.to_datetime(df.tweet_created, utc=True).dt.date
    table = pd.crosstab(day, df.airline_sentiment)[LABELS]
    fig, ax = plt.subplots(figsize=(9, 4))
    for label, marker in zip(LABELS, ["o", "s", "D"]):
        ax.plot([d.strftime("%d %b") for d in table.index], table[label],
                color=COLORS[label], marker=marker, lw=2, label=label)
    ax.set_ylabel("Tweets per day (UTC)")
    ax.set_ylim(0)
    ax.grid(axis="y", color="#e7e7e7")
    ax.legend(frameon=False, ncol=3)
    ax.set_title("Daily tweet volume by sentiment, February 2015", loc="left", fontweight="bold")
    _save(fig, path)
