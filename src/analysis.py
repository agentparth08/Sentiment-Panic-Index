"""
analysis.py
------------------------------------------------------------------
The analytical core. No plotting here (that lives in viz.py).

Pipeline stages, in order:
  1. load_data        - read a CSV, auto-detect the text and timestamp columns
  2. clean_text       - strip URLs / mentions / extra spaces
  3. score_sentiment  - VADER compound score -> Positive / Neutral / Negative
  4. weekly_aggregate - counts and sentiment shares per week (0..11)
  5. compute_panic_index - the headline metric, scaled 0..30
  6. correlation      - Pearson r between negative share and volume spikes
"""
import re
import numpy as np
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

import config

_URL = re.compile(r"http\S+|www\.\S+")
_MENTION = re.compile(r"@\w+")
_SPACES = re.compile(r"\s+")


# ----------------------------------------------------------------- 1. load
def load_data(path=config.RAW_CSV) -> pd.DataFrame:
    """
    Load a CSV and normalise two columns we rely on: 'text' and 'timestamp'.
    Works with the synthetic file and most real Kaggle archives, which often
    name these columns differently (e.g. post_text / created_at).
    """
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}

    text_col = next((cols[c] for c in
                     ["text", "post_text", "tweet", "body", "content", "title"]
                     if c in cols), None)
    time_col = next((cols[c] for c in
                     ["timestamp", "posted_datetime", "created_at", "date",
                      "datetime", "time"] if c in cols), None)
    if text_col is None or time_col is None:
        raise ValueError(
            f"Could not find a text and a timestamp column in {list(df.columns)}")

    df = df.rename(columns={text_col: "text", time_col: "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=False)
    df = df.dropna(subset=["text", "timestamp"]).reset_index(drop=True)
    return df


# ----------------------------------------------------------------- 2. clean
def clean_text(s: str) -> str:
    """Lower-case, drop URLs and @mentions, squeeze whitespace."""
    s = str(s).lower()
    s = _URL.sub(" ", s)
    s = _MENTION.sub(" ", s)
    s = _SPACES.sub(" ", s).strip()
    return s


# ---------------------------------------------------------------- 3. sentiment
def score_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add three columns:
      clean_text     - the cleaned string that was scored
      vader_compound - VADER's overall score in [-1, 1]
      sentiment      - Positive / Neutral / Negative via the standard thresholds
    """
    analyzer = SentimentIntensityAnalyzer()
    df = df.copy()
    df["clean_text"] = df["text"].map(clean_text)
    df["vader_compound"] = df["clean_text"].map(
        lambda t: analyzer.polarity_scores(t)["compound"])

    def label(c):
        if c >= config.POS_THRESHOLD:
            return "Positive"
        if c <= config.NEG_THRESHOLD:
            return "Negative"
        return "Neutral"

    df["sentiment"] = df["vader_compound"].map(label)
    return df


# ---------------------------------------------------------------- 4. weekly
def weekly_aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """
    Bin posts into weeks measured from the first post, then compute per-week
    volume and the % share of each sentiment class.
    """
    df = df.copy()
    start = df["timestamp"].min().normalize()
    df["week"] = ((df["timestamp"] - start).dt.days // 7) + 1   # week 1..N
    df = df[df["week"] <= config.STUDY_WEEKS]

    g = df.groupby("week")
    weekly = pd.DataFrame({"volume": g.size()})
    counts = g["sentiment"].value_counts().unstack(fill_value=0)
    for cls in ["Positive", "Neutral", "Negative"]:
        if cls not in counts:
            counts[cls] = 0
    weekly["pos_pct"] = (counts["Positive"] / weekly["volume"] * 100).round(2)
    weekly["neu_pct"] = (counts["Neutral"] / weekly["volume"] * 100).round(2)
    weekly["neg_pct"] = (counts["Negative"] / weekly["volume"] * 100).round(2)
    return weekly.reset_index()


# ------------------------------------------------------------- 5. panic index
def compute_panic_index(weekly: pd.DataFrame) -> pd.DataFrame:
    """
    Panic index for week t (exactly as described in the report §4.4):

        vol_spike_t = max(0, week-over-week % change in volume)
        panic_raw_t = W_NEG * neg_pct_t  +  W_VOL * vol_spike_t
        panic_index = min-max scale of panic_raw to the range [0, PANIC_SCALE_MAX]

    Only positive volume changes (surges) add to panic; a quiet week does not.
    """
    weekly = weekly.sort_values("week").copy()
    wow = weekly["volume"].pct_change().fillna(0) * 100      # % change vs prev week
    weekly["vol_spike_pct"] = wow.clip(lower=0).round(2)     # keep surges only

    raw = config.W_NEG * weekly["neg_pct"] + config.W_VOL * weekly["vol_spike_pct"]
    lo, hi = raw.min(), raw.max()
    scaled = (raw - lo) / (hi - lo) if hi > lo else raw * 0
    weekly["panic_index"] = (scaled * config.PANIC_SCALE_MAX).round(2)
    return weekly


# ------------------------------------------------------------- 6. correlation
def _pearson(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def correlations(weekly: pd.DataFrame) -> dict:
    """
    Two Pearson r values:
      panic_vs_neg : how well the panic index tracks the negative share
                     (this is the report's headline correlation)
      neg_vs_volume: relationship between negativity and volume surges
                     (can be low/negative: volume often surges on the
                      announcement while negativity builds a few weeks later)
    """
    return {
        "panic_vs_neg": _pearson(weekly["panic_index"], weekly["neg_pct"]),
        "neg_vs_volume": _pearson(weekly["neg_pct"], weekly["vol_spike_pct"]),
    }


def run_pipeline(path=config.RAW_CSV):
    """Convenience: run every stage and return (per-post df, weekly df, r_dict)."""
    df = load_data(path)
    df = score_sentiment(df)
    weekly = weekly_aggregate(df)
    weekly = compute_panic_index(weekly)
    r = correlations(weekly)
    return df, weekly, r
