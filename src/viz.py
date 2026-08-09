"""
viz.py
------------------------------------------------------------------
All the charts. Each function takes the weekly summary DataFrame and an output
path, saves a PNG, and returns the path. Matplotlib only (no seaborn needed),
so there is nothing extra to install.
"""
import matplotlib
matplotlib.use("Agg")            # write files without needing a display
import matplotlib.pyplot as plt

import config

POS_C, NEG_C, NEU_C = "#2e8b57", "#d64545", "#8a8a8a"   # green / red / grey
PANIC_C = "#e08a1e"                                       # orange


def plot_sentiment_trend(weekly, path=None):
    """Three lines: positive, negative, neutral share over the 12 weeks."""
    path = path or (config.FIGURES / "sentiment_trend.png")
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(weekly.week, weekly.pos_pct, "-o", color=POS_C, label="Positive")
    ax.plot(weekly.week, weekly.neg_pct, "-o", color=NEG_C, label="Negative")
    ax.plot(weekly.week, weekly.neu_pct, "-o", color=NEU_C, label="Neutral")
    ax.set_title("Sentiment Polarity Trend")
    ax.set_xlabel("Week (relative to mandate announcement)")
    ax.set_ylabel("Share of posts (%)")
    ax.set_xticks(weekly.week)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_panic_index(weekly, path=None):
    """Bar chart of the panic index over the 12 weeks."""
    path = path or (config.FIGURES / "panic_index.png")
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar(weekly.week, weekly.panic_index, color=PANIC_C)
    ax.set_title("Panic Index Over Time")
    ax.set_xlabel("Week (relative to mandate announcement)")
    ax.set_ylabel("Panic Index (0-30 scale)")
    ax.set_xticks(weekly.week)
    ax.set_ylim(0, config.PANIC_SCALE_MAX)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_combined(weekly, path=None):
    """Side-by-side version, mirroring Fig. 3 in the report."""
    path = path or (config.FIGURES / "combined_fig3.png")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4))
    ax1.plot(weekly.week, weekly.pos_pct, "-o", color=POS_C, label="Positive")
    ax1.plot(weekly.week, weekly.neg_pct, "-o", color=NEG_C, label="Negative")
    ax1.plot(weekly.week, weekly.neu_pct, "-o", color=NEU_C, label="Neutral")
    ax1.set_title("Sentiment Polarity Trend")
    ax1.set_xlabel("Week"); ax1.set_ylabel("Share of posts (%)")
    ax1.set_xticks(weekly.week); ax1.grid(alpha=0.3); ax1.legend()

    ax2.bar(weekly.week, weekly.panic_index, color=PANIC_C)
    ax2.set_title("Panic Index Over Time")
    ax2.set_xlabel("Week"); ax2.set_ylabel("Panic Index (0-30)")
    ax2.set_xticks(weekly.week); ax2.set_ylim(0, config.PANIC_SCALE_MAX)
    ax2.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_volume(weekly, path=None):
    """EDA extra: posts per week, so the volume surge is visible."""
    path = path or (config.FIGURES / "weekly_volume.png")
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar(weekly.week, weekly.volume, color="#4a6fa5")
    ax.set_title("Posting Volume per Week")
    ax.set_xlabel("Week"); ax.set_ylabel("Number of posts")
    ax.set_xticks(weekly.week); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def make_all(weekly):
    """Generate every figure and return the list of paths."""
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    return [
        plot_sentiment_trend(weekly),
        plot_panic_index(weekly),
        plot_combined(weekly),
        plot_volume(weekly),
    ]
