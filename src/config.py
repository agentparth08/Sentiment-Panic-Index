"""
config.py
Central place for all tunable parameters and file paths.
Keeping these in one file means you never hunt through the code to change a number.
"""
from pathlib import Path

# ---- Paths (resolved relative to the project root, not the current folder) ----
ROOT = Path(__file__).resolve().parents[1]              # .../sentiment-panic-index
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "outputs" / "figures"
TABLES = ROOT / "outputs" / "tables"

RAW_CSV = DATA_RAW / "vaccine_mandate_posts.csv"        # input the pipeline reads
PROCESSED_CSV = DATA_PROCESSED / "posts_scored.csv"     # per-post output (with sentiment)
WEEKLY_CSV = TABLES / "weekly_summary.csv"              # per-week output (with panic index)

# ---- Study design ----
STUDY_WEEKS = 12          # twelve-week window centred on a mandate announcement
RANDOM_SEED = 42          # fixes randomness so results are reproducible

# ---- Synthetic dataset size (only used when you generate data) ----
# Split mirrors the report's Table I: 28,400 Twitter/X + 16,600 Reddit = 45,000.
N_TWITTER = 28400
N_REDDIT = 16600

# ---- VADER sentiment thresholds (the standard cut-offs) ----
POS_THRESHOLD = 0.05      # compound >=  0.05  -> Positive
NEG_THRESHOLD = -0.05     # compound <= -0.05  -> Negative
# anything in between        -> Neutral

# ---- Panic index weights ----
# panic_raw = W_NEG * negative_share(%) + W_VOL * positive_volume_spike(%)
# then min-max scaled to 0..30 for interpretability (as stated in the report).
W_NEG = 0.7               # weight on the negative-sentiment share
W_VOL = 0.3               # weight on a week-over-week volume surge
PANIC_SCALE_MAX = 30      # top of the 0..30 panic scale
