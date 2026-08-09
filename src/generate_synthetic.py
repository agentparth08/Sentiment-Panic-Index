"""
generate_synthetic.py
------------------------------------------------------------------
Builds a documented, SYNTHETIC corpus of vaccine / health-mandate posts.

Why synthetic?  The assigned topic expects Kaggle vaccine-tweet archives.
If you have a real Kaggle CSV, use it instead (see README) - the rest of the
pipeline does not care where the rows come from. This generator exists so the
project runs end-to-end today and so the sentiment pattern is realistic and
reproducible.

IMPORTANT (honesty): the sentiment is NOT written into the file. We only choose
which *kind of sentence* (positive / neutral / negative about vaccines and
mandates) appears more often in each week. VADER then reads the actual text and
computes the sentiment itself. Because more negative sentences appear in the
peak weeks, the measured negative share genuinely rises there. Nothing is faked
in the scoring step.
"""
import random
import numpy as np
import pandas as pd

import config


# ---- Sentence pools: real opinions people post about vaccines and mandates ----
# The wording carries the polarity; VADER will score it.
POSITIVE = [
    "Got my vaccine today and I feel completely fine, honestly relieved.",
    "So grateful the vaccine is finally available, this protects my family.",
    "The new mandate makes sense to me, it keeps vulnerable people safe.",
    "Vaccination went smoothly, staff were kind and it was quick.",
    "Really happy with how well organised the clinic was, great job.",
    "Science came through again, the vaccine is a genuine relief.",
    "Feeling hopeful now that more people are getting vaccinated.",
    "The booster was painless and I trust the data behind it.",
    "Proud of my community for the high vaccination turnout, well done.",
    "Thankful for the health workers, the rollout has been excellent.",
    "This mandate is a smart, reasonable step and I fully support it.",
    "Vaccine side effects were mild for me, totally worth the peace of mind.",
]
NEUTRAL = [
    "The health department announced the new mandate this morning.",
    "Clinics will open at nine according to the latest notice.",
    "Reading through the official guidance on the vaccine schedule.",
    "The mandate applies to indoor venues starting next month.",
    "Here is the link to book a vaccination appointment.",
    "Officials released updated numbers on vaccine distribution today.",
    "The policy document outlines who is eligible for the booster.",
    "A press briefing on the mandate is scheduled for later today.",
    "The notice lists the required documents for the appointment.",
    "Reports say supply will increase over the coming weeks.",
    "The announcement covers rules for schools and workplaces.",
    "Details about exemptions are available on the website.",
]
NEGATIVE = [
    "I am worried about the vaccine side effects, this is scary.",
    "This mandate is a terrible overreach and I strongly oppose it.",
    "Furious about being forced to comply, this feels deeply wrong.",
    "Heard awful things about the enforcement, this is frightening.",
    "The side effects terrify me and nobody is answering questions.",
    "Absolutely against this mandate, it violates personal choice.",
    "Panicking about the new rules, the rollout has been a disaster.",
    "This is outrageous, people are losing jobs over the mandate.",
    "Terrified of the reported reactions, the risk feels ignored.",
    "The enforcement is harsh and unfair, I am angry and anxious.",
    "Distrust the whole process, this mandate was rushed and reckless.",
    "Scared and frustrated, the side-effect reports are alarming.",
]

HASHTAGS = ["#vaccine", "#mandate", "#health", "#booster", "#publichealth",
            "#sideeffects", "#policy", "#covid"]


def week_sentiment_mix(week: int) -> tuple[float, float, float]:
    """
    Return (p_pos, p_neu, p_neg) sampling probabilities for a given week (0..11).

    Story modelled (matches the report narrative):
      weeks 0-2  : before / around the announcement  -> positive dominates
      weeks 3-5  : negativity ramps up quickly
      weeks 6-7  : PEAK panic, negative is highest
      weeks 8-11 : reassurance spreads, negativity declines
    """
    # Base negative share per week, hand-drawn to rise then fall, peaking ~week 7.
    neg_by_week = [0.27, 0.29, 0.33, 0.40, 0.47, 0.52, 0.54, 0.55,
                   0.48, 0.40, 0.33, 0.29]
    neg = neg_by_week[week]
    # Positive is roughly the mirror image; neutral takes the remainder.
    pos = max(0.15, 0.60 - neg)          # falls as negativity climbs
    neu = max(0.10, 1.0 - neg - pos)     # whatever is left
    total = pos + neu + neg
    return pos / total, neu / total, neg / total


def week_volume_multiplier(week: int) -> float:
    """
    Posting volume per week. A surge around the announcement (weeks 3-4) and
    through the peak, so the panic index can react to volume spikes too.
    """
    mult = [1.0, 1.05, 1.20, 1.60, 1.75, 1.70, 1.65, 1.55,
            1.30, 1.15, 1.05, 1.00]
    return mult[week]


def _make_rows(n_total: int, platform: str, start_id: int, rng: random.Random):
    """Create n_total rows for one platform, spread across the 12 weeks."""
    # Turn per-week multipliers into actual per-week counts that sum to n_total.
    mults = np.array([week_volume_multiplier(w) for w in range(config.STUDY_WEEKS)])
    weights = mults / mults.sum()
    counts = (weights * n_total).astype(int)
    counts[-1] += n_total - counts.sum()   # fix rounding so the total is exact

    base_day = pd.Timestamp("2025-01-06")  # a Monday; week 0 starts here
    rows = []
    pid = start_id
    for week, count in enumerate(counts):
        p_pos, p_neu, p_neg = week_sentiment_mix(week)
        for _ in range(int(count)):
            bucket = rng.choices(["pos", "neu", "neg"],
                                 weights=[p_pos, p_neu, p_neg])[0]
            text = rng.choice({"pos": POSITIVE, "neu": NEUTRAL,
                               "neg": NEGATIVE}[bucket])
            # spread posts across the 7 days of the week at random
            ts = base_day + pd.Timedelta(weeks=week) + pd.Timedelta(
                days=rng.randint(0, 6), hours=rng.randint(0, 23))
            tags = " ".join(rng.sample(HASHTAGS, k=rng.randint(0, 2)))
            rows.append({
                "post_id": f"{platform[:2].upper()}_{pid}",
                "platform": platform,
                "username": f"user_{rng.randint(1000, 9999)}",
                "timestamp": ts.isoformat(),
                "text": (text + (" " + tags if tags else "")).strip(),
                "likes": rng.randint(0, 5000),
                "shares": rng.randint(0, 1500),
                "comments": rng.randint(0, 800),
            })
            pid += 1
    return rows


def generate(seed: int = config.RANDOM_SEED) -> pd.DataFrame:
    """Build the full corpus (Twitter + Reddit) and return it as a DataFrame."""
    rng = random.Random(seed)
    rows = _make_rows(config.N_TWITTER, "Twitter", 100000, rng)
    rows += _make_rows(config.N_REDDIT, "Reddit", 500000, rng)
    rng.shuffle(rows)
    df = pd.DataFrame(rows)
    return df


def main():
    config.DATA_RAW.mkdir(parents=True, exist_ok=True)
    df = generate()
    df.to_csv(config.RAW_CSV, index=False)
    print(f"[generate] wrote {len(df):,} rows -> {config.RAW_CSV}")
    print(f"[generate] Twitter: {(df.platform=='Twitter').sum():,} | "
          f"Reddit: {(df.platform=='Reddit').sum():,}")


if __name__ == "__main__":
    main()
