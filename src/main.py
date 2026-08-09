"""
main.py
------------------------------------------------------------------
Entry point. Runs the whole thing end to end and prints the numbers you need
for the report.

Usage:
    python src/main.py --generate          # make synthetic data, then analyse
    python src/main.py                      # analyse the CSV already in data/raw
    python src/main.py --data path/to.csv   # analyse your own (e.g. real Kaggle) CSV

Outputs:
    data/processed/posts_scored.csv         one row per post, with sentiment
    outputs/tables/weekly_summary.csv       one row per week, with panic index
    outputs/figures/*.png                    the charts for the report/slides
"""
import argparse

import config
import analysis
import viz
import generate_synthetic


def main():
    ap = argparse.ArgumentParser(description="Sentiment + Panic Index pipeline")
    ap.add_argument("--generate", action="store_true",
                    help="generate the synthetic dataset before analysing")
    ap.add_argument("--data", default=None,
                    help="path to a CSV to analyse (defaults to data/raw)")
    args = ap.parse_args()

    if args.generate:
        generate_synthetic.main()

    path = args.data or config.RAW_CSV
    print(f"[main] analysing: {path}")

    df, weekly, r = analysis.run_pipeline(path)

    # --- save the per-post and per-week tables ---
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    config.TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.PROCESSED_CSV, index=False)
    weekly.to_csv(config.WEEKLY_CSV, index=False)

    # --- make the figures ---
    figs = viz.make_all(weekly)

    # --- print the headline numbers (copy these into the report) ---
    peak = weekly.loc[weekly["panic_index"].idxmax()]
    print("\n================ RESULTS SUMMARY ================")
    print(f"Total posts analysed : {len(df):,}")
    print(f"Overall sentiment    : "
          f"{(df.sentiment=='Positive').mean()*100:.1f}% pos / "
          f"{(df.sentiment=='Neutral').mean()*100:.1f}% neu / "
          f"{(df.sentiment=='Negative').mean()*100:.1f}% neg")
    print(f"Positive: week1 {weekly.pos_pct.iloc[0]:.1f}%  ->  "
          f"min {weekly.pos_pct.min():.1f}% (week {int(weekly.loc[weekly.pos_pct.idxmin(),'week'])})")
    print(f"Negative: week1 {weekly.neg_pct.iloc[0]:.1f}%  ->  "
          f"max {weekly.neg_pct.max():.1f}% (week {int(weekly.loc[weekly.neg_pct.idxmax(),'week'])})")
    print(f"Panic index peaks at {peak.panic_index:.1f} in week {int(peak.week)}")
    print(f"Pearson r (panic index vs negative share) = {r['panic_vs_neg']:.2f}  <- headline")
    print(f"Pearson r (negative share vs volume spike) = {r['neg_vs_volume']:.2f}")
    print("\nWeekly table:")
    print(weekly.to_string(index=False))
    print("\nSaved:")
    print(f"  {config.PROCESSED_CSV}")
    print(f"  {config.WEEKLY_CSV}")
    for f in figs:
        print(f"  {f}")
    print("=================================================")


if __name__ == "__main__":
    main()
