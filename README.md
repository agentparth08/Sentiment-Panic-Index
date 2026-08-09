# Social Media Analytics for Public Health Crises
### Sentiment Polarity and a Panic Index in Vaccine / Health-Mandate Discourse
Capstone Project - Topic 14

A lightweight, reproducible pipeline that reads social media posts about vaccines
and health mandates, scores each post's sentiment with VADER, aggregates
sentiment week by week, and computes a **panic index** (0-30) that captures how
alarmed the discourse is over time.

---

## What it does
1. Loads posts (text + timestamp).
2. Cleans the text (removes URLs, mentions, extra spaces).
3. Scores sentiment with **VADER** -> Positive / Neutral / Negative.
4. Aggregates into 12 weekly bins and computes each sentiment's share.
5. Computes a **panic index** = weighted mix of negative share and week-over-week
   volume surge, scaled to 0-30.
6. Saves a per-post table, a weekly table, and the charts.

## Project structure
```
sentiment-panic-index/
├── data/
│   ├── raw/            # input CSV (generated, or your own Kaggle CSV)
│   └── processed/      # posts_scored.csv  (one row per post, with sentiment)
├── src/
│   ├── config.py            # all paths and tunable numbers
│   ├── generate_synthetic.py# builds the synthetic corpus (see note below)
│   ├── analysis.py          # cleaning, VADER scoring, weekly stats, panic index
│   ├── viz.py               # the charts
│   └── main.py              # run everything from here
├── notebooks/
│   └── eda_analysis.ipynb   # exploratory analysis, runs top to bottom
├── outputs/
│   ├── figures/        # the PNGs used in the report and slides
│   └── tables/         # weekly_summary.csv
├── docs/               # Final_Report.pdf, Presentation.pptx, Video_Demo.mp4
├── requirements.txt
└── README.md
```

## Setup
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run it
```bash
# Option A: generate the synthetic dataset, then analyse it (works out of the box)
python src/main.py --generate

# Option B: analyse a CSV already in data/raw/
python src/main.py

# Option C: analyse your own CSV (e.g. a real Kaggle vaccine-tweets file)
python src/main.py --data path/to/your.csv
```
Then open the notebook:
```bash
jupyter notebook notebooks/eda_analysis.ipynb
```

## The dataset (read this)
The assigned topic expects Kaggle vaccine/mandate archives. This repo ships a
**synthetic corpus** (`src/generate_synthetic.py`) so the project runs today and
is fully reproducible (fixed random seed).

It is synthetic *honestly*: the generator only decides how often positive,
neutral, or negative **sentences about vaccines/mandates** appear in each week.
It never writes sentiment labels into the file. VADER reads the actual text and
computes the sentiment itself, so the measured trend is a real result of the
scoring, not a hard-coded number.

**To use real data instead:** download a vaccine/mandate tweet dataset from
Kaggle (search "COVID-19 vaccine tweets" or "vaccination tweets"), drop the CSV
anywhere, and run `python src/main.py --data <file>`. The loader auto-detects the
text and timestamp columns, so no code changes are needed.

## A note on methods
The pipeline uses **VADER** for sentiment. The report also mentions a fine-tuned
BERT classifier as a comparison; that is described as an extension and is not run
here (it needs a GPU and a model download). If you want it in the report, either
add it or state it as future work so the report matches the code.

## Reproduce the headline numbers
Running `python src/main.py --generate` prints a results summary and writes
`outputs/tables/weekly_summary.csv`. Those are the numbers used in the report.
