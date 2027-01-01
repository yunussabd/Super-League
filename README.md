# Can Free Public Data Beat the Bookmakers?

**Forecasting Turkish Süper Lig results, 2021/22–2025/26**
CS251 Integrative BCS Project I · Schiller International University, Heidelberg · Yunus Abdurahman · Fall 2026

This project measures how close forecasting models built only on free public data come to bookmaker odds when predicting Süper Lig match results (home win, draw or away win), and whether they add information the odds miss. Every method forecasts the same matches and is scored with the Ranked Probability Score (RPS; lower is better). Seasons 2021/22–2024/25 are used to build and tune the models; 2025/26 is a locked test season, predicted once at the end.

Literature, methods and variables: [`docs/midterm_revisions.md`](docs/midterm_revisions.md). Qualitative add-on: [`docs/qualitative_week8.md`](docs/qualitative_week8.md).

## Status

| Step | What | Script | Status |
| --- | --- | --- | --- |
| 1 | Load and clean the data | `src/load_data.py` | Done |
| 2 | Data checks, descriptive statistics and data exploration (Week 9) | `src/data_checks.py`, `src/descriptive.py`, `src/explore.py` | Done; report draft in [`docs/week9_data_exploration.md`](docs/week9_data_exploration.md) |
| 3 | Model A: Elo ratings + ordered logit | `src/elo.py` | First version |
| 4 | Model B: Dixon–Coles goals model with shots on target and xG | `src/dixon_coles.py`, `src/merge_xg.py` | First version (goals and goals + shots on target; xG join ready, waiting for the xG files) |
| 5 | Model C: odds and model combined, paired tests against the bookmaker | `src/model_c.py` | First version |
| 6 | Final test on 2025/26 (one run, after all settings are fixed) | – | Planned |

### Model B in short

`src/dixon_coles.py` fits attack and defence strengths, home advantage and the low-score correction by weighted maximum likelihood, refitted before every round (calendar week) on earlier matches only. The time decay is tuned by grid search. The goals + shots on target version fits the same model to shots on target, converts expected shots on target to goals with the league's conversion rate, and blends them with the goals model at a tuned weight. The goals + xG version uses the same blend and runs automatically once `src/merge_xg.py` has written `data/private/matches_xg.csv` (see [xG data](#xg-data)).

Validation RPS on 2022/23–2024/25 (1,006 matches, lower is better):

| Method | RPS |
| --- | --- |
| Bookmaker (Bet365) | 0.1892 |
| Model A: Elo | 0.1960 |
| Model B: goals + shots on target | 0.1976 |
| Model B: goals only | 0.2001 |
| Naive | 0.2276 |

Adding shots on target improves the goals model by 0.0025 RPS (95% bootstrap CI 0.0003 to 0.0049). Both versions are still behind the bookmaker.

### Model C in short

`src/model_c.py` puts the bookmaker's probabilities and my models' probabilities into one ordered logit, fitted on earlier seasons only. Its training inputs must be real forecasts, and those start in 2022/23, so Model C is scored on 2023/24 and 2024/25 (693 matches). `book_logit` is the control: the same ordered logit with the bookmaker's probabilities only.

| Method (693 matches) | RPS | Gap to bookmaker (95% bootstrap CI) | Paired t-test p |
| --- | --- | --- | --- |
| Model C: odds + Elo | 0.1799 | −0.0044 (−0.0079 to −0.0009) | 0.013 |
| Control: odds only, refitted (`book_logit`) | 0.1801 | −0.0042 (−0.0072 to −0.0011) | 0.008 |
| Model C: odds + shots on target | 0.1834 | −0.0009 (−0.0052 to +0.0034) | 0.669 |
| Model C: odds + both | 0.1836 | −0.0007 (−0.0055 to +0.0042) | 0.779 |
| Bookmaker (Bet365) | 0.1843 | – | – |
| Model A: Elo | 0.1905 | +0.0062 (+0.0020 to +0.0105) | 0.006 |
| Model B: goals + shots on target | 0.1937 | +0.0093 (+0.0055 to +0.0134) | <0.001 |
| Model B: goals only | 0.1963 | +0.0120 (+0.0075 to +0.0168) | <0.001 |
| Naive | 0.2254 | +0.0411 (+0.0325 to +0.0494) | <0.001 |

- Every model without odds is significantly behind the bookmaker.
- Odds + Elo scores better than the bookmaker, but so does the control, which contains no information from my models. Against the control, adding Elo changes RPS by −0.0002 (95% CI −0.0017 to +0.0011, p = 0.74).
- The likelihood-ratio tests (`results/modelc_added_value.csv`) find no significant added value from Elo, shots on target or both.
- The improvement comes from correcting the odds: in these seasons favourites won more often than the fair probabilities say.
- With log-odds as inputs the comparison with the control also shows no significant gain.
- Elo and Dixon–Coles were tuned on these seasons, so the scores that use them are slightly optimistic; the final test on 2025/26 is the clean comparison.

## Repository structure

```
Super-League/
├── README.md                 project overview, setup and run steps
├── .gitignore                keeps virtual environments, caches and licensed data out of Git
├── requirements.txt          exact package versions
├── docs/
│   ├── midterm_revisions.md  literature (6 sources), methods and variables
│   ├── qualitative_week8.md  qualitative add-on: design, sampling, questions
│   └── week9_data_exploration.md  draft report paragraphs on data quality and statistics
├── data/
│   ├── raw/                  season files as downloaded, never edited
│   └── processed/            matches.csv, built by src/load_data.py
├── src/
│   ├── load_data.py          step 1: clean the raw files into one table
│   ├── data_checks.py        step 2: row counts, missing values, types, descriptive statistics
│   ├── descriptive.py        step 2: per-season baseline and charts
│   ├── explore.py            step 2: missing values, statistics (mean, std, mode...), exploration charts
│   ├── elo.py                step 3: Elo model (Model A)
│   ├── dixon_coles.py        step 4: Dixon–Coles goals model (Model B)
│   ├── model_c.py            step 5: odds + my models (Model C) and paired tests
│   ├── fetch_apifootball.py  step 4: download free xG from API-Football (local files only)
│   ├── merge_xg.py           step 4: join xG onto matches.csv (local file only)
│   └── metrics.py            shared functions: odds to probabilities, RPS
├── tests/
│   ├── test_metrics.py       unit tests for src/metrics.py
│   ├── test_explore.py       tests for src/explore.py on a made-up match table
│   ├── test_dixon_coles.py   unit and no-leakage tests for src/dixon_coles.py
│   ├── test_model_c.py       unit and no-leakage tests for src/model_c.py
│   ├── test_merge_xg.py      tests for src/merge_xg.py on a made-up FootyStats file
│   ├── test_fetch_apifootball.py  tests for src/fetch_apifootball.py with made-up API answers
│   └── test_dataset.py       validation tests for matches.csv
└── results/                  tables, charts and reports written by the scripts
```

## Data

| Source | What | Where |
| --- | --- | --- |
| [Football-Data.co.uk](https://www.football-data.co.uk/turkeym.php) (Turkey, T1) | Results, goals, shots, shots on target, Bet365 odds, best market odds | `data/raw/T1_2122.csv` … `data/raw/T1_2526.csv` |
| [API-Football](https://www.api-football.com) (free plan) or [FootyStats](https://footystats.org/turkey/super-lig) | Expected goals (xG) per match | `data/raw/apifootball/` or `data/raw/footystats/`: local only, because the data is licensed (`.gitignore` excludes it); joined by `src/merge_xg.py` into `data/private/matches_xg.csv` |

- The raw files are never edited; all cleaning happens in `src/load_data.py`.
- `data/processed/matches.csv` has one row per match: 1,692 matches after removing 30 awarded results (29 in 2022/23 and İstanbulspor–Trabzonspor on 19 December 2023).
- xG: the API-Football free plan has xG for 2023/24 and 2024/25 only (2022/23 values are empty; 2021/22 and 2025/26 are not in the free plan). The files stay local and git-ignored.
- Known gaps in the current copy: Bet365 closing odds are empty, and 28 matches of 2024/25 are missing. Both will be fixed by downloading the original files from Football-Data.co.uk.

## Setup

Requires Python 3.12 and Git.

Windows (PowerShell):

```powershell
git clone https://github.com/yunussabd/Super-League.git
cd Super-League
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

macOS / Linux:

```bash
git clone https://github.com/yunussabd/Super-League.git
cd Super-League
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

If `pip` fails with `CERTIFICATE_VERIFY_FAILED` (a network that inspects HTTPS traffic), add `--use-feature=truststore` to the install command.

## Run

From the repository folder, with the virtual environment active:

```bash
python src/load_data.py                    # 1. data/raw/ -> data/processed/matches.csv
python src/data_checks.py                  # 2. checks + descriptive statistics -> results/data_checks.txt
python src/descriptive.py                  #    per-season tables and charts -> results/
python src/explore.py                      #    Week 9: missing values, statistics, exploration charts -> results/explore/
python src/elo.py                          # 3. Elo model, tuned on 2022/23-2024/25 -> results/elo_*.csv
python src/merge_xg.py                     # 4. (optional) xG files -> data/private/matches_xg.csv (see "xG data")
python src/dixon_coles.py                  #    Dixon–Coles model, same tuning seasons -> results/dc_*.csv
python src/model_c.py                      # 5. Model C and paired tests -> results/modelc_*.csv
python -m unittest discover -s tests -v    # unit and data-validation tests
```

`src/data_checks.py` should report 1,692 matches in 5 seasons with all consistency checks passed, and the tests should all pass.

## xG data

Expected goals are licensed data, so the downloaded files are never committed: `data/raw/footystats/`, `data/raw/apifootball/`, `data/private/` and `.env` are in `.gitignore`. Two sources work with the same join script, `src/merge_xg.py`.

### Option A (free): API-Football

The [API-Football](https://www.api-football.com) free plan gives 100 requests a day without a card, for seasons 2022, 2023 and 2024 (= 2022/23–2024/25, the three validation seasons). Its match statistics include `expected_goals`. 2021/22 and 2025/26 are not in the free plan.

1. Create a free account at [dashboard.api-football.com](https://dashboard.api-football.com) and copy your API key.
2. Make a file `.env` in the repository folder with one line: `APIFOOTBALL_KEY=your-key-here`
3. Run:

   ```bash
   python src/fetch_apifootball.py --check    # ~8 requests: shows whether Süper Lig matches have xG in 2022-2024
   python src/fetch_apifootball.py           # downloads 2022-2024; rerun the next day if it stops at the daily limit
   python src/merge_xg.py --folder data/raw/apifootball
   python src/dixon_coles.py
   ```

### Option B (paid): FootyStats

1. Log in to FootyStats (Premium) and open **Turkey → Süper Lig → Datasets**.
2. Download the **Matches CSV** for 2021/2022 to 2025/2026 into `data/raw/footystats/`.
3. Run `python src/merge_xg.py`, then `python src/dixon_coles.py`.

### How the join works

`src/merge_xg.py` matches each row by season, home team and away team, then checks that the score agrees and the date is at most 2 days apart; a row that disagrees gets no xG and is listed. Team names that it does not recognise are printed: add them to `TEAM_ALIASES` in `src/merge_xg.py` and run it again. Rerun it whenever `src/load_data.py` rebuilds `matches.csv`. In `src/dixon_coles.py`, a round with fewer than 100 earlier matches with xG uses the goals forecast for the xG version (with the free data this affects the first weeks of 2022/23). No setting is tuned on 2025/26.

## Reproducibility

- Raw data stays as downloaded; every change happens in code.
- No setting is chosen with 2025/26 data; that season is predicted once, at the end.
- 2025/26 summary statistics were viewed; no model settings were chosen with 2025/26.
- Random steps use a fixed seed (42).
- `requirements.txt` pins the exact package versions.

## AI use

AI assistance (Claude) was used for code, code explanations, debugging and help with documentation.
