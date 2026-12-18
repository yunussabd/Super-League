# Final report: draft outline (notes only)

Working notes for the CS251 final assessment. Bullet cues only: what goes in each
section, which results in the repo feed it, and what is still to do. **The report text,
research questions and hypotheses are written by me (Yunus)**; this file is a map, not
report text. H1–H4 refer to the hypotheses as worded in my proposal.

Target: 2,500–4,000 words (8–12 pages), APA 7, 12-pt Times New Roman, double-spaced,
1-inch margins, 0.5-inch indents. File: `Abdurahman_CS251_FinalReport.pdf`.

Status key: ✅ ready in repo · 🟡 partly there · ❌ still to do

---

## 1. Title page (APA student format)

- Title, name, Schiller International University, CS251 Integrative BCS Project I,
  Dr. Olga Erokhina, submission date ❌ (deadline still unknown)
- Page number top right on every page
- Title idea from README: "Can Free Public Data Beat the Bookmakers?" (+ subtitle) 🟡

## 2. Abstract (150–250 words) — write last

- Cues: problem → gap → design → data (1,692 matches, 5 seasons) → models → RPS results
  → main conclusion
- Needs final numbers from 2025/26 test run ❌
- 3–5 keywords (e.g. forecasting, Süper Lig, ranked probability score, betting odds,
  Dixon–Coles) ❌

## 3. Introduction & problem formulation (~400–500 words)

- Problem: how close do free-data models get to bookmaker odds; do they add information
  the odds miss
- Subproblems: Elo vs Dixon–Coles; does shots on target / xG help; combined model
- Purpose + gap (gap statement already in `docs/midterm_revisions.md` §1, end) ✅
- Research questions + H1–H4 (my wording, from proposal) 🟡 copy in, check against
  current plan (xG now partial)
- Key terms to define: RPS, fair probability / margin, Elo, Dixon–Coles, xG, shots on
  target, validation vs locked test season 🟡
- Assumptions: odds before the round reflect market view; Football-Data and API-Football
  values are correct; past form predicts future results ❌

## 4. Literature review (~600–800 words)

- Have 6 sources with DOIs in `docs/midterm_revisions.md` §1 ✅ (need 5–8)
  - Maher 1982; Dixon & Coles 1997; Hvattum & Arntzen 2010; Constantinou & Fenton 2012;
    Angelini & De Angelis 2019; Wheatcroft 2021
- Option: add 1–2 more (e.g. on xG or forecast combination) if needed for Model C ❌
- Structure cues: goals models → rating models → scoring rules → market efficiency →
  match statistics as inputs
- Must show: compare methods, trends/contradictions (e.g. models beat some benchmarks but
  not odds), link each to my gap 🟡
- Paraphrase, no long quotes; API-Football / Football-Data are data sources, cite in
  Method, not as literature

## 5. Methodology & data (~700–900 words)

- **Design:** within-subjects computational experiment / ex post facto, secondary
  observational data (`midterm_revisions.md` §2.1) ✅
- **Data & variables:** variable table with scales (`midterm_revisions.md` §2.2–2.3) ✅
  - Sources: Football-Data.co.uk (T1), API-Football free plan (xG)
  - Sample: all matches 2021/22–2025/26, 1,692 after removing 30 awarded results
  - IV: forecasting method (5 levels); input set of Model B. DV: RPS per match
- **Implementation & workflow:** pipeline `load_data → data_checks/descriptive/explore
  → elo → merge_xg → dixon_coles → (model C) → evaluation` ✅ for steps done
  - Tools: Python 3.12, pandas, statsmodels, unittest (versions in `requirements.txt`)
  - Grid search settings: `results/elo_tuning.csv`, `results/dc_tuning.csv` ✅
  - Workflow diagram (reuse on slides) ❌
- **Validity, reliability, ethics:**
  - Rolling origin; only pre-kick-off info; no-leakage tests in `tests/` ✅
  - Locked 2025/26 test; "summary statistics viewed" note (README) ✅
  - Seed 42; pinned packages ✅
  - Confounders: same matches for all methods, awarded matches removed ✅
  - Ethics: public data, no personal data; licensed xG kept local and git-ignored ✅
  - Qualitative case study: design + sampling in `docs/qualitative_week8.md` ✅

## 6. Results & analysis (~700–900 words)

- **Descriptives:** `docs/week9_data_exploration.md` (draft paragraphs, my edit) ✅
  - Tables: `results/explore/statistics_all_seasons.csv`, `result_counts.csv`
  - Figures: `explore_goals_home_away.png`, `explore_sot_vs_goals.png`,
    `explore_implied_probabilities.png`, `explore_results_by_favourite.png`,
    `margin_by_season.png`, `calibration_home.png`
  - Outliers: skewed odds (heavy underdogs), 9-goal max; awarded matches; say how handled ✅
- **Validation RPS (2022/23–2024/25, 1,006 matches):** `results/dc_validation.csv` ✅
  - Book 0.1892 · Elo 0.1960 · DC goals+SoT 0.1976 · DC goals 0.2001 · naive 0.2276
  - SoT vs goals-only gain 0.0025 (95% bootstrap CI 0.0003–0.0049) ✅
  - Per-season breakdown table ✅
- **xG version (H3):** ❌ waiting for API-Football download (2023/24 + 2024/25 only),
  then `merge_xg.py` + `dixon_coles.py`
- **Model C (H4):** ordered logit on book + model probabilities ❌ not built yet
- **Paired tests:** t-test + bootstrap CI for each method vs book ❌ (only SoT vs goals
  done)
- **Final test on 2025/26:** one run after all settings fixed ❌
- **Qualitative case study:** 10 largest Elo–book gaps, 2–3 previews each, themes ❌
- APA captions: "Table 1" / "Figure 1" bold, italic title, notes under ❌

## 7. Discussion, limitations & course integration (~500–700 words)

- Interpret each H1–H4 result vs literature (e.g. Hvattum & Arntzen: odds stay ahead;
  Wheatcroft: SoT informative) ❌ after results
- Delimitations: one league, 5 seasons, H/D/A only (no scores/betting strategy), free
  data only
- Limitations: Bet365 closing odds empty (opening used); 28 matches of 2024/25 missing;
  xG only 2 seasons, none for test season; small test season; 2022/23 earthquake season
- Biases: data source (instrumentation), researcher bias (2025/26 stats viewed, no tuning)
- Course integration: link to course topics (research design, variables/scales,
  validity, qualitative add-on) ❌ my wording

## 8. Conclusion & next steps (~200–300 words)

- Main contribution: recent Süper Lig, RPS comparison, free data vs odds ❌ after results
- Next steps cues: full xG (paid or other source), original Football-Data files, more
  leagues, closing odds, more features (injuries from case study)

## 9. References (APA 7)

- 6 entries with DOIs ready in `midterm_revisions.md` §1 ✅
- Add data sources (Football-Data.co.uk, API-Football) and Python libraries (pandas,
  statsmodels) ❌
- Check every in-text citation ↔ reference list, hanging indent, alphabetical ❌

## 10. Appendices (optional)

- Tuning grids (`elo_tuning.csv`, `dc_tuning.csv`)
- Data checks output (`results/data_checks.txt`)
- Per-season RPS table, case study coding table
- Repo link + run commands

---

## Still to do before writing (from repo)

1. ❌ xG download finishes → `merge_xg.py --folder data/raw/apifootball` → rerun Model B
2. ❌ Build Model C (ordered logit, H4) + paired tests / bootstrap for all methods
3. ❌ One final run on 2025/26
4. ❌ Qualitative case study (10 largest gaps)
5. ❌ Literature: confirm 6 is enough or add 1–2
6. 🟡 Data gaps: original Football-Data files (closing odds, 28 missing matches) — or
   report as limitation

## Part 2: slides checklist (7 min, `Abdurahman_CS251_FinalPresentation.pdf`)

| Slide | Content / source | Status |
| --- | --- | --- |
| Title | title, name, course, date | ❌ |
| Problem, gap & hypothesis | gap from lit §1; H1–H4 short | ❌ |
| Literature context | 6 sources as one-line cues | ❌ |
| Method, data & architecture | workflow diagram, 1,692 matches, variables, RPS | ❌ (diagram missing) |
| Results / demo | RPS bar chart, per-season table; demo = run `elo.py` or `dixon_coles.py` | 🟡 numbers ready, chart missing |
| Limitations & next steps | data gaps, partial xG | ❌ |

- Max 5–7 words per bullet; no script reading
- Prepare 1–2 questions for classmates

## Part 3: repo checklist

| Requirement | In repo? |
| --- | --- |
| Public GitHub repo | 🟡 check repo visibility before submission |
| `README.md` with exact setup + run commands | ✅ |
| `.gitignore` | ✅ |
| `requirements.txt` (pinned) | ✅ |
| `src/` | ✅ |
| `data/` or download script | ✅ raw CSVs in `data/raw/`; xG via `src/fetch_apifootball.py` |
| `tests/` | ✅ 6 test files |
| Reproduce reported results from README | 🟡 yes for Elo/DC; Model C + final test not yet |
| Credit libraries / AI use | ✅ AI use section in README; library credits could be added |
| CI workflow (not required) | ❌ optional |
