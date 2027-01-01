"""
Step 5 - Model C: bookmaker odds combined with my own model, and the paired tests.

How it works
  1. The inputs are forecasts made before kick-off: the bookmaker's fair probabilities
     and the probabilities of Model A (Elo) and/or Model B (goals + shots on target).
     Home and away probabilities are used; the draw is left out because the three sum to 1.
  2. An ordered logit model turns the inputs into home / draw / away probabilities.
     It is fitted on EARLIER seasons only (rolling origin).
  3. The training inputs must be real forecasts too, not values fitted on their own
     results. The first season with such forecasts is 2022/23, so it can only be used
     for training. Model C is scored on 2023/24 (trained on 2022/23) and on 2024/25
     (trained on 2022/23-2023/24).

Versions
  book_logit     bookmaker only, through the same ordered logit. This is the control: it
                 shows what refitting the odds does without any information from my models.
  c_elo          bookmaker + Elo
  c_sot          bookmaker + Dixon-Coles goals + shots on target
  c_elo_sot      bookmaker + both

  Main input form: probabilities, as planned. Robustness check: log(p_home / p_away).

Tests
  Paired tests   per-match RPS difference: paired t-test and 95% bootstrap confidence
                 interval (2,000 resamples, seed 42). Negative gap = better than the reference.
  Added value    likelihood-ratio test: does adding my model's probabilities to the
                 bookmaker-only logit improve the fit? This one is in-sample, on all
                 validation matches, so it supports the RPS comparison but does not replace it.

2025/26 is the locked test season and is NOT read or predicted here. The settings of
Elo and Dixon-Coles were tuned on 2022/23-2024/25, so all validation scores of my
models, Model C included, are slightly optimistic. Only the final test is free of that.

xG is not an input of Model C: it is missing for 2022/23 and 2025/26. If a local run of
dixon_coles.py added the goals + xG forecasts, their paired test is printed but not saved,
so the saved tables are the same with and without the licensed xG files.

    python src/elo.py            # first, if results/elo_predictions.csv is missing
    python src/dixon_coles.py    # first, if results/dc_predictions.csv is missing
    python src/model_c.py

Output:
    results/modelc_validation.csv    RPS per season, plus log loss and Brier score
    results/modelc_tests.csv         paired tests between the methods
    results/modelc_added_value.csv   likelihood-ratio tests
    results/modelc_predictions.csv   probabilities of every Model C version
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, ttest_rel
from statsmodels.miscmodels.ordinal_model import OrderedModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dixon_coles import TEST_SEASON, bootstrap_ci  # noqa: E402
from metrics import OUTCOMES, rps  # noqa: E402

OUT = Path("results")

# version -> forecasts used as inputs (column prefixes)
VERSIONS = {"book_logit": ["book"], "c_elo": ["book", "elo"], "c_sot": ["book", "dc_sot"],
            "c_elo_sot": ["book", "elo", "dc_sot"]}


def prob_columns(name):
    return [f"{name}_p_home", f"{name}_p_draw", f"{name}_p_away"]


def inputs(m, sources, form="probabilities"):
    """Input table of the logit. "probabilities" (main form): home and away probability of
    each source. "log-odds" (robustness check): log(p_home / p_away) of each source."""
    if form == "log-odds":
        return pd.DataFrame({s: np.log(m[f"{s}_p_home"] / m[f"{s}_p_away"]) for s in sources})
    return m[[f"{s}_p_{side}" for s in sources for side in ("home", "away")]]


# ------------------------------------------------------------------ 1. the model
def fit_logit(train, sources, form="probabilities"):
    """Ordered logit of the result (away < draw < home) on the forecasts in `sources`."""
    y = pd.Series(pd.Categorical(train.result, categories=["A", "D", "H"], ordered=True),
                  index=train.index)
    res = OrderedModel(y, inputs(train, sources, form), distr="logit").fit(
        method="bfgs", maxiter=500, disp=False)
    if not res.mle_retvals["converged"]:
        raise RuntimeError(f"ordered logit did not converge for {sources}")
    return res


def predict(res, matches, sources, form="probabilities"):
    """Probabilities in the order home win, draw, away win."""
    return np.asarray(res.predict(inputs(matches, sources, form)))[:, ::-1]


def rolling_forecasts(m, sources, form="probabilities"):
    """Forecast every season after the first one from a logit fitted on all earlier seasons."""
    if TEST_SEASON in set(m.season):
        raise ValueError(f"{TEST_SEASON} is locked and must not be used here")
    parts = []
    for s in sorted(m.season.unique())[1:]:
        res = fit_logit(m[m.season < s], sources, form)
        cur = m[m.season == s]
        parts.append(pd.DataFrame(predict(res, cur, sources, form), index=cur.index))
    return pd.concat(parts)


# ------------------------------------------------------------------ 2. scores and tests
def log_loss(probs, results):
    probs = np.asarray(probs, float)
    return -np.log(probs[np.arange(len(probs)), [OUTCOMES.index(r) for r in results]])


def brier(probs, results):
    actual = np.eye(3)[[OUTCOMES.index(r) for r in results]]
    return ((np.asarray(probs, float) - actual) ** 2).sum(axis=1)


def paired_test(m, method, reference, sample):
    gap = (m[f"{method}_rps"] - m[f"{reference}_rps"]).to_numpy()
    lo, hi = bootstrap_ci(gap)
    t = ttest_rel(m[f"{method}_rps"], m[f"{reference}_rps"])
    return {"sample": sample, "method": method, "reference": reference, "matches": len(m),
            "gap": gap.mean(), "ci_low": lo, "ci_high": hi, "t": t.statistic, "p_value": t.pvalue}


def added_value(m, sources, form="probabilities"):
    """Likelihood-ratio test of bookmaker + my model against the bookmaker alone."""
    small, big = fit_logit(m, ["book"], form), fit_logit(m, sources, form)
    stat, df = 2 * (big.llf - small.llf), len(big.params) - len(small.params)
    return {"form": form, "added": "+".join(sources[1:]), "matches": len(m), "lr": stat, "df": df,
            "p_value": chi2.sf(stat, df)}


def load_forecasts():
    """One row per validation match with the forecasts of all earlier steps."""
    elo = pd.read_csv(OUT / "elo_predictions.csv").set_index("match_id")
    dc = pd.read_csv(OUT / "dc_predictions.csv").set_index("match_id")
    if set(elo.index) != set(dc.index) or not (elo.result == dc.result.loc[elo.index]).all():
        raise ValueError("Elo and Dixon-Coles files hold different matches: rerun both scripts")
    m = dc.rename(columns={"p_home": "book_p_home", "p_draw": "book_p_draw", "p_away": "book_p_away"})
    m = m.join(elo[prob_columns("elo")])
    return m[m.season != TEST_SEASON].sort_index()


def main():
    m = load_forecasts()
    seasons = sorted(m.season.unique())
    print(f"Model C trains from {seasons[0]} and is scored on {', '.join(seasons[1:])}; "
          f"{TEST_SEASON} stays locked.")

    for name, sources in VERSIONS.items():
        p = rolling_forecasts(m, sources)
        m.loc[p.index, prob_columns(name)] = p.to_numpy()
        m.loc[p.index, f"{name}_rps"] = rps(p.to_numpy(), m.result.loc[p.index])
    scored = m[m.season > seasons[0]]

    # --- mean scores, all methods on the same matches
    methods = ["naive", "dc_goals", "dc_sot", "elo", "book", *VERSIONS]
    table = scored.groupby("season")[[f"{n}_rps" for n in methods]].mean().T
    table["all"] = scored[[f"{n}_rps" for n in methods]].mean()
    table.index = methods
    for n in methods[1:]:                      # the naive probabilities are not saved by step 4
        table.loc[n, "log_loss"] = log_loss(scored[prob_columns(n)], scored.result).mean()
        table.loc[n, "brier"] = brier(scored[prob_columns(n)], scored.result).mean()
    print(f"\nMean RPS on {len(scored)} matches (lower = better):\n", table.round(4).to_string(), sep="")

    # --- paired tests
    models = ["naive", "dc_goals", "dc_sot", "elo"]
    both = f"{seasons[1]}-{seasons[-1]}"
    rows = [paired_test(m, n, "book", f"{seasons[0]}-{seasons[-1]}") for n in models]
    rows += [paired_test(scored, n, "book", both) for n in models + list(VERSIONS)]
    rows += [paired_test(scored, n, "book_logit", both) for n in list(VERSIONS)[1:]]
    # robustness: the same tests with log-odds instead of probabilities as inputs
    check = scored.copy()
    for name, sources in VERSIONS.items():
        check[f"{name}_rps"] = rps(rolling_forecasts(m, sources, "log-odds").to_numpy(), check.result)
    extra = [paired_test(check, n, "book", both) for n in VERSIONS]
    extra += [paired_test(check, n, "book_logit", both) for n in list(VERSIONS)[1:]]
    tests = pd.DataFrame([{"form": "probabilities", **r} for r in rows]
                         + [{"form": "log-odds", **r} for r in extra])
    print("\nPaired tests (negative gap = better than the reference):\n",
          tests.round(4).to_string(index=False), sep="")
    if "dc_xg_rps" in m:
        x = paired_test(scored, "dc_xg", "book", both)
        print(f"\nGoals + xG (local data, not saved): RPS {scored.dc_xg_rps.mean():.4f}, gap to book "
              f"{x['gap']:+.4f} (95% CI {x['ci_low']:+.4f} to {x['ci_high']:+.4f}; p = {x['p_value']:.4f})")

    # --- added value
    lr = pd.DataFrame([added_value(m, s, form) for form in ("probabilities", "log-odds")
                       for s in list(VERSIONS.values())[1:]])
    print("\nLikelihood-ratio tests: what my model adds to the bookmaker (in-sample):\n",
          lr.round(4).to_string(index=False), sep="")

    # --- save
    table.round(4).to_csv(OUT / "modelc_validation.csv", index_label="method")
    tests.round(6).to_csv(OUT / "modelc_tests.csv", index=False)
    lr.round(4).to_csv(OUT / "modelc_added_value.csv", index=False)
    keep = ["season", "result"] + [c for n in VERSIONS for c in prob_columns(n) + [f"{n}_rps"]]
    scored[keep].round(6).to_csv(OUT / "modelc_predictions.csv")
    print(f"\nSaved modelc_validation.csv, modelc_tests.csv, modelc_added_value.csv, "
          f"modelc_predictions.csv in {OUT}")


if __name__ == "__main__":
    main()
