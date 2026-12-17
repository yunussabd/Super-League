"""
Step 4 - Dixon-Coles goals model (Model B), following Dixon & Coles (1997).

How it works
  1. Every team has an attack and a defence strength, and there is one home-advantage term.
     Home goals ~ Poisson(lam), away goals ~ Poisson(mu), with
         log lam = home + attack[home team] + defence[away team]
         log mu  =        attack[away team] + defence[home team]
     (a higher defence value means the team concedes more).
  2. Dixon and Coles' correction tau (parameter rho) adjusts the probabilities of
     the low scores 0-0, 1-0, 0-1 and 1-1, which plain Poisson gets wrong.
  3. Recent matches count more: a match played t days before the fit gets weight
     exp(-xi * t). The parameters are fitted by weighted maximum likelihood.
  4. The model is refitted before every round (every calendar week) on all matches
     played BEFORE that round, so no forecast uses its own result.
  5. The score probabilities are summed into home win / draw / away win.

Versions (the second independent variable of the project)
  goals          team strengths from goals only
  goals + SoT    the same model is also fitted to shots on target; expected shots on
                 target are turned into expected goals with the league's conversion
                 rate and blended with the goals model:
                     lam = (1 - w) * lam_goals + w * conversion * lam_shots_on_target
  goals + xG     the same blend with expected goals. It only runs when
                 data/private/matches_xg.csv exists (built by src/merge_xg.py from
                 FootyStats or API-Football files); that data is licensed and kept
                 locally (see README). Rounds with fewer than MIN_EXTRA past matches
                 with xG (the free API-Football plan starts in 2022/23) use goals.

The decay xi and the blend weight w are tuned with the same rolling origin as Elo:
predict 2022/23 from 2021/22, predict 2023/24 from 2021/22-2022/23, and so on.
2025/26 is the locked test season and is NOT predicted here.

    python src/dixon_coles.py

Output:
    results/dc_tuning.csv           RPS for every combination of settings tried
    results/dc_validation.csv       best versions vs Elo vs bookmaker vs naive, per season
    results/dc_predictions.csv      probabilities of every version for every validation match
    results/dc_team_strengths.csv   attack and defence at the end of 2024/25 (goals model)
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson, ttest_rel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import rps  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)

DATA = Path("data/processed/matches.csv")
XG_DATA = Path("data/private/matches_xg.csv")   # matches.csv + home_xg/away_xg, local only
OUT = Path("results")
TEST_SEASON = "2025/26"
MAX_GOALS = 10      # score grid 0..10 for each team; more than 10 goals never happens
SEED = 42
MIN_EXTRA = 100     # past matches with shots on target / xG needed before that input is used

# settings to try (grid search)
XI = [0.0, 0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.015]   # time decay per day (0.002 -> half-life of about 1 year)
BLEND = [0.0, 0.25, 0.5, 0.75, 1.0]      # weight of shots on target (or xG); 0 = goals only

# input sets: name -> (home column, away column) used next to goals
INPUTS = {"sot": ("home_sot", "away_sot"), "xg": ("home_xg", "away_xg")}


# ------------------------------------------------------------------ 1. the model
def tau(x, y, lam, mu, rho):
    """Dixon-Coles correction for low scores. Equals 1 for every score above 1-1."""
    x, y = np.asarray(x), np.asarray(y)
    out = np.ones(np.broadcast(x, y, lam, mu).shape)
    out = np.where((x == 0) & (y == 0), 1 - lam * mu * rho, out)
    out = np.where((x == 0) & (y == 1), 1 + lam * rho, out)
    out = np.where((x == 1) & (y == 0), 1 + mu * rho, out)
    out = np.where((x == 1) & (y == 1), 1 - rho, out)
    return out


def neg_log_likelihood(params, hi, ai, x, y, w, n_teams, low_score=True):
    """Weighted negative log-likelihood and its gradient.

    params = attack (n_teams), defence (n_teams), home, rho.
    hi, ai = team index of the home and away side; x, y = home and away counts.
    A penalty keeps the attack values summing to 0, so the model is identified.
    Counts may be non-integer (xG): the log-factorial term is constant and left out.
    """
    att, dfc = params[:n_teams], params[n_teams:2 * n_teams]
    home, rho = params[-2], (params[-1] if low_score else 0.0)
    log_lam = home + att[hi] + dfc[ai]
    log_mu = att[ai] + dfc[hi]
    lam, mu = np.exp(log_lam), np.exp(log_mu)

    ll = x * log_lam - lam + y * log_mu - mu
    g_lam = x - lam                       # d ll / d log lam
    g_mu = y - mu                         # d ll / d log mu
    g_rho = 0.0
    if low_score:
        t = np.clip(tau(x, y, lam, mu, rho), 1e-10, None)
        ll = ll + np.log(t)
        s00, s01 = (x == 0) & (y == 0), (x == 0) & (y == 1)
        s10, s11 = (x == 1) & (y == 0), (x == 1) & (y == 1)
        g_lam = g_lam + np.where(s00, -lam * mu * rho / t, 0) + np.where(s01, lam * rho / t, 0)
        g_mu = g_mu + np.where(s00, -lam * mu * rho / t, 0) + np.where(s10, mu * rho / t, 0)
        g_rho = np.sum(w * (np.where(s00, -lam * mu / t, 0) + np.where(s01, lam / t, 0)
                            + np.where(s10, mu / t, 0) + np.where(s11, -1 / t, 0)))

    g_lam, g_mu = w * g_lam, w * g_mu
    grad = np.zeros_like(params)
    grad[:n_teams] = (np.bincount(hi, g_lam, n_teams) + np.bincount(ai, g_mu, n_teams))
    grad[n_teams:2 * n_teams] = (np.bincount(ai, g_lam, n_teams) + np.bincount(hi, g_mu, n_teams))
    grad[-2] = g_lam.sum()
    grad[-1] = g_rho

    penalty = att.sum() ** 2
    grad[:n_teams] -= 2 * att.sum()
    return -(np.sum(w * ll) - penalty), -grad


def fit(matches, home_col, away_col, xi=0.0, as_of=None, low_score=True):
    """Fit attack, defence, home advantage (and rho) on past matches.

    matches : DataFrame with date, home, away and the two count columns
    as_of   : date of the fit; a match played t days earlier gets weight exp(-xi * t)
    Returns a dict with the fitted values.
    """
    m = matches.dropna(subset=[home_col, away_col])
    teams = sorted(set(m.home) | set(m.away))
    idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    hi = m.home.map(idx).to_numpy()
    ai = m.away.map(idx).to_numpy()
    x = m[home_col].to_numpy(float)
    y = m[away_col].to_numpy(float)
    as_of = m.date.max() if as_of is None else pd.Timestamp(as_of)
    w = np.exp(-xi * (as_of - m.date).dt.days.to_numpy(float))
    w = w / w.mean()

    start = np.zeros(2 * n + 2)
    start[-2] = np.log(max(x.mean(), 1e-3) / max(y.mean(), 1e-3))   # home advantage
    start[:n] = 0.0
    start[n:2 * n] = np.log(max(y.mean(), 1e-3))                      # average scoring level
    bounds = [(None, None)] * (2 * n + 1) + [(-0.2, 0.2) if low_score else (0.0, 0.0)]
    res = minimize(neg_log_likelihood, start, jac=True, method="L-BFGS-B", bounds=bounds,
                   args=(hi, ai, x, y, w, n, low_score))
    p = res.x
    return {"teams": teams, "attack": dict(zip(teams, p[:n])), "defence": dict(zip(teams, p[n:2 * n])),
            "home": p[-2], "rho": p[-1] if low_score else 0.0, "converged": res.success,
            "rate": np.sum(w * (x + y)) / len(x) / 2 / np.mean(w)}


def expected(model, home, away, newcomer=(0.0, 0.0)):
    """Expected counts (lam, mu) for one match. Teams the model has never seen get
    the `newcomer` attack and defence (see newcomer_strength)."""
    ah, dh = (model["attack"][home], model["defence"][home]) if home in model["attack"] else newcomer
    aa, da = (model["attack"][away], model["defence"][away]) if away in model["attack"] else newcomer
    return np.exp(model["home"] + ah + da), np.exp(aa + dh)


def newcomer_strength(model, prev_teams, cur_teams):
    """Promoted teams start like the teams that were relegated (as in the Elo model)."""
    left = [t for t in prev_teams - cur_teams if t in model["attack"]]
    if not left:
        return 0.0, 0.0
    return (float(np.mean([model["attack"][t] for t in left])),
            float(np.mean([model["defence"][t] for t in left])))


def outcome_probs(lam, mu, rho):
    """Home win, draw, away win probabilities from the corrected score grid."""
    goals = np.arange(MAX_GOALS + 1)
    grid = np.outer(poisson.pmf(goals, lam), poisson.pmf(goals, mu))
    grid = grid * tau(goals[:, None], goals[None, :], lam, mu, rho)
    grid = grid / grid.sum()
    return np.tril(grid, -1).sum(), np.trace(grid), np.triu(grid, 1).sum()


# ------------------------------------------------------------------ 2. rolling-origin forecasts
def rounds(dates):
    """Refit points: the first day of each calendar week (Monday) with matches."""
    return dates.dt.to_period("W-SUN").dt.start_time


def forecast_season(df, season, xi, extra=None, min_extra=MIN_EXTRA):
    """Expected goals (and expected extra counts) for every match of one season.

    Before each round the models are fitted on all matches played before that round.
    Returns a DataFrame with match_id, lam, mu, rho and, with `extra`, the expected
    extra counts and the goals-per-extra conversion rate. While fewer than `min_extra`
    past matches have the extra input, the goals forecast is used in its place.
    """
    cur = df[df.season == season]
    prev_season = max(s for s in df.season.unique() if s < season)
    prev_teams = set(df[df.season == prev_season].home)
    cur_teams = set(cur.home) | set(cur.away)
    out = []
    for start, games in cur.groupby(rounds(cur.date)):
        past = df[df.date < start]
        g = fit(past, "home_goals", "away_goals", xi=xi, as_of=start)
        g_new = newcomer_strength(g, prev_teams, cur_teams)
        # too little history for the extra input (e.g. xG only from 2022/23 on): use goals instead
        use_extra = extra and past[list(INPUTS[extra])].notna().all(axis=1).sum() >= min_extra
        if use_extra:
            e = fit(past, *INPUTS[extra], xi=xi, as_of=start, low_score=False)
            e_new = newcomer_strength(e, prev_teams, cur_teams)
            conversion = g["rate"] / e["rate"]
        for m in games.itertuples(index=False):
            lam, mu = expected(g, m.home, m.away, g_new)
            row = {"match_id": m.match_id, "lam": lam, "mu": mu, "rho": g["rho"]}
            if use_extra:
                el, em = expected(e, m.home, m.away, e_new)
                row.update({"extra_lam": el, "extra_mu": em, "conversion": conversion})
            elif extra:
                row.update({"extra_lam": lam, "extra_mu": mu, "conversion": 1.0})
            out.append(row)
    return pd.DataFrame(out)


def blend_probs(f, w):
    """Outcome probabilities after blending goals with the extra input at weight w."""
    lam, mu = f.lam.to_numpy(), f.mu.to_numpy()
    if w > 0:
        lam = (1 - w) * lam + w * f.conversion.to_numpy() * f.extra_lam.to_numpy()
        mu = (1 - w) * mu + w * f.conversion.to_numpy() * f.extra_mu.to_numpy()
    return np.array([outcome_probs(a, b, r) for a, b, r in zip(lam, mu, f.rho)])


def bootstrap_ci(diff, n=2000, seed=SEED):
    """95% bootstrap confidence interval of a mean paired difference."""
    rng = np.random.default_rng(seed)
    means = rng.choice(diff, size=(n, len(diff)), replace=True).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def main():
    source = XG_DATA if XG_DATA.exists() else DATA
    print(f"Reading {source}")
    df = pd.read_csv(source, parse_dates=["date"]).sort_values(["date", "match_id"]).reset_index(drop=True)
    seasons = sorted(df.season.unique())
    val_seasons = [s for s in seasons[1:] if s != TEST_SEASON]   # first season is warm-up only
    train = df[df.season != TEST_SEASON].reset_index(drop=True)  # the test season is never touched
    extras = [k for k, cols in INPUTS.items() if set(cols) <= set(df.columns)]
    if "xg" not in extras:
        print("No home_xg / away_xg columns: the goals + xG version is skipped (run src/merge_xg.py first).")
    val = train[train.season.isin(val_seasons)].set_index("match_id")
    print(f"Tuning on {', '.join(val_seasons)} ({len(val)} matches); {TEST_SEASON} stays locked.\n")

    # --- grid search: xi for every version, blend weight for goals + extra input
    rows, forecasts = [], {}
    for xi in XI:
        for extra in extras:
            f = pd.concat([forecast_season(train, s, xi, extra) for s in val_seasons], ignore_index=True)
            forecasts[(xi, extra)] = f
            res = val.loc[f.match_id, "result"].to_numpy()
            for w in BLEND:
                score = rps(blend_probs(f, w), res).mean()
                rows.append({"input": "goals" if w == 0 else f"goals+{extra}", "xi": xi, "blend": w, "rps": score})
            print(f"  xi={xi:<6} {extra}: goals only {rows[-len(BLEND)]['rps']:.4f}, "
                  f"best blend {min(r['rps'] for r in rows[-len(BLEND):]):.4f}")
    tuning = (pd.DataFrame(rows).drop_duplicates(["input", "xi", "blend"])
              .sort_values("rps").reset_index(drop=True))
    best = {inp: tuning[tuning.input == inp].iloc[0] for inp in tuning.input.unique()}
    for inp, b in best.items():
        print(f"\nBest {inp}: xi={b.xi}, blend={b.blend} -> mean RPS {b.rps:.4f}")

    # --- best versions: per-season comparison with Elo, the bookmaker and the naive forecast
    m = val[["season", "result", "p_home", "p_draw", "p_away"]].copy()
    names = []
    for inp, b in sorted(best.items(), key=lambda kv: len(kv[0])):
        extra = extras[0] if inp == "goals" else inp.split("+")[1]
        f = forecasts[(b.xi, extra)].set_index("match_id").loc[m.index]
        p = blend_probs(f, b.blend)
        name = "dc_" + inp.replace("goals+", "")
        names.append(name)
        m[[f"{name}_p_home", f"{name}_p_draw", f"{name}_p_away"]] = p
        m[f"{name}_rps"] = rps(p, m.result)
        if inp == "goals":
            m[["dc_lam", "dc_mu"]] = f[["lam", "mu"]].to_numpy()
    m["book_rps"] = rps(m[["p_home", "p_draw", "p_away"]].to_numpy(), m.result)
    naive = pd.Series(index=m.index, dtype=float)
    for s in val_seasons:  # naive: home/draw/away rates of earlier seasons
        rates = train[train.season < s].result.value_counts(normalize=True)
        cur = m.season == s
        naive[cur] = rps(np.tile([rates["H"], rates["D"], rates["A"]], (cur.sum(), 1)), m.result[cur])
    m["naive_rps"] = naive
    cols = [f"{n}_rps" for n in names]
    elo_file = OUT / "elo_predictions.csv"
    if elo_file.exists():
        m["elo_rps"] = pd.read_csv(elo_file).set_index("match_id").loc[m.index, "elo_rps"]
        cols.append("elo_rps")
    else:
        print("results/elo_predictions.csv not found: run src/elo.py first to compare with Elo.")
    cols += ["book_rps", "naive_rps"]

    table = m.groupby("season")[cols].mean()
    table.loc["all validation"] = m[cols].mean()
    table["matches"] = list(m.groupby("season").size()) + [len(m)]
    print("\nRPS per season (lower = better):\n", table.round(4).to_string(), sep="")
    for n in names:
        gap = (m[f"{n}_rps"] - m.book_rps).to_numpy()
        lo, hi = bootstrap_ci(gap)
        p = ttest_rel(m[f"{n}_rps"], m.book_rps).pvalue
        print(f"Gap {n} - bookmaker: {gap.mean():+.4f} (95% bootstrap CI {lo:+.4f} to {hi:+.4f}; "
              f"paired t-test p = {p:.3f})")
    if "dc_sot_rps" in m:
        gap = (m.dc_sot_rps - m.dc_goals_rps).to_numpy()
        lo, hi = bootstrap_ci(gap)
        print(f"Gap goals+SoT - goals only: {gap.mean():+.4f} (95% bootstrap CI {lo:+.4f} to {hi:+.4f})")

    # --- team strengths at the end of the last validation season (goals model, best xi)
    last = train[train.season == val_seasons[-1]]
    g = fit(train, "home_goals", "away_goals", xi=best["goals"].xi, as_of=last.date.max())
    teams = sorted(set(last.home))
    strengths = pd.DataFrame({"attack": [g["attack"][t] for t in teams],
                              "defence": [g["defence"][t] for t in teams]}, index=teams)
    strengths["net"] = strengths.attack - strengths.defence
    strengths = strengths.sort_values("net", ascending=False).round(3)
    print(f"\nHome advantage {g['home']:+.3f}, rho {g['rho']:+.3f}. "
          f"Top 5 at the end of {val_seasons[-1]}:\n", strengths.head().to_string(), sep="")

    # --- save
    OUT.mkdir(exist_ok=True)
    tuning.round(5).to_csv(OUT / "dc_tuning.csv", index=False)
    table.round(4).to_csv(OUT / "dc_validation.csv")
    m.reset_index().to_csv(OUT / "dc_predictions.csv", index=False)
    strengths.to_csv(OUT / "dc_team_strengths.csv", index_label="team")
    print(f"\nSaved dc_tuning.csv, dc_validation.csv, dc_predictions.csv, dc_team_strengths.csv in {OUT}")


if __name__ == "__main__":
    main()
