"""Who buys BECAUSE of the campaign - not who buys anyway.

A propensity model answers "who is likely to convert". Marketing mails those people and
books the revenue as campaign performance. Most of it would have happened regardless:
the model found the people who were going to buy, not the people the email changed.

Uplift modelling answers the question the budget actually turns on - **how much does
contacting this person change their behaviour** - and it needs a randomised experiment
to be identified at all. This dataset has one: 64,000 customers randomly assigned to a
men's email, a women's email, or nothing.

The evaluation here is deliberately conservative. Uplift is a difference of differences,
so its standard error is large, and a single train/test split will happily show a
ranking that is pure noise. Every number below is the mean over N_SPLITS independent
splits with a bootstrap confidence interval, and every strategy is compared to random
targeting on the *same* split (paired), because that is the only comparison that
answers "is this model worth deploying".
"""
from __future__ import annotations

import json, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUTCOME = "visit"          # richer signal than conversion at this sample size
N_SPLITS = 40
TEST_SIZE = 0.35
BINS = 20
DEPTHS = (0.1, 0.2, 0.4, 0.6)

FEATS = ["recency", "history", "mens", "womens", "zip_code", "newbie",
         "channel", "history_segment"]
KW = dict(max_iter=250, learning_rate=0.06, max_leaf_nodes=24, random_state=0)


def load() -> pd.DataFrame:
    d = pd.read_csv(ROOT / "data" / "hillstrom.csv")
    d = d[d.segment.isin(["Mens E-Mail", "No E-Mail"])].copy()
    d["treated"] = (d.segment == "Mens E-Mail").astype(int)
    d["zip_code"] = d.zip_code.astype("category").cat.codes
    d["channel"] = d.channel.astype("category").cat.codes
    d["history_segment"] = d.history_segment.str[0].astype(int)
    return d


# ── metrics ──────────────────────────────────────────────────────────────────
def qini_curve(y: np.ndarray, t: np.ndarray, score: np.ndarray, bins: int = BINS):
    """Cumulative incremental outcomes as you mail down a ranked list.

    At each depth: (responders among treated) - (responders among control, rescaled
    to the treated count at that depth). Expressed in incremental visits.
    """
    order = np.argsort(-score, kind="stable")
    y, t = y[order], t[order]
    n = len(y)
    xs, ys = [0.0], [0.0]
    for k in range(1, bins + 1):
        m = int(n * k / bins)
        yt, yc = y[:m][t[:m] == 1], y[:m][t[:m] == 0]
        inc = ys[-1] if (len(yt) == 0 or len(yc) == 0) else \
            float(yt.sum() - yc.sum() * (len(yt) / len(yc)))
        xs.append(k / bins); ys.append(inc)
    return np.array(xs), np.array(ys)


def qini_coefficient(xs: np.ndarray, ys: np.ndarray) -> float:
    """Area between the Qini curve and the random-targeting diagonal.

    The raw area under a Qini curve is dominated by the overall treatment effect, so
    even random targeting scores highly on it. The coefficient strips that out: it is
    zero for a ranking that carries no uplift signal, and negative for one that is
    actively worse than mailing at random.
    """
    diag = ys[-1] * xs
    return float(np.trapz(ys - diag, xs))


def incremental_at(y, t, score, depth) -> float:
    k = int(len(y) * depth)
    o = np.argsort(-score, kind="stable")[:k]
    a, b = y[o][t[o] == 1], y[o][t[o] == 0]
    if len(b) == 0:
        return float("nan")
    return float(a.sum() - b.sum() * (len(a) / len(b)))


def boot_ci(v: np.ndarray, reps: int = 4000, seed: int = 0):
    v = np.asarray(v, float)
    rs = np.random.RandomState(seed)
    draws = v[rs.randint(0, len(v), (reps, len(v)))].mean(1)
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


# ── learners ─────────────────────────────────────────────────────────────────
def fit_strategies(Xtr, ytr, ttr, Xte, seed: int):
    """Three ways of deciding who to mail, plus the baseline that costs nothing."""
    # T-learner: a separate model per arm, uplift is the gap between them.
    m_t = HistGradientBoostingClassifier(**KW).fit(Xtr[ttr == 1], ytr[ttr == 1])
    m_c = HistGradientBoostingClassifier(**KW).fit(Xtr[ttr == 0], ytr[ttr == 0])
    t_learner = m_t.predict_proba(Xte)[:, 1] - m_c.predict_proba(Xte)[:, 1]

    # S-learner: one model, treatment as a feature. Trades the T-learner's split
    # sample for a regulariser that can shrink the treatment interaction to nothing.
    Xs = pd.concat([Xtr.assign(treated=ttr)], axis=0)
    m_s = HistGradientBoostingClassifier(**KW).fit(Xs, ytr)
    s_learner = (m_s.predict_proba(Xte.assign(treated=1))[:, 1]
                 - m_s.predict_proba(Xte.assign(treated=0))[:, 1])

    # Propensity: the strategy almost every campaign actually ships.
    propensity = HistGradientBoostingClassifier(**KW).fit(Xtr, ytr).predict_proba(Xte)[:, 1]

    return {"t_learner": t_learner, "s_learner": s_learner,
            "propensity": propensity,
            "random": np.random.RandomState(seed).rand(len(Xte))}


def main() -> None:
    d = load()
    y_all = d[OUTCOME].to_numpy()
    t_all = d["treated"].to_numpy()
    X_all = d[FEATS]

    out: dict = {"n": int(len(d)), "outcome": OUTCOME, "n_splits": N_SPLITS,
                 "test_size": TEST_SIZE, "features": FEATS,
                 "n_treated": int(t_all.sum()), "n_control": int((1 - t_all).sum())}

    # ── the experiment itself: is there anything to target? ──────────────────
    p_t, p_c = y_all[t_all == 1].mean(), y_all[t_all == 0].mean()
    se = float(np.sqrt(p_t * (1 - p_t) / (t_all == 1).sum()
                       + p_c * (1 - p_c) / (t_all == 0).sum()))
    out["ate"] = {"treated_rate": round(float(p_t), 5), "control_rate": round(float(p_c), 5),
                  "absolute_uplift": round(float(p_t - p_c), 5),
                  "relative_uplift_pct": round(float((p_t / p_c - 1) * 100), 2),
                  "std_err": round(se, 5), "z": round(float((p_t - p_c) / se), 2),
                  "ci95": [round(float(p_t - p_c - 1.96 * se), 5),
                           round(float(p_t - p_c + 1.96 * se), 5)]}

    names = ["t_learner", "s_learner", "propensity", "random"]
    qc = {k: [] for k in names}                       # Qini coefficient per split
    inc = {k: {dp: [] for dp in DEPTHS} for k in names}
    curves = {k: [] for k in names}
    dec_pred = {k: [] for k in names}                 # decile tables, pooled
    dec_act = {k: [] for k in names}

    for s in range(N_SPLITS):
        Xtr, Xte, ytr, yte, ttr, tte = train_test_split(
            X_all, y_all, t_all, test_size=TEST_SIZE, random_state=s, stratify=t_all)
        scores = fit_strategies(Xtr, ytr, ttr, Xte, seed=s)
        for k, sc in scores.items():
            xs, ys = qini_curve(yte, tte, sc)
            qc[k].append(qini_coefficient(xs, ys))
            curves[k].append(ys)
            for dp in DEPTHS:
                inc[k][dp].append(incremental_at(yte, tte, sc, dp))
            # decile calibration, same binning every split so they can be pooled
            dec = pd.qcut(pd.Series(sc).rank(method="first"), 10, labels=False)
            pr, ac = np.full(10, np.nan), np.full(10, np.nan)
            for g in range(10):
                m = (dec == g).to_numpy()
                a, b = yte[m & (tte == 1)], yte[m & (tte == 0)]
                if len(a) >= 30 and len(b) >= 30:
                    pr[g] = sc[m].mean()
                    ac[g] = a.mean() - b.mean()
            dec_pred[k].append(pr); dec_act[k].append(ac)
        print(f"  split {s + 1}/{N_SPLITS}", end="\r", flush=True)
    print()

    # ── strategy comparison, with CIs and paired tests against random ────────
    strat = {}
    for k in names:
        lo, hi = boot_ci(qc[k])
        row = {"qini_coefficient": round(float(np.mean(qc[k])), 2),
               "qini_ci95": [round(lo, 2), round(hi, 2)]}
        for dp in DEPTHS:
            v = np.array(inc[k][dp]); l, h = boot_ci(v)
            row[f"incremental_visits_at_{int(dp * 100)}pct"] = {
                "mean": round(float(v.mean()), 1), "ci95": [round(l, 1), round(h, 1)]}
        if k != "random":
            dq = np.array(qc[k]) - np.array(qc["random"])      # paired, same split
            l, h = boot_ci(dq)
            row["qini_vs_random"] = {"mean_diff": round(float(dq.mean()), 2),
                                     "ci95": [round(l, 2), round(h, 2)],
                                     "beats_random": bool(l > 0),
                                     "splits_won": int((dq > 0).sum()),
                                     "of_splits": N_SPLITS}
        strat[k] = row
    out["strategies"] = strat

    # ── does the T-learner's ranking reproduce in realised uplift? ───────────
    pr = np.nanmean(np.vstack(dec_pred["t_learner"]).reshape(N_SPLITS, 10), axis=0)
    A = np.vstack(dec_act["t_learner"]).reshape(N_SPLITS, 10)
    ac = np.nanmean(A, axis=0)
    ase = np.nanstd(A, axis=0, ddof=1) / np.sqrt(np.sum(~np.isnan(A), axis=0))
    out["deciles"] = [
        {"decile": i + 1, "predicted_uplift": round(float(pr[i]), 5),
         "actual_uplift": round(float(ac[i]), 5),
         "actual_se": round(float(ase[i]), 5),
         "actual_ci95": [round(float(ac[i] - 1.96 * ase[i]), 5),
                         round(float(ac[i] + 1.96 * ase[i]), 5)]}
        for i in range(10)]
    ok = ~np.isnan(pr) & ~np.isnan(ac)
    out["decile_calibration"] = {
        "pearson_pred_vs_actual": round(float(np.corrcoef(pr[ok], ac[ok])[0, 1]), 3),
        "spearman_pred_vs_actual": round(float(pd.Series(pr[ok]).corr(
            pd.Series(ac[ok]), method="spearman")), 3),
        "top_decile_predicted": round(float(pr[-1]), 5),
        "top_decile_actual": round(float(ac[-1]), 5),
        "bottom_decile_predicted": round(float(pr[0]), 5),
        "bottom_decile_actual": round(float(ac[0]), 5),
        "top_minus_bottom_actual": round(float(ac[-1] - ac[0]), 5)}

    # ── sleeping dogs: anyone the email actively puts off? ───────────────────
    sig_neg = [i + 1 for i in range(10)
               if not np.isnan(ac[i]) and ac[i] + 1.96 * ase[i] < 0]
    out["sleeping_dogs"] = {
        "deciles_significantly_negative": sig_neg,
        "deciles_point_estimate_negative": [i + 1 for i in range(10)
                                            if not np.isnan(ac[i]) and ac[i] < 0],
        "worst_decile_actual_uplift": round(float(np.nanmin(ac)), 5)}

    # ── WHY does propensity beat predicted uplift? ───────────────────────────
    # Hypothesis: the email acts closer to multiplicatively than additively, so
    # absolute uplift grows with baseline propensity. If so, ranking by propensity
    # is a cheap, low-variance proxy for ranking by uplift - and the T-learner is
    # paying a large variance cost to recover a much smaller spread.
    # Baseline is fit on the CONTROL arm only, so it is the untreated rate and
    # carries none of the treatment effect.
    B, U, R = [], [], []
    for s in range(N_SPLITS):
        Xtr, Xte, ytr, yte, ttr, tte = train_test_split(
            X_all, y_all, t_all, test_size=TEST_SIZE, random_state=s, stratify=t_all)
        base = (HistGradientBoostingClassifier(**KW)
                .fit(Xtr[ttr == 0], ytr[ttr == 0]).predict_proba(Xte)[:, 1])
        dec = pd.qcut(pd.Series(base).rank(method="first"), 10, labels=False).to_numpy()
        b_, u_, r_ = np.full(10, np.nan), np.full(10, np.nan), np.full(10, np.nan)
        for g in range(10):
            m = dec == g
            a, c = yte[m & (tte == 1)], yte[m & (tte == 0)]
            if len(a) >= 30 and len(c) >= 30 and c.mean() > 0:
                b_[g] = c.mean(); u_[g] = a.mean() - c.mean()
                r_[g] = a.mean() / c.mean() - 1
        B.append(b_); U.append(u_); R.append(r_)
    base_m = np.nanmean(np.vstack(B), 0)
    up_m = np.nanmean(np.vstack(U), 0)
    rel_m = np.nanmean(np.vstack(R), 0)
    up_se = np.nanstd(np.vstack(U), 0, ddof=1) / np.sqrt(N_SPLITS)
    out["mechanism"] = {
        "by_baseline_decile": [
            {"decile": i + 1, "baseline_rate": round(float(base_m[i]), 5),
             "absolute_uplift": round(float(up_m[i]), 5),
             "absolute_se": round(float(up_se[i]), 5),
             "relative_uplift_pct": round(float(rel_m[i] * 100), 2)} for i in range(10)],
        "corr_baseline_vs_absolute_uplift": round(float(np.corrcoef(base_m, up_m)[0, 1]), 3),
        "corr_baseline_vs_relative_uplift": round(float(np.corrcoef(base_m, rel_m)[0, 1]), 3),
        "baseline_spread_x": round(float(base_m.max() / base_m.min()), 2),
        "absolute_uplift_spread_x": round(float(up_m.max() / up_m.min()), 2),
        "relative_uplift_range_pct": [round(float(rel_m.min() * 100), 1),
                                      round(float(rel_m.max() * 100), 1)]}

    # ── how much signal could this experiment even detect? ───────────────────
    n_dec = int(len(y_all) * TEST_SIZE / 10 / 2)   # per arm, per decile
    mde = float(2.8 * np.sqrt(2 * p_c * (1 - p_c) / n_dec))  # 80% power, alpha .05
    out["power"] = {
        "n_per_arm_per_decile": n_dec,
        "mde_per_decile_single_split": round(mde, 4),
        "mde_per_decile_pooled": round(mde / np.sqrt(N_SPLITS), 4),
        "ate_for_reference": round(float(p_t - p_c), 5)}

    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "results.json").write_text(json.dumps(out, indent=2))
    np.savez(ROOT / "docs" / "_curves.npz",
             xs=np.linspace(0, 1, BINS + 1),
             **{k: np.vstack(curves[k]) for k in names},
             dec_pred=np.vstack(dec_pred["t_learner"]).reshape(N_SPLITS, 10),
             dec_act=A,
             base_m=base_m, up_m=up_m, rel_m=rel_m, up_se=up_se)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
