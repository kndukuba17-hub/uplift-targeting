# Uplift Targeting — who buys *because* of the campaign

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-T%20%2F%20S--learner-orange)
![Design](https://img.shields.io/badge/Randomised-42%2C613%20customers-green)
![Validation](https://img.shields.io/badge/40-independent%20splits-ff2e88)

A randomised email experiment on **42,613 customers**, used to answer the question a
marketing budget actually turns on: not *who will convert*, but **who converts only
because you contacted them**.

The headline result is a negative one, and it is the reason this repo exists:
**the uplift models — the theoretically correct tool — are beaten roughly 5× by a plain
propensity model.** Section 4 works out why, and the answer turns out to be a property of
the campaign rather than a bug in the code.

> **Data.** Kevin Hillstrom's *MineThatData* e-mail challenge: a real retailer's
> randomised trial, published openly in 2008. 64,000 customers were randomly assigned to a
> men's email, a women's email, or no email. This study uses the men's-email arm against
> the no-email control (42,613 customers), with **visit within two weeks** as the outcome.

---

## 1. Randomisation is what makes any of this possible

Uplift is a difference of *counterfactuals* — what someone did, minus what the same person
would have done untreated. You never observe both. A randomised control arm is the only
thing that makes the second half estimable, which is why this analysis could not be run on
ordinary campaign logs.

| | Visit rate | n |
|---|---:|---:|
| Mailed | **18.28%** | 21,307 |
| Control | 10.62% | 21,306 |
| **Average treatment effect** | **+7.66pp** (+72.1%) | z = 22.6 |

95% CI on the effect: **[+7.00pp, +8.32pp]**. The campaign works. The question is who to
spend the next budget on.

---

## 2. Why one train/test split would have published the wrong answer

The first version of this analysis used a single 65/35 split and found the uplift model
**losing to random targeting**. That result did not survive contact with a second split.

Uplift is a difference of two noisy rates, so its sampling error is large: across 40
independent splits the Qini coefficient of the T-learner ranges from clearly negative to
clearly positive. The grey band below is 40 runs of the *same* model on the *same* data.

![qini](images/qini_curves.png)

Every number in this README is therefore the **mean over 40 independent splits with a
bootstrap 95% CI**, and each strategy is compared to random targeting *on the same split*
(a paired comparison), because the split-to-split variance is larger than the gap between
two of the three strategies.

> Random targeting scores **−2.12, CI [−5.47, +1.46]** — a confidence interval covering
> zero, which is exactly what a metric with no bias should do on a ranking that carries no
> information. That is the sanity check that makes the rest of the table trustworthy.

---

## 3. The result: the naive model wins

**Qini coefficient** = incremental visits earned *above* what mailing at random would have
earned, at the same budget. Zero means the ranking is worthless; negative means it is
worse than a coin flip.

| Targeting strategy | Qini coefficient | 95% CI | Beat random on |
|---|---:|---:|---:|
| **Propensity** (rank by P(visit)) | **24.35** | [21.30, 27.54] | **39 / 40 splits** |
| S-learner (treatment as a feature) | 4.62 | [1.33, 7.57] | 25 / 40 splits |
| T-learner (one model per arm) | 4.12 | [0.13, 8.23] | 26 / 40 splits |
| Random | −2.12 | [−5.47, 1.46] | — |

![qini coefficient](images/qini_coefficient.png)

Both uplift learners do beat random — their CIs exclude zero — but only just, and they win
on little more than half of individual splits. The propensity model wins on 39 of 40 and
delivers about **five times** the incremental return.

### What that costs in units a campaign owner recognises

![budget](images/budget.png)

| Mailing budget | Propensity | T-learner | Random |
|---|---:|---:|---:|
| Top 10% | **81.7** | 68.3 | 54.4 |
| Top 20% | **142.0** | 128.0 | 111.7 |
| Top 40% | **255.8** | 241.0 | 223.8 |
| Top 60% | **368.7** | 340.7 | 335.3 |

*Incremental visits on a 14,915-customer test set.* At a 10% budget, propensity targeting
buys **50% more incremental visits than random** (81.7 vs 54.4) and 20% more than the
uplift model it is supposed to lose to.

---

## 4. Why — the effect is multiplicative, not additive

This is the part that turns a strange result into a usable one.

Split the test set by **untreated** visit rate (a model fit on the control arm only, so it
carries none of the treatment effect) and measure the real uplift in each decile:

![mechanism](images/mechanism.png)

| Decile of baseline | Untreated visit rate | Absolute uplift | Relative uplift |
|---|---:|---:|---:|
| 1 (least likely) | 2.43% | +5.35pp | **+231%** |
| 5 | 10.42% | +7.30pp | +72% |
| 10 (most likely) | 18.69% | +8.81pp | +48% |

- Baseline propensity spans **7.7×** across deciles.
- **Absolute** uplift rises with it — correlation **r = 0.883**.
- **Relative** uplift falls with it — correlation **r = −0.847**.

The email roughly *multiplies* each customer's existing probability of visiting rather than
adding a fixed amount to it. When that is true, propensity is a near-perfect proxy for
absolute uplift — and a much cheaper one, because it is estimated directly from the full
sample instead of being differenced out of two separately-fit models. The T-learner is
paying a large variance cost to recover a **1.69×** spread in uplift; the propensity model
reads off a **7.7×** spread in baseline that happens to correlate with it at 0.88.

**The strategic consequence.** The two metrics give near-opposite instructions:

- Optimising **absolute** incremental visits → mail your most engaged customers.
- Optimising **relative** lift → mail your least engaged, where +231% lives.

Neither is wrong. They answer different questions, and the choice is a business decision
about whether the goal is total volume or reactivating dormant customers. A model cannot
make it, and it should be settled before anyone fits one.

---

## 5. The uplift model's ranking is mostly imaginary

The T-learner's own predictions span a **23×** range, from +0.7pp to +16.0pp. Measured
against the experiment, the realised spread is **1.1×**.

![calibration](images/calibration.png)

| | Predicted | Actual (95% CI) |
|---|---:|---:|
| Top decile | +16.04pp | **+9.21pp** [8.59, 9.84] |
| Bottom decile | +0.71pp | **+8.29pp** [7.72, 8.87] |
| Spread | 15.3pp | **0.9pp** |

Rank correlation between predicted and realised uplift: **Spearman 0.188**.

The expensive error is the bottom decile. The model nominates those customers for
exclusion, predicting they are near-unreachable — and the experiment says they return
**+8.29pp**, *above* the campaign average of +7.66pp. Acting on that ranking would cut the
customers who respond slightly better than average while believing it was trimming dead
weight.

### Was there simply not enough data to find the signal?

A fair challenge, and worth answering numerically rather than asserting. With 745
customers per arm per decile, a single split can only detect a per-decile effect of about
**4.5pp** at 80% power. Pooled over 40 splits that falls to **0.71pp**.

So the measurement is sharp enough: a real 15.3pp spread would have been impossible to
miss. The 0.9pp that does show up is detectable but tiny — genuine heterogeneity exists,
it is simply an order of magnitude smaller than the model claims.

### Sleeping dogs

No decile shows a significantly negative effect, and none is negative even on the point
estimate (worst: **+6.28pp**). There is no group this campaign actively puts off — a useful
null, since the usual argument for uplift modelling over propensity is precisely that it
finds people you should *not* contact. Here there are none to find.

---

## 6. What this would mean in a real campaign

1. **Ship the propensity model, not the uplift model.** It wins 39 of 40 splits, is
   cheaper to fit, and is far easier to monitor. Reaching for the sophisticated tool
   because the problem is nominally a causal one would cost ~80% of the achievable gain.
2. **Keep a holdout.** Every number here depends on the control arm. Without it, the
   campaign would have reported the full 18.3% visit rate as its own achievement, when
   10.6pp of that was going to happen anyway — an overstatement of roughly **2.4×**.
3. **Decide absolute vs relative before modelling.** The two objectives rank customers in
   near-opposite orders (r = −0.847). That is a strategy question, not a modelling one.
4. **Re-check if the campaign changes.** The propensity shortcut works *because* this
   email's effect is multiplicative. A campaign with a flat additive effect, or one that
   annoys loyal customers, would break the correlation — and that is when the uplift model
   starts earning its variance.

---

## 7. Reproducing

```bash
pip install -r requirements.txt
python src/uplift.py     # ~75s: 40 splits x 4 strategies, writes docs/results.json
python src/figures.py    # writes images/
```

| Path | |
|---|---|
| `src/uplift.py` | Experiment, T/S-learners, Qini, calibration, mechanism, power |
| `src/figures.py` | All five charts |
| `docs/results.json` | Every number in this README |
| `docs/report.md` | Full technical write-up |
| `data/hillstrom.csv` | Source data (see header of `src/uplift.py` for provenance) |

**Method notes.** 40 splits at 65/35, stratified on treatment. T-learner and S-learner are
`HistGradientBoostingClassifier` (250 iterations, lr 0.06, 24 leaves). Qini curves use 20
bins with the control arm rescaled to the treated count at each depth. The Qini coefficient
is the area between the curve and the random diagonal, so an uninformative ranking scores
zero rather than scoring the treatment effect. CIs are 4,000-sample bootstraps over the 40
split-level estimates; comparisons against random are paired within split. The baseline
model in §4 is fit on the control arm only.

**Limitations.** One retailer, one campaign, 2008, two-week window — the multiplicative
finding is a property of *this* campaign and should not be assumed elsewhere. Visit is used
as the outcome rather than conversion: at a 0.57% control conversion rate, per-decile
conversion effects are far below the detectable threshold, so conclusions here are about
engagement, not revenue. Eight features, all pre-treatment. No multiple-comparison
correction is applied across the ten deciles; the headline claims do not rest on a single
decile's significance.
