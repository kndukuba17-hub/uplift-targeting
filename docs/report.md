# Uplift Targeting: a negative result and its mechanism

**Dataset.** Kevin Hillstrom's *MineThatData* e-mail challenge (2008) — a retailer's
randomised trial of 64,000 customers assigned to a men's email, a women's email, or no
email, with eight pre-treatment covariates and three outcomes recorded over the following
two weeks.

**Scope.** Men's-email arm vs no-email control: **42,613 customers**, 21,307 treated and
21,306 control. Outcome is **visit** (site visit within two weeks).

**Question.** Given a mailing budget smaller than the list, who should receive the email?

---

## 1. Why this needs a randomised arm

The quantity a targeting decision depends on is the individual treatment effect

&nbsp;&nbsp;&nbsp;&nbsp;τ(x) = E[Y(1) | X = x] − E[Y(0) | X = x]

where Y(1) and Y(0) are the outcomes under mailing and not mailing. Only one is ever
observed per customer — the fundamental problem of causal inference. Randomisation makes
treatment independent of potential outcomes conditional on X, so both conditional
expectations are identified from observed data and τ(x) becomes estimable.

This is not a technicality. On observational campaign logs, "who responded after being
mailed" confounds the targeting rule that selected them with the effect of the email. The
usual result is a model that recovers the historical targeting policy and reports it as
incremental impact. Everything below depends on the control arm existing.

### The average effect

| | Visit rate | n |
|---|---:|---:|
| Mailed | 0.18276 | 21,307 |
| Control | 0.10617 | 21,306 |
| **ATE** | **+0.07659** (+72.14%) | SE 0.00339, z = 22.62 |

95% CI **[+0.06995, +0.08323]**. The campaign has a large, unambiguous average effect.
Note already that of the mailed group's 18.28% visit rate, **10.62pp would have occurred
anyway** — a campaign reporting its own raw response rate would overstate its contribution
by about 2.4×.

---

## 2. Evaluation design

### 2.1 The variance problem, and why the first version of this analysis was wrong

The initial implementation used a single 65/35 split. It found the T-learner scoring
*below* random targeting, which read as a clean negative finding.

It was noise. Uplift is a difference of two rate estimates, each itself estimated within
subgroups of a test set, so the sampling variance of any uplift metric is far larger than
for a standard classification metric on the same data. Re-running across splits, the
T-learner's Qini coefficient moves from clearly negative to clearly positive depending on
nothing but the random seed.

**The design used throughout is therefore:**

- 40 independent stratified 65/35 splits (stratified on treatment assignment).
- Every model refit from scratch on each split's training half.
- All reported statistics are the mean across splits with a 4,000-sample bootstrap 95% CI
  over the 40 split-level estimates.
- Comparisons against random targeting are **paired within split** — the difference is
  computed on each split and then bootstrapped — removing split difficulty as a source of
  variance in the comparison.

This matters more than the model choice. A single-split evaluation of this problem is
capable of supporting almost any conclusion the analyst prefers.

### 2.2 Metric

The **Qini curve** plots cumulative incremental outcomes against the share of the list
mailed. At depth *k*, with the control arm rescaled to the treated count:

&nbsp;&nbsp;&nbsp;&nbsp;Q(k) = Σ Y<sub>treated</sub> − Σ Y<sub>control</sub> × (n<sub>treated</sub> / n<sub>control</sub>)

Raw area under this curve is a poor comparator: it is dominated by the overall treatment
effect, so random targeting scores highly on it and differences between strategies are
compressed into the final few percent. (This is exactly what the first draft reported —
random scored 313 against the T-learner's 299, numbers whose closeness hid the structure
entirely.)

The **Qini coefficient** used here is the area *between* the curve and the random-targeting
diagonal. It is zero in expectation for an uninformative ranking and negative for one worse
than a coin flip, which makes it both interpretable and falsifiable.

**Sanity check.** Random targeting scores **−2.12, CI [−5.47, +1.46]** — centred on zero
with a CI covering it. An evaluation harness that cannot produce zero for a null ranking
cannot be trusted to produce a meaningful number for a real one.

### 2.3 Learners

| Strategy | Construction |
|---|---|
| **T-learner** | Two `HistGradientBoostingClassifier`s, one per arm; τ̂(x) = p̂₁(x) − p̂₀(x) |
| **S-learner** | One model with treatment as a feature; τ̂(x) = p̂(x, t=1) − p̂(x, t=0) |
| **Propensity** | One model on pooled data; rank by P̂(Y = 1 \| x) — the strategy most campaigns actually ship |
| **Random** | Uniform scores — the baseline that costs nothing |

All gradient-boosting models: 250 iterations, learning rate 0.06, 24 leaves. Features:
`recency`, `history`, `mens`, `womens`, `zip_code`, `newbie`, `channel`,
`history_segment` — all pre-treatment.

The T-learner and S-learner bracket the standard bias/variance tradeoff in meta-learners.
The T-learner imposes no structure but halves the effective sample per model and
differences two independently-fit surfaces, compounding their errors. The S-learner keeps
the full sample but lets regularisation shrink the treatment interaction, biasing τ̂ toward
zero. Including both means the result below is not an artefact of one of these failure
modes.

---

## 3. Results

| Strategy | Qini coefficient | 95% CI | Splits beating random |
|---|---:|---:|---:|
| **Propensity** | **24.35** | [21.30, 27.54] | **39 / 40** |
| S-learner | 4.62 | [1.33, 7.57] | 25 / 40 |
| T-learner | 4.12 | [0.13, 8.23] | 26 / 40 |
| Random | −2.12 | [−5.47, 1.46] | — |

Both uplift learners carry real signal — their CIs exclude zero — but they beat random on
barely more than half of individual splits, and the propensity model returns roughly **5×**
their Qini coefficient while winning 39 of 40.

Incremental visits on a 14,915-customer test set:

| Budget | Propensity | T-learner | S-learner | Random |
|---|---:|---:|---:|---:|
| Top 10% | **81.7** | 68.3 | 74.3 | 54.4 |
| Top 20% | **142.0** | 128.0 | 130.1 | 111.7 |
| Top 40% | **255.8** | 241.0 | 234.5 | 223.8 |
| Top 60% | **368.7** | 340.7 | 339.7 | 335.3 |

The gap is widest where budgets usually bind. At a 10% budget propensity targeting returns
**+50%** over random; the T-learner returns +26%.

---

## 4. Mechanism

A negative result is only useful if it comes with an explanation that transfers.

**Hypothesis.** The email acts multiplicatively on each customer's existing probability of
visiting rather than adding a constant. If so, absolute uplift is increasing in baseline
propensity, propensity becomes a good proxy for uplift ranking, and the T-learner is paying
variance to recover a signal the propensity model gets for free.

**Test.** Fit a baseline model on the **control arm only** — so it estimates the untreated
rate and carries none of the treatment effect — then measure realised uplift by decile of
that baseline, pooled over the same 40 splits.

| Decile | Untreated rate | Absolute uplift | SE | Relative uplift |
|---|---:|---:|---:|---:|
| 1 | 0.0243 | +0.0535 | 0.0017 | **+230.6%** |
| 2 | 0.0607 | +0.0642 | 0.0019 | +108.7% |
| 3 | 0.0723 | +0.0721 | 0.0025 | +102.8% |
| 4 | 0.0864 | +0.0825 | 0.0027 | +98.0% |
| 5 | 0.1042 | +0.0730 | 0.0027 | +71.9% |
| 6 | 0.1152 | +0.0732 | 0.0029 | +65.2% |
| 7 | 0.1246 | +0.0765 | 0.0022 | +62.2% |
| 8 | 0.1355 | +0.0820 | 0.0026 | +61.5% |
| 9 | 0.1517 | +0.0905 | 0.0038 | +60.8% |
| 10 | 0.1869 | +0.0881 | 0.0034 | **+47.9%** |

- corr(baseline, **absolute** uplift) = **+0.883**
- corr(baseline, **relative** uplift) = **−0.847**
- Baseline spans **7.68×**; absolute uplift spans only **1.69×**.

The hypothesis holds. Absolute uplift tracks baseline closely, so a propensity score ranks
customers by uplift almost as well as a model built to do it — while being estimated from
the full sample in one fit, with none of the differencing noise.

This also explains the *size* of the gap. The propensity model is reading a 7.68× spread
with low variance and converting it, at correlation 0.88, into an uplift ranking. The
T-learner is attempting to resolve a 1.69× spread directly out of the difference of two
noisy surfaces. The signal-to-noise ratio of the second task is far worse, and the
evaluation reflects that.

### Scope condition

This is a property of **this campaign**, not a general law. It requires the effect to scale
with baseline engagement. A campaign with a roughly additive effect, a saturation ceiling
among already-engaged customers, or genuine negative effects on a subgroup would break the
correlation — and those are precisely the regimes where uplift modelling earns its
variance. The right conclusion is not "uplift modelling does not work" but "test the
propensity shortcut against it, because when the effect is multiplicative the shortcut
wins, and the diagnostic above is cheap."

### The objective is a business decision, not a modelling one

The two columns rank customers in near-opposite orders (r = −0.847):

- **Absolute incremental visits** → mail decile 10 (+8.8pp each).
- **Relative lift** → mail decile 1 (+231%, from a 2.4% base).

Neither is the correct answer in general. Maximising total incremental volume and
reactivating dormant customers are different objectives with different optimal policies.
Choosing between them is a question about what the budget is for, and it should be settled
before a model is fit, because it determines what the model is even being asked to rank.

---

## 5. Calibration of the uplift model

Beyond ranking, does the T-learner's predicted magnitude mean anything?

| Decile of predicted uplift | Predicted | Actual | 95% CI |
|---|---:|---:|---:|
| 1 | +0.0071 | **+0.0829** | [0.0768, 0.0890] |
| 2 | +0.0423 | +0.0784 | [0.0732, 0.0835] |
| 3 | +0.0538 | +0.0715 | [0.0660, 0.0771] |
| 4 | +0.0622 | +0.0678 | [0.0624, 0.0732] |
| 5 | +0.0695 | +0.0706 | [0.0650, 0.0763] |
| 6 | +0.0767 | +0.0628 | [0.0583, 0.0673] |
| 7 | +0.0851 | +0.0776 | [0.0717, 0.0835] |
| 8 | +0.0959 | +0.0737 | [0.0684, 0.0789] |
| 9 | +0.1130 | +0.0801 | [0.0746, 0.0856] |
| 10 | +0.1604 | **+0.0921** | [0.0859, 0.0984] |

Predicted spread **22.7×** (0.71pp → 16.04pp). Realised spread **1.11×** (8.29pp →
9.21pp). Spearman correlation between predicted and realised: **0.188**.

Two observations:

1. **The magnitudes are badly inflated.** The top decile is predicted at +16.0pp and
   delivers +9.2pp — a decile that is, in fairness, genuinely the best, but by a fraction
   of the claimed margin.
2. **The bottom decile is the costly error.** The model predicts +0.7pp and nominates these
   customers for exclusion. They return **+8.29pp**, *above* the campaign-wide average of
   +7.66pp. A policy built on this ranking would suppress customers who respond slightly
   better than average, in the belief it was removing unreachable ones.

### Is this a power problem?

With 745 customers per arm per decile, the minimum detectable per-decile effect at 80%
power and α = 0.05 is **0.0447** on a single split; pooled over 40 splits it is **0.0071**.

The predicted spread of 0.153 is more than 20× the pooled detection threshold. If it were
real, it would be unmissable. The realised 0.0092 spread sits just above the threshold —
so some genuine heterogeneity exists, correctly signed, roughly an order of magnitude
smaller than the model reports. The failure is one of magnitude and resolution, not of
statistical power.

### Sleeping dogs

A primary justification for uplift modelling over propensity modelling is identifying
customers the campaign actively harms, which a propensity model cannot represent. Across
the 40 splits:

- Deciles with a significantly negative effect: **none**
- Deciles with a negative point estimate: **none**
- Worst decile: **+0.0628**

There are no sleeping dogs in this campaign. The uplift model's distinctive advantage has
nothing to find, which is a further reason the simpler approach is adequate here — and a
check worth running before committing to the complex one.

---

## 6. Recommendations

1. **Deploy the propensity model.** It wins 39/40 splits, returns ~5× the Qini
   coefficient, requires one fit instead of two, and is far simpler to monitor. On this
   campaign, reaching for the causally-correct tool costs about 83% of the achievable gain
   over random.
2. **Protect the control arm.** Every number here is unavailable without it, and the
   difference between the measured effect and the mailed group's raw response rate is a
   factor of 2.4.
3. **Fix the objective first.** Absolute and relative lift rank customers in near-opposite
   orders. This is a strategy decision and cannot be delegated to a model.
4. **Re-run the baseline-decile diagnostic per campaign.** It is a single model fit on the
   control arm and it tells you, before any uplift modelling, whether the propensity
   shortcut applies.
5. **Revisit when the campaign changes.** Different creative, channel, or audience can
   break the multiplicative structure. Uplift modelling becomes worth its variance exactly
   when absolute uplift stops tracking baseline.

---

## 7. Limitations

- **One campaign, one retailer, 2008.** The multiplicative finding is a scope condition of
  this experiment, not a general property of email marketing.
- **Visit, not revenue.** Control conversion is 0.57%, so per-decile conversion effects sit
  far below the detectable threshold at this sample size. The conclusions concern
  engagement; a revenue-level version would need roughly an order of magnitude more data.
- **Two-week window.** Longer-horizon effects, including any cannibalisation of later
  organic visits, are invisible here.
- **Eight features.** Richer behavioural data might support heterogeneity the current
  covariates cannot express — though the near-flat realised decile curve bounds how much
  is available to find *on these features*.
- **No multiple-comparison correction** across the ten deciles. The headline claims rest on
  pooled statistics and the paired strategy comparison, not on any single decile's
  significance.
- **One treatment arm.** The women's-email arm is excluded to keep the contrast clean; a
  multi-arm version would need a different estimand.
