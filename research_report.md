# Severity Model Research Report: TabICL v2 vs CatBoost (Tweedie)

**5-Fold Out-of-Fold Evaluation on French Motor Insurance Severity Data**

---

## Executive Summary

Both models fail to outperform a naive mean predictor at the individual claim level. This is not a model failure — it is a **data signal finding**. The 9 policyholder/vehicle features carry near-zero information about claim severity. The dataset exhibits a highly unusual structure (45% of claims cluster at 3 exact euro amounts) that neither model is architecturally suited to exploit. The primary recommendation is **data enrichment**, not further model tuning.

| Metric | TabICL v2 | CatBoost | Naive (Global Mean) |
|--------|-----------|----------|---------------------|
| A/E Ratio | **1.004** | 0.956 | 1.000 |
| MAE | €1,408 | €1,350 | **€1,134** (with filter) / **€1,402** (without) |
| Gamma Deviance | 1.2612 | **1.2511** | — |
| Gini | **0.032** | 0.027 | 0.000 |
| Total Predicted vs Actual | +€186K | **-€2.0M** | €0 |

> **Note:** The HTML report was generated from a run without the `ClaimAmount < 50,000` filter (n=26,444, mean=€1,754). The notebook currently includes the filter (n=26,354, mean=€1,590). The 90 excluded claims are all exactly €50,000 — a policy cap. Analysis below uses both contexts where relevant.

---

## 1. Data Characteristics: A Fundamentally Challenging Target

### 1.1 Distribution Structure

The claim severity distribution is **not continuous** — it is a mixture of discrete mass points and a heavy-tailed continuous component:

| Component | Claims | % of Count | Mean | Std Dev |
|-----------|--------|-----------|------|---------|
| Mass-point claims (8 values >0.5% frequency) | 11,842 | 44.9% | €1,122 | €188 |
| Continuous claims | 14,512 | 55.1% | €1,971 | €3,667 |
| **Total** | **26,354** | **100%** | **€1,590** | **€2,756** |

The three dominant mass points:
- **€1,204**: 4,798 claims (18.2%) — likely a standard repair tariff or benefit schedule
- **€1,128**: 3,896 claims (14.8%)
- **€1,172**: 2,078 claims (7.9%)

Together, these three values account for **41% of all claims**. The 43.4% of claims in the €1,100-1,250 band means the P25-P75 interquartile range spans only €32 (from €1,172 to €1,204).

### 1.2 Tail Behavior

The continuous tail is heavy but finite (capped at €50,000):

| Threshold | Count | % of Claims | % of Total Amount |
|-----------|-------|-------------|-------------------|
| > €5,000 | 1,133 | 4.3% | 30.3% |
| > €10,000 | 388 | 1.5% | 17.8% |
| > €20,000 | 125 | 0.5% | 9.2% |
| = €50,000 (cap) | 90 | 0.3% | 10.7% |

The **top 1% of claims account for 14.4% of total amount**; the **top 5% account for 32.4%**. Hill tail index estimates range from 1.6 to 4.6 depending on threshold, suggesting a moderately heavy Pareto-like tail.

The gamma distribution (shape=1.06, near-exponential) is **rejected** by the KS test, as is the lognormal. Neither standard parametric family fits this mixture distribution.

### 1.3 Feature Signal: Near Zero

| Feature | Pearson r | Spearman r | Between/Within Var Ratio | MI (nats) |
|---------|-----------|------------|--------------------------|-----------|
| VehAge | -0.032 | -0.049 | 0.001147 | 0.025 |
| BonusMalus | 0.019 | 0.036 | 0.000881 | 0.029 |
| VehPower | 0.017 | 0.017 | 0.000352 | 0.012 |
| DrivAge | -0.005 | 0.029 | 0.000293 | 0.009 |
| Density | -0.009 | 0.014 | — | 0.032 |
| VehBrand | F=1.84 | — | 0.0007 | 0.060 |
| Region | F=2.74 | — | 0.0021 | 0.052 |
| Area | F=3.77 | — | 0.0007 | 0.009 |
| VehGas | F=0.25 | — | 0.0000 | 0.003 |

**Total mutual information: 0.23 nats** (17.9% of target entropy). This sounds meaningful but is misleading — MI includes any nonlinear/distributional relationship including noise in finite samples.

The maximum Pearson |r| across all features is **0.032** (VehAge). The maximum between-group variance as a fraction of within-group variance is **0.1%** (VehAge). Feature interactions are similarly weak — the best interaction (VehAge/BonusMalus) achieves |r|=0.038.

The within-group coefficient of variation remains ~1.73 regardless of how claims are segmented by features, confirming that **features explain none of the variance in severity**.

### 1.4 Subgroup Analysis

Splitting claims into mass-point vs continuous subgroups reveals **opposite feature correlations**:

| Feature | Mass-point r | Continuous r |
|---------|-------------|-------------|
| VehPower | -0.042 | +0.027 |
| VehAge | +0.062 | -0.041 |
| DrivAge | +0.030 | +0.008 |
| BonusMalus | +0.037 | +0.043 |

The sign flips (particularly VehPower and VehAge) mean a single model is trying to fit contradictory relationships in the two subpopulations, explaining why model predictions degrade rather than improve accuracy.

### 1.5 Group Exchangeability

The 5 fold groups are **statistically exchangeable** (Kruskal-Wallis H=3.03, p=0.55). Group means range from €1,542 to €1,624 with consistent mass-point proportions (44.4-45.3%). The OOF evaluation is valid.

---

## 2. TabICL v2: Architecture and Performance Analysis

### 2.1 How TabICL Works

TabICL is a **pre-trained transformer foundation model** that performs in-context learning — no training happens on the target dataset. The `fit()` call stores the training data; `predict()` passes all training rows as context through a three-stage pipeline:

1. **Column-wise embedding** (Set Transformer): Creates distribution-aware embeddings for each feature, processing features in triplets with induced self-attention.
2. **Row-wise interaction** (3-block transformer): Captures cross-feature interactions within each row using RoPE positional encoding.
3. **In-context learning** (12-block, d=512 transformer): The full sequence of training + test rows is processed via self-attention, allowing each test sample to attend to all training samples.

The model outputs 999 quantile predictions (at levels 1/1001 to 999/1001). With `output_type="mean"`, these are simply averaged: `mean = raw_quantiles.mean(dim=-1)`. This is a Riemann sum approximation of E[X] = ∫Q(α)dα.

### 2.2 Why A/E ≈ 1.0 Is Expected (Not Impressive)

TabICL's near-perfect A/E of 1.004 is largely **an artifact of the 999-quantile mean converging to the context set mean when features carry no signal**. If the model cannot distinguish claims by features, the predicted quantile function for every test observation approximates the unconditional quantile function of the training set. The mean of this quantile function equals the training set mean. Since the groups are exchangeable, the training set mean ≈ overall mean, giving A/E ≈ 1.0 by construction.

The 8-member ensemble (Latin square feature permutations × {none, power} normalization) introduces slight variation across ensemble members, but averaging suppresses this. The result is predictions tightly clustered around the context mean with small, noise-driven perturbations.

### 2.3 Why MAE > Naive

TabICL's MAE of €1,408 is worse than naive (€1,134 with filter, €1,402 without). The model **introduces noise-driven differentiation that increases variance without reducing bias**:

- Each ensemble member produces slightly different predictions due to different feature orderings and normalizations
- These differences are uncorrelated with true severity (Gini ≈ 0.032)
- The predictions scatter around the global mean with spurious variation
- This variation pushes some predictions further from the mass-point values (where 45% of claims live), inflating MAE

Without the €50K filter, TabICL's MAE (€1,408) is essentially equal to naive (€1,402), suggesting the model performs at baseline rather than below it when the cap claims are included.

### 2.4 The StandardScaler Problem

Before the transformer sees any data, the target is z-scored via StandardScaler. With std=€2,756:
- The mass points at €1,128, €1,172, €1,204 all map to z ≈ -0.15 to -0.14 (virtually indistinguishable)
- A €50,000 claim maps to z ≈ 17.5

This compression of the dominant mode while stretching the tail is suboptimal for this distribution. The model's 999 quantile predictions must span an enormous standardized range, with the majority of probability mass crammed into a tiny z-score region.

---

## 3. CatBoost (Tweedie p=1.99): Analysis

### 3.1 Loss Function Behavior

Tweedie at p=1.99 is functionally equivalent to gamma loss. The gamma deviance d(y, μ) = 2[y/μ - ln(y/μ) - 1] is asymmetric — it penalizes relative prediction errors, not absolute ones. This means the loss function optimizes for the **geometric mean** of each leaf rather than the arithmetic mean.

For right-skewed data (skewness=8.16), the geometric mean is substantially below the arithmetic mean. This directly explains the **systematic underprediction** (A/E=0.956): the model correctly minimizes gamma deviance but in doing so predicts below the arithmetic mean, leading to an aggregate shortfall of ~€2M on a €46M book.

### 3.2 Interaction with Mass Points

The Tweedie loss function treats every observation as drawn from a smooth continuous distribution. The massive point masses create a fundamental **specification error**:

- In leaves where mass-point and continuous claims coexist, the optimal Tweedie prediction is a compromise between the mass-point values (~€1,100-1,200) and the tail mean (~€2,000+)
- The gamma loss penalizes underprediction of tail claims (in relative terms) more than overprediction of mass-point claims
- But with 45% mass-point claims, the model leans toward predicting mass-point values, underfitting the tail
- This cross-contamination of subpopulations within leaf nodes degrades predictions for both components

### 3.3 Hyperparameter Assessment

| Parameter | Current | Assessment |
|-----------|---------|------------|
| learning_rate | 0.01 | Reasonable |
| iterations | 10,000 (stops ~1,100) | Fine; model stops early due to lack of signal |
| early_stopping_rounds | 10 | Slightly aggressive for lr=0.01; 50-100 would be more standard |
| depth | default (6) | Too deep for this signal level; depth 3-4 would reduce noise-fitting |
| l2_leaf_reg | default (3) | Could increase to 10+ to further regularize |
| Tweedie power | 1.99 | Functionally correct but misspecified for mixture distribution |

Increasing early_stopping_rounds or adjusting depth would produce **marginal** differences at best. The constraint is signal, not hyperparameters.

### 3.4 Best Iteration Stability

Best iterations ranged 1,049-1,227 across folds, showing reasonable stability. At lr=0.01, this represents ~10-12 effective boosting rounds of cumulative step size, confirming the model finds limited structure quickly and cannot improve further.

---

## 4. Head-to-Head Model Comparison

### 4.1 What Each Model Gets Right

| Dimension | Winner | Reasoning |
|-----------|--------|-----------|
| Aggregate calibration (A/E) | **TabICL** (1.004 vs 0.956) | Near-perfect by construction; CatBoost's gamma loss optimizes geometric mean |
| Individual accuracy (MAE) | **CatBoost** (€1,350 vs €1,408) | Less noisy predictions; closer to constant predictor |
| Gamma deviance | **CatBoost** (1.251 vs 1.261) | Directly optimizes this metric |
| Discrimination (Gini) | **TabICL** (0.032 vs 0.027) | Marginally better but both effectively zero |
| Reserve adequacy | **TabICL** (+€186K vs -€2.0M) | CatBoost's underprediction is a reserving concern |

### 4.2 Gini of 0.027-0.032: Essentially Random

For context: a well-specified motor severity model typically achieves Gini of 0.15-0.30. Both models' Gini values are **indistinguishable from zero in practical terms**. TabICL's "20% relative advantage" (0.032 vs 0.027) translates to an absolute difference of 0.005 — well within sampling noise. Neither model can meaningfully rank-order claims by predicted severity.

### 4.3 Theoretical Predictability Ceiling

A two-stage model with **perfect** knowledge of mass-point vs continuous status would achieve:
- Two-stage naive MAE (using subgroup means): **€1,053** (7.2% improvement over naive)
- Perfect mass-point prediction MAE: **€1,011** (10.9% improvement over naive)

Even with oracle-level knowledge of claim type, the maximum MAE improvement is only 11% because the continuous component (55% of claims) has a naive MAE of €1,836 driven by inherent unpredictability.

---

## 5. Key Findings

### Finding 1: The Data Has a Mixture Distribution That Neither Model Handles

45% of claims fall on 8 discrete mass points (likely standardized repair costs, regulatory tariffs, or benefit schedules). Both models treat the target as continuous, creating a specification error. The Tweedie loss and the quantile-mean approach are both designed for continuous distributions.

### Finding 2: Features Do Not Predict Severity

The 9 policyholder/vehicle features explain <0.1% of severity variance. These features predict **frequency** (whether a claim occurs) but not **severity** (how much it costs). This is well-established in actuarial literature — severity is driven by claim-specific factors (injury type, repair complexity, litigation status) not captured here.

### Finding 3: Feature Correlations Flip Between Subpopulations

VehPower and VehAge have opposite correlations with severity in mass-point vs continuous claims. A single model fitting both subpopulations encounters contradictory gradients, degrading performance.

### Finding 4: CatBoost's Underprediction Is Material

The 4.4% shortfall (A/E=0.956) represents €2M on a €46M book. For reserving purposes, this systematic negative bias would accumulate over time and understate reserves. The bias arises from the gamma loss function optimizing the geometric rather than arithmetic mean.

### Finding 5: TabICL's Good A/E Is a Feature, Not a Bug — But Not Evidence of Skill

The 999-quantile mean naturally converges to the sample mean when features carry no signal. This is a desirable property (the model defaults to a reasonable answer when uncertain) but does not indicate predictive ability.

---

## 6. Recommendations

### 6.1 Immediate: Use Segment-Level Means for Pricing and Reserving

Given near-zero feature signal, a simple average severity — possibly refined by claim type if available — is more defensible and accurate than either model. Neither model should be deployed for individual-level pricing or reserving in its current form.

### 6.2 Short-Term: Investigate the Mass Points

The three dominant claim amounts (€1,204, €1,128, €1,172) almost certainly correspond to specific benefit schedules, standardized repair costs, or regulatory tariffs. Identifying the mechanism and encoding it as a feature would immediately unlock model performance. A single "claim type" categorical feature could explain 40%+ of the target distribution.

### 6.3 Short-Term: Acquire Claim-Level Features

The minimum viable feature set for severity modelling includes:
- **Claim type / peril code** (likely explains the mass points)
- **Body part / injury code** (primary severity driver in casualty lines)
- **Coverage / benefit schedule** (determines settlement structure)
- **Litigation indicator** (drives tail behavior)
- **Claim development age / report lag**

### 6.4 Medium-Term: Implement a Two-Stage Mixture Model

Once claim-type features are available:

1. **Stage 1 — Classification:** Multinomial classifier for {€1,204, €1,128, €1,172, other}
2. **Stage 2 — Continuous severity model:** Gamma/lognormal GLM for the "other" class only
3. **Recombine:** E[Severity] = P(A)×€1,204 + P(B)×€1,128 + P(C)×€1,172 + P(D)×E[Severity|D]

This addresses the distributional misspecification and eliminates cross-contamination between subpopulations.

### 6.5 Medium-Term: Develop a Separate Large-Loss Model

With top 5% of claims representing 32.4% of total amount, a dedicated excess-layer model for claims above the 95th percentile is warranted. Standard actuarial practice uses Pareto or GPD models above a threshold, fitted separately from the bulk distribution.

### 6.6 If Forced to Choose a Model Today

- **For reserving (aggregate adequacy matters):** TabICL with A/E 1.004, or CatBoost with a multiplicative bias correction of 1/0.956 = 1.046
- **For individual pricing (differentiation matters):** Neither — use the global mean. Both Gini values are effectively zero.
- **An ensemble is not recommended:** Ensembling two noise sources produces smoother noise, not signal

### 6.7 Deprioritize

Further tuning of either model on the current feature set. No algorithm can extract signal that does not exist in the data. The constraint is features, not models.

---

## Appendix: Methodology Notes

- **Data:** French motor insurance severity from the pricing-data-example repository. Claims with amount >0, optionally filtered to <€50,000.
- **Fold structure:** 5 pre-assigned groups, verified exchangeable (Kruskal-Wallis p=0.55). Each observation predicted by a model that never saw it during training.
- **TabICL v2:** Pre-trained transformer (checkpoint v2-20260212), 8-member ensemble, 999-quantile mean output, batch_size=4, CPU offloading.
- **CatBoost:** Tweedie loss (p=1.99), lr=0.01, 10,000 max iterations with early stopping at 10 rounds, default depth (6) and regularization.
- **Naive baseline:** Predicting the global mean for every observation.

---

*Generated 2026-03-11 — Analysis by Claude Opus 4.6*
