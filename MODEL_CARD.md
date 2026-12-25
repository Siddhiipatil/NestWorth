# Model Card — NestWorth Smart Price & Quick-Sale Engine (Team 5)

## 1. Model Details & Version Boundary
- **Project:** NestWorth Pune Housing Case Study (C-DAC PGCP-BDA ML Case Study Hackathon — Team 5).
- **Tasks:** Dual-target tabular prediction powering NestWorth's seller-facing **"Smart Price"** feature:
  1. **Regression (`price_lakh`):** Fair resale price in ₹ Lakh (scored by R²; RMSE, MAE, MAPE reported).
  2. **Classification (`sold_30d`):** Probability of closing within 30 days of listing (scored by ROC-AUC / Gini; Accuracy, Precision, Recall, F1 reported).
- **Clear Version Boundary:**
  - **V1 Model Ladder (Stages 3–7, `outputs/evaluation_report.md` §1–6):** Evaluated all required model families (Linear, Polynomial, Ridge, Lasso, ElasticNet raw vs `log1p`, Logistic Regression, Depth-Tuned Decision Tree, Bagging, Random Forest, CV-Tuned AdaBoost, CV-Tuned XGBoost with early stopping, PyTorch MLP) on identical 5-fold splits.
  - **V2 Deployed Production Ensemble (Stage 7b, `src/optimize_lb.py` → `outputs/models/nestworth_production.joblib`):** Incorporates domain discoveries from V1 error analysis, **cross-fitted out-of-fold target encoding**, and **genuine 5×4 nested stacking** for weights, thresholds, and locality-conditional conformal intervals.
- **Deployed V2 Architecture (Genuine 5×4 Nested-CV Mean Weights):**
  - **Price Ensemble:** `Poly2+LocInter (clean-train)`: 0.535, `Poly2+LocInter (full-train)`: 0.123, `XGB_reg (clean-train)`: 0.166, `HistGB_reg (clean-train)`: 0.068, `MLP_reg (clean-train)`: 0.107.
  - **Quick-Sale Ensemble:** `LogReg_v2 (L2)`: 0.041, `LogReg_v2 (Spline+L2)`: 0.430, `XGB_clf_v2`: 0.328, `HistGB_clf_v2`: 0.048, `AdaBoost_clf_v2`: 0.037, `MLP_clf_v2`: 0.116.
- **Saved Artifact:** `outputs/models/nestworth_production.joblib` (reproduced end-to-end via `python run_all.py`).

## 2. Dataset, Cross-Fitted Target Encoding & Leakage Audit
- **Data:** `4,000` labeled historical Pune listings (`data/train.csv`) and `1,500` unseen test listings (`data/test.csv`) across **12 localities** and 15 raw features.
- **Fold-Safe Preprocessing & Feature Engineering (`EnhancedDomainEngineer`):**
  - **Missing Values:** Only `school_rating` has nulls (`6.60%` train, `6.73%` test), imputed strictly inside each training fold via locality median fallback + `SimpleImputer(median)` plus a `school_rating_missing` flag.
  - **10× Area Entry Typos:** `21` training listings have `area_sqft > 3.5×` their BHK median alongside inflated targets (`0` in `test.csv`). Repaired fold-safely (`area / 10` + `area_typo` flag) and filtered strictly via train-fold BHK medians for clean-train regressors and locality PPSF calculation.
  - **Zero Self-Target Leakage (`fit_transform_oof`):** Both `loc_ppsf` and `loc_med_price` are computed out-of-fold for every training observation so no row's own price ever enters its own training feature vector. Full-partition encoders transform validation/test sets.
  - **Domain Signals:** Exact `locality × area`, `locality × metro`, and `locality × builder_grade` terms; discrete BHK indicators capturing the **2 BHK liquidity peak** (`61.7%`); discrete month indicators capturing **Oct/Nov/Mar festive spikes** (`56.7%–65.6%`); and the **`age > 25` cliff** (`11.0%`).
- **Automated Verification (`src/verify_v2_pipeline.py`):** Explicitly tests self-target perturbation isolation (asserting `delta == 0.0`), zero non-finite values across all 3 matrix builders, fold-distinct target statistics, and genuine 5×4 nested-CV weight variation.

## 3. Quantitative Performance (Genuine 5×4 Nested CV)
| Target | Model | Genuine 5×4 Nested CV (Untouched Outer Folds) | Notes |
| :--- | :--- | :--- | :--- |
| **`price_lakh`** | V2 Production Ensemble | Clean **R² = `0.9046 ± 0.0079`** · RMSE = `11.95 ± 0.50L` · MAE = `8.81 ± 0.28L` · MAPE = `9.27 ± 0.25%` | Zero outer-fold or self-target leakage |
| **`sold_30d`** | V2 Production Ensemble | **ROC-AUC = `0.7677 ± 0.0139`** · Gini = `0.5355 ± 0.0277` · F1@0.50 = `0.6918 ± 0.0133` · Acc = `0.6908 ± 0.0113` | Zero outer-fold or self-target leakage |
| **Combined Score** | `50 × R² + 50 × Gini` | **Genuine Nested OOF = `72.00`** (Baseline: `60.5`, Target: `66.6`) | Reconfirmed live at **74.1** (`R² = 0.918`, `RMSE = 10.94L`, `MAE = 8.39L`, `ROC-AUC = 0.782`) on the cross-fitted genuine 5×4 nested-CV submission |

## 4. Independent Threshold, Conformal Coverage & Residual Predictability Audits
- **"Likely to Sell Fast" Operating Threshold (Untouched Outer Folds):**
  - Inner-fold calibration targets Precision ≥ `73.5%` (conservative buffer for the `≥72%` business badge goal), producing mean threshold **`0.582`** (per-fold: `[0.57, 0.58, 0.59, 0.58, 0.59]`).
  - Evaluated strictly on untouched outer validation folds: **Operating Precision = `73.59%`** (95% Wilson CI: `[71.36%, 75.71%]`), **Operating Recall = `58.87%`** (95% CI: `[56.68%, 61.02%]`), **F1 = `0.6541`**.
  - *Note:* Operating precision depends on class prevalence and market shifts; it is a validated empirical estimate, not a fixed guarantee.
- **Locality-Conditional Split-Conformal 80% Intervals (Untouched Outer Folds):**
  - Overall untouched coverage: **`80.82%`** (95% CI: `[79.57%, 82.02%]`).
  - Locality-conditional finite-sample conformal bands resolved prior undercoverage in high-variance micro-markets (lifting **Shivajinagar** from `68.0%` under a global band to **`81.7%`** with a `±19.02%` band). Full 12-locality table in `outputs/evaluation_report.md` §7.
- **Residual Predictability Audit (`src/check_residuals.py`):**
  - Diagnostic Random Forest fitted to leftover V2 nested OOF residuals yields negative OOB R² on both targets (**`-0.0183`** on `price_lakh`, **`-0.0111`** on `sold_30d`).
  - This shows the tested non-linear residual model did not extract additional predictable structure from these features under this audit; it does not mathematically prove an absolute Bayes-optimal noise ceiling.

## 5. Explainability, Intended Use, Limitations & Fairness
- **Explainability Transparency:**
  - **Global Explainability:** Exact TreeSHAP attributions for the XGBoost models are generated in `outputs/figures/stage7_shap_explainability.png`.
  - **Single-Listing App Explanations (`app/app.py`):** Uses **Baseline-Relative Feature Sensitivity**—independently replacing one input feature at a time against a 40-listing Pune market reference sample on the live V2 ensemble. Explicitly labeled as baseline-relative sensitivity rather than interaction-aware SHAP.
- **Intended Use:** Seller-facing pricing guidance, liquidity advisory, and What-If sensitivity exploration across the 12 covered Pune localities.
- **Out-of-Scope Uses:** Bank mortgage underwriting, legal/stamp-duty valuation, commercial real estate, or localities outside the 12 Pune markets.
- **Limitations:** Unobserved factors (interior finish, legal/RERA encumbrances, society maintenance, negotiation margin), sparse luxury tail (`>₹250L`), and temporal market drift require periodic retraining.
- **Fairness & Geographic Parity:** Uses only physical and neighborhood property features (zero personal/demographic attributes). Locality-conditional conformal bands equalize interval reliability across high-variance central localities and affordable suburbs, and slower liquidity probabilities (`32%–38%` 30d rate in prime areas) are paired with constructive pricing/timing levers.
