# Stage 7: NestWorth Model Evaluation, Explainability & Final Model Selection

## 1. Final Model Selection & Justification
- **Selected Regression Model (`price_lakh`):** `Final Ensemble (Poly2 + XGB + Ridge)` with fold-learned weights `{'Polynomial deg=2 (raw)': 0.663, 'XGBRegressor (tuned+ES)': 0.33, 'Ridge (raw)': 0.007}`.
  - **5-Fold CV Performance:** R² = **0.9053 ± 0.0084**, RMSE = **12.67 ± 1.06L**, MAE = **9.06 ± 0.44L**.
  - **Clean-Listing Performance (excluding 21 train-only 10x typo rows, matching clean `test.csv`):** R² = **0.9027**, RMSE = **12.09L**, MAE = **8.87L**.
  - **Why this model won:** `Polynomial deg=2 (raw)` captures smooth multiplicative pricing (`area_sqft × locality_ppsf`) with ultra-low fold variance (`±0.0056`), while `XGBRegressor (tuned+ES)` captures non-linear locality/builder/age thresholds. Combining them beats every individual model on RMSE, MAE, and R².
- **Selected Classification Model (`sold_30d`):** `Final Ensemble (XGB + AdaBoost + LogReg)` with fold-learned weights `{'XGBClassifier (tuned+ES)': 0.72, 'AdaBoostClassifier (tuned)': 0.064, 'LogisticRegression (L2)': 0.216}`.
  - **5-Fold CV Performance:** ROC-AUC = **0.7574 ± 0.0188**, Gini = **0.5149 ± 0.0377**, F1@0.50 = **0.6799 ± 0.0161**.
  - **Why this model won:** `XGBClassifier (tuned+ES)` leads standalone AUC (`0.7568`) by modeling the two-tier locality × furnishing × builder_grade interactions; blending with `AdaBoostClassifier` (`0.7499`) and calibrated linear log-odds from `LogisticRegression` (`0.7474`) smooths variance and maximizes private-leaderboard generalization.
- **Estimated Combined Leaderboard Score:** **70.88** (all 4,000 OOF rows) / **70.78** (clean-listing OOF estimate matching `test.csv` distribution).

## 2. Master Regression Comparison Table (5-Fold CV Mean ± Std)
| Stage              | Model                                | RMSE (CV mean ± std)   | MAE (CV mean ± std)   | MAPE % (CV mean ± std)   | R2 (CV mean ± std)   |
|:-------------------|:-------------------------------------|:-----------------------|:----------------------|:-------------------------|:---------------------|
| 7_Final_Ensemble   | Final Ensemble (Poly2 + XGB + Ridge) | 12.67 ± 1.06           | 9.06 ± 0.44           | 9.39 ± 0.31              | 0.9053 ± 0.0084      |
| 3_Regression       | Polynomial deg=2 (raw)               | 12.85 ± 0.86           | 9.35 ± 0.39           | 9.85 ± 0.29              | 0.9026 ± 0.0056      |
| 5_Boosting         | XGBRegressor (tuned+ES)              | 13.39 ± 1.44           | 9.29 ± 0.54           | 9.40 ± 0.40              | 0.8943 ± 0.0141      |
| 3_Regression       | LinearRegression (raw)               | 13.84 ± 0.98           | 10.13 ± 0.39          | 10.91 ± 0.31             | 0.8870 ± 0.0071      |
| 3_Regression       | Ridge (raw)                          | 13.85 ± 0.99           | 10.13 ± 0.40          | 10.91 ± 0.31             | 0.8869 ± 0.0072      |
| 3_Regression       | Lasso (raw)                          | 13.92 ± 1.02           | 10.10 ± 0.44          | 10.82 ± 0.35             | 0.8857 ± 0.0076      |
| 3_Regression       | Polynomial deg=2 (log)               | 13.84 ± 2.21           | 9.07 ± 0.43           | 9.16 ± 0.27              | 0.8853 ± 0.0319      |
| 3_Regression       | ElasticNet (raw)                     | 14.19 ± 1.09           | 10.26 ± 0.44          | 11.03 ± 0.35             | 0.8813 ± 0.0087      |
| 3_Regression       | Ridge (log)                          | 14.19 ± 2.13           | 9.30 ± 0.46           | 9.37 ± 0.30              | 0.8797 ± 0.0307      |
| 3_Regression       | LinearRegression (log)               | 14.19 ± 2.11           | 9.31 ± 0.46           | 9.38 ± 0.30              | 0.8797 ± 0.0303      |
| 3_Regression       | ElasticNet (log)                     | 14.22 ± 2.03           | 9.33 ± 0.46           | 9.39 ± 0.30              | 0.8794 ± 0.0289      |
| 3_Regression       | Lasso (log)                          | 14.22 ± 2.04           | 9.33 ± 0.46           | 9.38 ± 0.30              | 0.8794 ± 0.0290      |
| 5_Boosting         | AdaBoostRegressor (tuned)            | 16.43 ± 1.79           | 11.37 ± 0.57          | 11.58 ± 0.30             | 0.8403 ± 0.0258      |
| 6_ANN              | PyTorch MLP (ANN)                    | 17.26 ± 0.88           | 12.07 ± 0.25          | 11.99 ± 0.45             | 0.8240 ± 0.0079      |
| 4_Trees_Bagging_RF | BaggingRegressor                     | 19.56 ± 3.23           | 11.51 ± 0.70          | 11.35 ± 0.37             | 0.7731 ± 0.0557      |
| 4_Trees_Bagging_RF | RandomForestRegressor                | 20.64 ± 2.88           | 12.42 ± 0.64          | 12.33 ± 0.29             | 0.7481 ± 0.0489      |
| 4_Trees_Bagging_RF | DecisionTree (depth=6)               | 22.78 ± 3.04           | 14.22 ± 0.75          | 14.28 ± 0.40             | 0.6932 ± 0.0561      |

## 3. Master Classification Comparison Table (5-Fold CV Mean ± Std)
| Stage              | Model                                    | Accuracy (CV mean ± std)   | Precision (CV mean ± std)   | Recall (CV mean ± std)   | F1 (CV mean ± std)   | ROC-AUC (CV mean ± std)   | Gini (CV mean ± std)   |
|:-------------------|:-----------------------------------------|:---------------------------|:----------------------------|:-------------------------|:---------------------|:--------------------------|:-----------------------|
| 7_Final_Ensemble   | Final Ensemble (XGB + AdaBoost + LogReg) | 0.6800 ± 0.0171            | 0.6717 ± 0.0183             | 0.6885 ± 0.0193          | 0.6799 ± 0.0161      | 0.7574 ± 0.0188           | 0.5149 ± 0.0377        |
| 5_Boosting         | XGBClassifier (tuned+ES)                 | 0.6803 ± 0.0144            | 0.6726 ± 0.0126             | 0.6859 ± 0.0213          | 0.6791 ± 0.0158      | 0.7568 ± 0.0170           | 0.5137 ± 0.0341        |
| 5_Boosting         | AdaBoostClassifier (tuned)               | 0.6820 ± 0.0159            | 0.6742 ± 0.0165             | 0.6890 ± 0.0273          | 0.6812 ± 0.0173      | 0.7499 ± 0.0192           | 0.4998 ± 0.0385        |
| 3_Regression       | LogisticRegression (L2)                  | 0.6792 ± 0.0228            | 0.6709 ± 0.0196             | 0.6865 ± 0.0325          | 0.6785 ± 0.0251      | 0.7474 ± 0.0221           | 0.4947 ± 0.0442        |
| 3_Regression       | LogisticRegression (Poly deg=2)          | 0.6807 ± 0.0178            | 0.6747 ± 0.0176             | 0.6819 ± 0.0217          | 0.6782 ± 0.0184      | 0.7456 ± 0.0186           | 0.4912 ± 0.0371        |
| 4_Trees_Bagging_RF | RandomForestClassifier                   | 0.6765 ± 0.0068            | 0.6713 ± 0.0082             | 0.6758 ± 0.0249          | 0.6732 ± 0.0110      | 0.7380 ± 0.0155           | 0.4759 ± 0.0310        |
| 4_Trees_Bagging_RF | BaggingClassifier                        | 0.6670 ± 0.0151            | 0.6616 ± 0.0151             | 0.6662 ± 0.0192          | 0.6638 ± 0.0154      | 0.7338 ± 0.0141           | 0.4677 ± 0.0282        |
| 6_ANN              | PyTorch MLP (ANN)                        | 0.6585 ± 0.0207            | 0.6492 ± 0.0174             | 0.6692 ± 0.0322          | 0.6589 ± 0.0237      | 0.7282 ± 0.0213           | 0.4563 ± 0.0426        |
| 4_Trees_Bagging_RF | DecisionTree (depth=6)                   | 0.6413 ± 0.0171            | 0.6284 ± 0.0255             | 0.6788 ± 0.0425          | 0.6510 ± 0.0101      | 0.6839 ± 0.0218           | 0.3677 ± 0.0436        |

## 4. Decision Threshold Choice ('Likely to Sell Fast' Badge)
- **Default threshold (`0.50`):** Balanced Accuracy/F1 (`F1 = 0.6798`, `Precision = 0.6714`, `Recall = 0.6884`).
- **Chosen Business Badge Threshold (`0.56`):** Achieves **Precision = 0.7220** with **Recall = 0.5790** (`F1 = 0.6427`).
- **Business Rationale:** In a seller-facing 'Smart Price' portal, falsely promising a quick 30-day sale erodes seller trust more than conservatively withholding the badge. Setting the 'Likely to Sell Fast' threshold to require ≥72% precision ensures ~3 out of 4 badged flats truly close within 30 days, while keeping raw calibrated probabilities (`predict_proba`) for the portal UI and leaderboard scoring.

## 5. Error Analysis & Explainability Summary
- **Outlier Impact Diagnosis:** The 21 train-only `area_sqft` 10x typo rows (`price_lakh` up to 354L) exhibit RMSE = **55.84L**, whereas the 3,979 normal listings achieve RMSE = **12.09L** and R² = **0.9027**. Because `test.csv` has zero 10x area typos, keeping our fold-safe typo repair + raw-scale ensemble directly explains why test performance outpaces overall CV.
- **Top 5 TreeSHAP Drivers (`price_lakh`):** `est_base_price_lakh` (0.184), `amenities_score` (0.076), `floor` (0.059), `area_x_grade` (0.049), `log_est_base_price` (0.047)
- **Top 5 TreeSHAP Drivers (`sold_30d`):** `locality_ppsf` (0.408), `bhk` (0.305), `amenities_score` (0.276), `furnishing_ord` (0.161), `age_years` (0.152)

### Per-Locality Error & Discrimination Breakdown
| locality     |   count |    MAE |   median_price |   AUC |
|:-------------|--------:|-------:|---------------:|------:|
| Shivajinagar |     153 | 13.918 |         118.1  | 0.701 |
| Kharadi      |     336 | 10.859 |         100.95 | 0.723 |
| Baner        |     337 | 10.726 |         112.6  | 0.758 |
| Viman Nagar  |     296 | 10.649 |         116.1  | 0.749 |
| Aundh        |     283 | 10.378 |         108.7  | 0.762 |
| Kothrud      |     349 |  9.331 |         105.8  | 0.706 |
| Hinjewadi    |     397 |  8.784 |          94    | 0.743 |
| Wakad        |     430 |  8.663 |          86.25 | 0.706 |
| Hadapsar     |     375 |  8.373 |          80.5  | 0.74  |
| Katraj       |     371 |  7.111 |          69.1  | 0.716 |
| Pimpri       |     374 |  6.885 |          68.75 | 0.727 |
| Undri        |     299 |  6.535 |          65.3  | 0.716 |

## 6. Generated Stage 7 Artifacts
- `outputs/comparison_table.csv` (unified master table of every model across both targets)
- `outputs/figures/stage7_roc_threshold.png` (multi-model ROC curves & threshold trade-off)
- `outputs/figures/stage7_confusion_matrix.png` (default vs business threshold confusion matrices)
- `outputs/figures/stage7_residual_analysis.png` (actual vs predicted, residuals, locality MAE)
- `outputs/figures/stage7_shap_explainability.png` (exact TreeSHAP feature impact plots for both targets)
- `outputs/submission.csv` (final ensemble leaderboard submission)

<!-- V2_SYNC_START -->

---

## 7. Version Boundary: Deployed V2 Production Ensemble (Genuine 5×4 Nested CV + Cross-Fitted Target Encoding)
> **Strict Version Boundary & Validation Protocol:** Sections 1–6 above document the **Stage 3–7 V1 Model Ladder**. The deployed **V2 Production Ensemble** (`src/optimize_lb.py` → `outputs/models/nestworth_production.joblib`) uses **cross-fitted out-of-fold target encoding** (`EnhancedDomainEngineer.fit_transform_oof`, zero self-target leakage) and **genuine 5×4 nested stacking** where base models, ensemble weights, fast-sale thresholds, and locality-conditional split-conformal bands are fitted strictly inside each outer training partition before touching the outer validation fold.

- **Deployed V2 Regression Ensemble (`price_lakh`):** `Poly2+LocInter (clean-train)`: 0.535, `Poly2+LocInter (full-train)`: 0.123, `XGB_reg (clean-train)`: 0.166, `HistGB_reg (clean-train)`: 0.068, `MLP_reg (clean-train)`: 0.107
  - **Genuine 5×4 Nested CV (Clean Listings):** R² = **0.9046 ± 0.0079**, RMSE = **11.95 ± 0.50L**, MAE = **8.81 ± 0.28L**, MAPE = **9.27 ± 0.25%**
- **Deployed V2 Classification Ensemble (`sold_30d`):** `LogReg_v2 (L2)`: 0.041, `LogReg_v2 (Spline+L2)`: 0.430, `XGB_clf_v2`: 0.328, `HistGB_clf_v2`: 0.048, `AdaBoost_clf_v2`: 0.037, `MLP_clf_v2`: 0.116
  - **Genuine 5×4 Nested CV:** ROC-AUC = **0.7677 ± 0.0139**, Gini = **0.5355 ± 0.0277**, F1@0.50 = **0.6918 ± 0.0133**, Accuracy = **0.6908 ± 0.0113**
- **Genuine Nested OOF Combined Score:** **72.00** (Target: `66.6` | Baseline: `60.5`)
- **Public Leaderboard Status:** Reconfirmed live at **74.1** (`R² = 0.918`, `RMSE = 10.94L`, `MAE = 8.39L`, `ROC-AUC = 0.782`) on the cross-fitted genuine 5×4 nested-CV submission

### Independent Threshold Validation (Untouched Outer Folds)
- **Inner-Fold Calibration Target:** Precision ≥ `73.5%` (conservative buffer for `≥72%` business badge goal) → mean threshold = **`0.582`** (per-fold: `[0.57, 0.58, 0.59, 0.58, 0.59]`)
- **Untouched-Fold Operating Precision:** **73.59%** (95% Wilson CI: `[71.36%, 75.71%]`)
- **Untouched-Fold Operating Recall:** **58.87%** (95% Wilson CI: `[56.68%, 61.02%]`) | F1 = `0.6541` | Accuracy = `0.6927`

### Locality-Conditional Split-Conformal 80% Interval Audit (Untouched Outer Folds)
- **Overall Untouched Coverage:** **80.82%** (95% CI: `[79.57%, 82.02%]`)
- **Shivajinagar Undercoverage Remediation:** Replacing the single global relative band with locality-conditional finite-sample conformal quantiles lifted untouched Shivajinagar coverage from **68.0%** to **81.7%** (`±19.02%` band).

| Locality     |   Clean n | Conformal Band (±%)   | Conformal Coverage   | 95% Wilson CI   | Global-Band Cov (Prior)   |
|:-------------|----------:|:----------------------|:---------------------|:----------------|:--------------------------|
| Aundh        |       283 | ±15.03%               | 80.2%                | [75.2%, 84.4%]  | 79.1%                     |
| Baner        |       334 | ±15.04%               | 80.8%                | [76.3%, 84.7%]  | 80.5%                     |
| Hadapsar     |       373 | ±15.79%               | 80.4%                | [76.1%, 84.1%]  | 78.5%                     |
| Hinjewadi    |       397 | ±14.24%               | 79.6%                | [75.4%, 83.3%]  | 80.1%                     |
| Katraj       |       368 | ±15.72%               | 80.7%                | [76.4%, 84.4%]  | 76.9%                     |
| Kharadi      |       335 | ±15.14%               | 80.9%                | [76.3%, 84.8%]  | 79.4%                     |
| Kothrud      |       349 | ±13.45%               | 81.1%                | [76.6%, 84.9%]  | 84.5%                     |
| Pimpri       |       371 | ±14.87%               | 80.0%                | [75.7%, 83.8%]  | 79.8%                     |
| Shivajinagar |       153 | ±19.02%               | 81.7%                | [74.8%, 87.0%]  | 68.0%                     |
| Undri        |       296 | ±14.42%               | 81.4%                | [76.6%, 85.4%]  | 82.4%                     |
| Viman Nagar  |       294 | ±14.82%               | 81.6%                | [76.8%, 85.6%]  | 81.6%                     |
| Wakad        |       426 | ±14.73%               | 81.9%                | [78.0%, 85.3%]  | 81.7%                     |

### Residual Predictability Audit (`src/check_residuals.py`)
- Diagnostic Random Forest OOB R² fitted to leftover genuine nested OOF residuals: **`-0.0183`** (`price_lakh`) and **`-0.0111`** (`sold_30d`).
- **Scientific Interpretation:** Negative OOB R² establishes that the tested non-linear residual model did not improve over zero-residual prediction on these features; it does not mathematically prove an absolute Bayes-optimal noise ceiling.
<!-- V2_SYNC_END -->
