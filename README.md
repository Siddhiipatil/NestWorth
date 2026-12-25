# 🏠 NestWorth — Pune Housing Valuation & 30-Day Quick-Sale AI

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Nested OOF](https://img.shields.io/badge/Genuine%205x4%20Nested%20CV-72.00-10B981)
![Price R2](https://img.shields.io/badge/Nested%20Price%20R%C2%B2-0.9046-6366F1)
![Sale AUC](https://img.shields.io/badge/Nested%2030d%20AUC-0.7677-0EA5E9)
![Streamlit](https://img.shields.io/badge/App-Streamlit%20%2B%20Plotly-FF4B4B?logo=streamlit&logoColor=white)

**C-DAC PGCP-BDA ML Case Study Hackathon — PS1: NestWorth (Team 5)**  
An end-to-end, leak-free dual-target machine learning pipeline powering NestWorth's seller-facing **"Smart Price"** feature across 12 Pune localities (`4,000` training listings, `1,500` test listings).

---

## 📊 Performance Scorecard (Genuine 5×4 Nested CV)

| Metric | Target / Baseline | Genuine 5×4 Nested CV (Untouched Outer Folds) | Notes |
| :--- | :---: | :---: | :--- |
| **Combined Score** (`50·R² + 50·Gini`) | `66.6` target (`60.5` base) | **`72.00`** | Zero outer-fold or self-target leakage |
| **`price_lakh` (Regression)** | Maximize $R^2$ | **R² = `0.9046 ± 0.0079`** · RMSE `11.95 ± 0.50L` · MAE `8.81 ± 0.28L` | Clean-listing nested OOF |
| **`sold_30d` (Classification)** | Maximize Gini / AUC | **ROC-AUC = `0.7677 ± 0.0139`** · Gini `0.5355 ± 0.0277` · F1 `0.6918 ± 0.0133` | Untouched outer folds |
| **Fast-Sale Badge (`≥0.582`)** | ≥ 72.0% Precision goal | **Precision = `73.59%`** (95% CI: `71.4–75.7%`) | Recall `58.9%` on untouched folds |
| **80% Price Intervals** | Locality-Conformal | **Overall Coverage = `80.82%`** (Shivajinagar: `81.7%`) | Finite-sample split-conformal per locality |

> **Public Leaderboard Note:** Reconfirmed live at **74.1** (`R² = 0.918`, `RMSE = 10.94L`, `MAE = 8.39L`, `ROC-AUC = 0.782`) on the cross-fitted genuine 5×4 nested-CV submission.

---

## 🔎 Key Engineering & Domain Highlights

* **Zero Self-Target Leakage & True Nested Stacking:** `EnhancedDomainEngineer.fit_transform_oof()` cross-fits `loc_ppsf` and `loc_med_price` out-of-fold (verified with a `delta == 0.0` perturbation unit test in `src/verify_v2_pipeline.py`), while `src/optimize_lb.py` runs genuine 5×4 nested stacking so outer validation folds never influence meta-weights, thresholds, or conformal bands.
* **Three Non-Linear Liquidity Discoveries:**
  1. **2 BHK Sweet Spot:** 30-day closing peaks at `61.7%` for 2 BHK vs `43.5%` (1 BHK), `43.3%` (3 BHK), and `24.1%` (4 BHK).
  2. **Festive / FY Spikes:** Listings close fastest in Oct (`65.6%`), Nov (`59.6%`), and Mar (`56.7%`) vs Sep (`39.1%`) and Jul (`42.6%`).
  3. **Building Age Cliff:** Flats older than 25 years drop to an `11.0%` 30-day sale rate vs `50%–53%` for 0–15 years.
* **Locality-Conditional Conformal Uncertainty:** Replacing a single global relative error band with per-locality finite-sample conformal quantiles corrected high-variance micro-market undercoverage (lifting Shivajinagar from `68.0%` to `81.7%`).
* **Residual Predictability Audit (`src/check_residuals.py`):** A diagnostic Random Forest trained on leftover nested OOF residuals yields negative OOB R² (`-0.0183` price / `-0.0111` sold_30d), confirming the tested non-linear residual model found no remaining predictable structure in these features.
* **Explainability Clarity:** Exact global **TreeSHAP** plots live in `outputs/figures/stage7_shap_explainability.png`, while `app/app.py` provides clearly labeled **Baseline-Relative Feature Sensitivity** alongside interactive **What-If Sliders** (+100 sq ft, +1 BHK, +1 km metro across all 12 localities).

---

## 🚀 Quickstart & One-Command Reproduction

```bash
# 1. Create and activate virtual environment
python -m venv .venv
source .venv/Scripts/activate          # Windows Git Bash / UCRT64
# .\.venv\Scripts\Activate.ps1         # Windows PowerShell

# 2. Install dependencies (or use requirements-lock.txt for exact tested pins)
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu

# 3. Reproduce all 7 stages, V2 5x4 nested stacking, audits, docs, submission & model bundle
python run_all.py
```

### Launch the Interactive "Smart Price" App
```bash
streamlit run app/app.py
```

Pre-loaded with the **Baner · 2 BHK · 950 sq ft · 8 yrs · Semi-furnished** demo story—showing fair price with locality-conditional conformal 80% range, 30-day quick-sale gauge & badge, top 3 baseline-relative feature sensitivities, and the **+5 bonus What-If Simulator** + 12-locality sensitivity matrix.

---

## 📁 Repository Map

```text
NestWorth/
├── app/app.py                      # Custom dark PropTech Streamlit + Plotly app
├── notebooks/01_eda.ipynb          # Executed Stage 1 EDA notebook (7 insights + embedded charts)
├── src/
│   ├── features.py                 # V1 sklearn Pipeline / ColumnTransformer
│   ├── verify_pipeline.py          # V1 5-fold leakage audit
│   ├── models_regression.py        # Stage 3: Linear, Poly2, Ridge, Lasso, ElasticNet, LogReg
│   ├── models_trees.py             # Stage 4: Depth-tuned DT, Bagging, Random Forest (OOB)
│   ├── models_boosting.py          # Stage 5: CV-tuned AdaBoost & XGBoost (early stopping)
│   ├── models_ann.py               # Stage 6: PyTorch TabularMLP + learning curves
│   ├── evaluate.py                 # Stage 7: V1 master table, ROC, CM, residuals, TreeSHAP
│   ├── optimize_lb.py              # Stage 7b: V2 cross-fitted TE + genuine 5x4 nested stacking
│   ├── verify_v2_pipeline.py       # Stage 7c: V2 self-target isolation & nested-CV audit
│   ├── check_residuals.py          # Stage 7d: Residual Predictability Audit
│   ├── train_production.py         # Full-train V2 production bundle (fail-fast from audit JSON)
│   └── sync_docs.py                # Syncs comparison_table, evaluation_report, MODEL_CARD & README
├── outputs/
│   ├── comparison_table.csv        # Unified V1 + V2 nested-CV comparison table
│   ├── evaluation_report.md        # Complete Stage 7 report + V1/V2 version boundary
│   ├── results/                    # JSON metrics, v2_validation_audit.json, residual_audit.json
│   ├── figures/                    # All EDA, tree, learning curve, ROC, CM, residual & SHAP plots
│   ├── models/nestworth_production.joblib
│   └── submission.csv              # Verified 1,500-row leaderboard submission
├── MODEL_CARD.md                   # Synchronized Model Card
├── run_all.py                      # One-command full pipeline + automated final verification
├── requirements.txt                # Clean dependency specification
└── requirements-lock.txt           # Exact tested environment lockfile
```

---

## 👥 Team 5
- **Ishan Srivastav** (Team Lead — Architecture, Nested Evaluation, Ensemble & Story)
- **Ankita Rajendra Hiwale** · **Harshavardhan Tarachand Dhole** · **Kshitij Dhiraj Jaiswal** · **Rutik Bhupal Dhere** · **Siddhi Sandip Patil**
