import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PolynomialFeatures

from src.config import FIG_DIR, SEED
from src.features import NestWorthFeatureEngineer, ENG_NUM_COLS, ENG_CAT_COLS, build_model_pipeline
from src.metrics import regression_metrics, classification_metrics
from src.cv_utils import load_data, get_folds, summarize_reg_folds, summarize_clf_folds, save_stage_outputs

sns.set_theme(style="whitegrid")

POLY_CORE_NUM = [
    "area_sqft_clean", "log_area_sqft", "bhk", "bathrooms", "age_years",
    "metro_km", "amenities_score", "school_rating_filled", "floor_ratio",
    "locality_ppsf", "est_base_price_lakh", "metro_x_premium",
]
POLY_REST_NUM = [c for c in ENG_NUM_COLS if c not in POLY_CORE_NUM]


def build_poly_pipeline(estimator, y_is_log=False, degree=2):
    poly_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
    ])
    rest_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    ct = ColumnTransformer([
        ("poly_num", poly_pipe, POLY_CORE_NUM),
        ("rest_num", rest_pipe, POLY_REST_NUM),
        ("cat", cat_pipe, ENG_CAT_COLS),
    ])
    return Pipeline([
        ("engineer", NestWorthFeatureEngineer(y_is_log=y_is_log)),
        ("preprocess", ct),
        ("model", estimator),
    ])


def run_regression_family():
    _, _, X, y_reg, y_clf, X_test = load_data()
    folds = get_folds(X, y_clf)

    reg_specs = [
        ("LinearRegression (raw)", lambda: build_model_pipeline(LinearRegression(), y_is_log=False), False),
        ("LinearRegression (log)", lambda: build_model_pipeline(LinearRegression(), y_is_log=True), True),
        ("Polynomial deg=2 (raw)", lambda: build_poly_pipeline(Ridge(alpha=50.0), y_is_log=False), False),
        ("Polynomial deg=2 (log)", lambda: build_poly_pipeline(Ridge(alpha=50.0), y_is_log=True), True),
        ("Ridge (raw)", lambda: build_model_pipeline(Ridge(alpha=10.0), y_is_log=False), False),
        ("Ridge (log)", lambda: build_model_pipeline(Ridge(alpha=10.0), y_is_log=True), True),
        ("Lasso (raw)", lambda: build_model_pipeline(Lasso(alpha=0.1, max_iter=5000, random_state=SEED), y_is_log=False), False),
        ("Lasso (log)", lambda: build_model_pipeline(Lasso(alpha=0.001, max_iter=5000, random_state=SEED), y_is_log=True), True),
        ("ElasticNet (raw)", lambda: build_model_pipeline(ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=5000, random_state=SEED), y_is_log=False), False),
        ("ElasticNet (log)", lambda: build_model_pipeline(ElasticNet(alpha=0.002, l1_ratio=0.5, max_iter=5000, random_state=SEED), y_is_log=True), True),
    ]

    reg_rows, oof_reg_dict, test_reg_dict = [], {}, {}
    print("\n=== STAGE 3: REGRESSION FAMILY (price_lakh: raw vs log1p) ===")
    for name, pipe_fn, is_log in reg_specs:
        oof = np.zeros(len(X))
        test_pred = np.zeros(len(X_test))
        fold_m = []

        for tr_idx, va_idx in folds:
            X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
            yr_tr, yr_va = y_reg[tr_idx], y_reg[va_idx]
            y_fit = np.log1p(yr_tr) if is_log else yr_tr

            pipe = pipe_fn()
            pipe.fit(X_tr, y_fit)
            pred_va = np.expm1(np.clip(pipe.predict(X_va), -5, 7)) if is_log else pipe.predict(X_va)
            pred_te = np.expm1(np.clip(pipe.predict(X_test), -5, 7)) if is_log else pipe.predict(X_test)

            pred_va = np.clip(pred_va, 0, None)
            pred_te = np.clip(pred_te, 0, None)
            oof[va_idx] = pred_va
            test_pred += pred_te / len(folds)
            fold_m.append(regression_metrics(yr_va, pred_va))

        row = summarize_reg_folds(name, "3_Regression", fold_m, oof, y_reg)
        reg_rows.append(row)
        oof_reg_dict[name] = oof
        test_reg_dict[name] = test_pred
        print(f"{name:26s} | R2={row['R2_mean']:.4f} ± {row['R2_std']:.4f} | RMSE={row['RMSE_mean']:.2f} | MAE={row['MAE_mean']:.2f}")

    # Standardized coefficients from Ridge (log) & Lasso sparsity check
    coef_pipe = build_model_pipeline(Ridge(alpha=10.0), y_is_log=True)
    coef_pipe.fit(X, np.log1p(y_reg))
    feat_names = [n.replace("num__", "").replace("cat__", "") for n in coef_pipe.named_steps["preprocess"].get_feature_names_out()]
    coef_df = pd.DataFrame({"feature": feat_names, "coef": coef_pipe.named_steps["model"].coef_})
    top_coefs = coef_df.reindex(coef_df["coef"].abs().sort_values(ascending=False).index).head(15)
    print("\n--- Top 15 Standardized Coefficients: Ridge (log1p price_lakh) ---")
    print(top_coefs.to_string(index=False))

    # Classification: Logistic Regression (Linear & Poly deg=2)
    clf_specs = [
        ("LogisticRegression (L2)", lambda: build_model_pipeline(LogisticRegression(max_iter=2000), y_is_log=False)),
        ("LogisticRegression (Poly deg=2)", lambda: build_poly_pipeline(LogisticRegression(max_iter=2000), y_is_log=False)),
    ]

    clf_rows, oof_clf_dict, test_clf_dict = [], {}, {}
    print("\n=== STAGE 3: LOGISTIC REGRESSION (sold_30d) ===")
    for name, pipe_fn in clf_specs:
        oof = np.zeros(len(X))
        test_pred = np.zeros(len(X_test))
        fold_m = []

        for tr_idx, va_idx in folds:
            X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
            yr_tr = y_reg[tr_idx]
            yc_tr, yc_va = y_clf[tr_idx], y_clf[va_idx]

            pipe = pipe_fn()
            pipe.fit(X_tr, yc_tr, engineer__price_lakh=yr_tr)
            prob_va = pipe.predict_proba(X_va)[:, 1]
            prob_te = pipe.predict_proba(X_test)[:, 1]

            oof[va_idx] = prob_va
            test_pred += prob_te / len(folds)
            fold_m.append(classification_metrics(yc_va, prob_va))

        row = summarize_clf_folds(name, "3_Regression", fold_m, oof, y_clf)
        clf_rows.append(row)
        oof_clf_dict[name] = oof
        test_clf_dict[name] = test_pred
        print(f"{name:32s} | AUC={row['ROC_AUC_mean']:.4f} ± {row['ROC_AUC_std']:.4f} | Gini={row['Gini_mean']:.4f} | F1={row['F1_mean']:.4f}")

    # Plot Regression & Logistic Coefficients
    logreg_pipe = build_model_pipeline(LogisticRegression(max_iter=2000), y_is_log=False)
    logreg_pipe.fit(X, y_clf, engineer__price_lakh=y_reg)
    lr_names = [n.replace("num__", "").replace("cat__", "") for n in logreg_pipe.named_steps["preprocess"].get_feature_names_out()]
    lr_df = pd.DataFrame({"feature": lr_names, "coef": logreg_pipe.named_steps["model"].coef_[0]})
    lr_top = lr_df.reindex(lr_df["coef"].abs().sort_values(ascending=False).index).head(15)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    top_plot = top_coefs.sort_values("coef")
    axes[0].barh(top_plot["feature"], top_plot["coef"], color=["#ef4444" if c < 0 else "#10b981" for c in top_plot["coef"]])
    axes[0].set_title("Top 15 Standardized Coefs — Ridge (log price_lakh)")
    axes[0].axvline(0, color="black", linewidth=0.8)

    lr_plot = lr_top.sort_values("coef")
    axes[1].barh(lr_plot["feature"], lr_plot["coef"], color=["#ef4444" if c < 0 else "#3b82f6" for c in lr_plot["coef"]])
    axes[1].set_title("Top 15 Log-Odds Coefs — LogisticRegression (sold_30d)")
    axes[1].axvline(0, color="black", linewidth=0.8)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "stage3_regression_coefficients.png", dpi=150)
    plt.close()

    save_stage_outputs("stage3_regression", reg_rows, clf_rows, oof_reg_dict, test_reg_dict, oof_clf_dict, test_clf_dict)


if __name__ == "__main__":
    run_regression_family()
