"""
Genuine 5x4 Nested Stacking & Cross-Fitted Target Encoding for V2 Production Models.

Validation Guarantees:
1. Zero self-target leakage: EnhancedDomainEngineer.fit_transform_oof() computes
   loc_ppsf and loc_med_price for every training row strictly from out-of-fold splits.
2. Genuine nested CV: For each of the 5 outer folds, base models are trained across
   4 inner folds strictly inside outer_train to generate isolated inner OOF predictions.
   Ensemble weights, business badge threshold, and locality-conditional finite-sample
   conformal 80% intervals are fitted strictly on those inner OOFs, then evaluated on
   the completely untouched outer validation fold.
"""
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingRegressor, HistGradientBoostingClassifier,
    AdaBoostClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV, LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PolynomialFeatures, SplineTransformer
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBRegressor, XGBClassifier

from src.config import OUTPUT_DIR, SEED, ID_COL, TARGET_REG, TARGET_CLF
from src.cv_utils import load_data, get_folds, RESULTS_DIR, PREDS_DIR
from src.metrics import regression_metrics, classification_metrics, leaderboard_score

PRIME_LOCS = {"Shivajinagar", "Viman Nagar", "Baner", "Aundh", "Kothrud", "Kharadi"}
FURN_MAP = {"Unfurnished": 0, "Semi-furnished": 1, "Furnished": 2}
GRADE_MAP = {"C": 0, "B": 1, "A": 2}

REG_NAMES = [
    "Poly2+LocInter (clean-train)",
    "Poly2+LocInter (full-train)",
    "XGB_reg (clean-train)",
    "HistGB_reg (clean-train)",
    "MLP_reg (clean-train)",
]
CLF_NAMES = [
    "LogReg_v2 (L2)",
    "LogReg_v2 (Spline+L2)",
    "XGB_clf_v2",
    "HistGB_clf_v2",
    "AdaBoost_clf_v2",
    "MLP_clf_v2",
]


class EnhancedDomainEngineer(BaseEstimator, TransformerMixin):
    """Leak-free V2 feature engineer supporting cross-fitted target encoding."""
    def __init__(self, smoothing=5.0):
        self.smoothing = smoothing

    def _fix_area(self, df):
        area = df["area_sqft"].astype(float).copy()
        expected = df["bhk"].map(self.bhk_area_med_).fillna(self.global_area_med_)
        typo = area > 3.5 * expected
        area.loc[typo] = area.loc[typo] / 10.0
        return area, typo.astype(int)

    def fit(self, X, y=None, price_lakh=None):
        df = X.copy()
        self.global_area_med_ = float(df["area_sqft"].median())
        self.bhk_area_med_ = df.groupby("bhk")["area_sqft"].median().to_dict()
        self.loc_school_med_ = df.groupby("locality")["school_rating"].median().to_dict()
        self.global_school_med_ = float(df["school_rating"].median())

        clean_area, typo = self._fix_area(df)
        target_p = price_lakh if price_lakh is not None else y
        if target_p is not None:
            tp = np.asarray(target_p, dtype=float)
            ok = (typo.values == 0)
            ppsf = (tp[ok] * 1e5) / np.clip(clean_area.values[ok], 1.0, None)
            self.global_ppsf_ = float(np.median(ppsf))
            s = pd.DataFrame({"loc": df["locality"].values[ok], "ppsf": ppsf, "p": tp[ok]})
            grp = s.groupby("loc")["ppsf"].agg(["count", "mean"])
            self.loc_ppsf_ = (
                (grp["count"] * grp["mean"] + self.smoothing * self.global_ppsf_)
                / (grp["count"] + self.smoothing)
            ).to_dict()
            self.loc_med_price_ = s.groupby("loc")["p"].median().to_dict()
            self.global_med_price_ = float(np.median(tp[ok]))
        else:
            self.global_ppsf_, self.loc_ppsf_, self.loc_med_price_, self.global_med_price_ = 8000.0, {}, {}, 90.0
        return self

    def transform(self, X):
        df = X.copy()
        clean_area, typo = self._fix_area(df)
        df["area_clean"] = clean_area
        df["log_area"] = np.log1p(clean_area)
        df["area_typo"] = typo

        df["school_missing"] = df["school_rating"].isna().astype(int)
        df["school_filled"] = df["school_rating"].fillna(
            df["locality"].map(self.loc_school_med_).fillna(self.global_school_med_)
        )

        df["floor_ratio"] = (df["floor"] / df["total_floors"].replace(0, np.nan)).clip(0, 1)
        df["is_top_floor"] = (df["floor"] >= df["total_floors"]).astype(int)
        df["is_ground_floor"] = (df["floor"] == 0).astype(int)
        df["area_per_bhk"] = clean_area / df["bhk"].replace(0, np.nan)
        df["bath_to_bhk"] = df["bathrooms"] / df["bhk"].replace(0, np.nan)

        df["furn_ord"] = df["furnishing"].map(FURN_MAP).fillna(1)
        df["is_furnished"] = (df["furnishing"] == "Furnished").astype(int)
        df["grade_ord"] = df["builder_grade"].map(GRADE_MAP).fillna(1)
        df["is_grade_a"] = (df["builder_grade"] == "A").astype(int)

        df["is_2bhk"] = (df["bhk"] == 2).astype(int)
        df["is_4bhk"] = (df["bhk"] == 4).astype(int)
        df["is_old_gt25"] = (df["age_years"] > 25).astype(int)
        df["is_old_gt15"] = (df["age_years"] > 15).astype(int)
        df["is_new_le2"] = (df["age_years"] <= 2).astype(int)
        df["is_festive_month"] = df["listing_month"].isin([3, 10, 11]).astype(int)
        df["is_slow_month"] = df["listing_month"].isin([7, 9]).astype(int)
        df["near_metro_1km"] = (df["metro_km"] <= 1.0).astype(int)
        df["far_metro_5km"] = (df["metro_km"] >= 5.0).astype(int)
        df["log_metro"] = np.log1p(df["metro_km"])
        df["log_age"] = np.log1p(df["age_years"])

        df["loc_ppsf"] = df["locality"].map(self.loc_ppsf_).fillna(self.global_ppsf_)
        df["loc_med_price"] = df["locality"].map(self.loc_med_price_).fillna(self.global_med_price_)
        df["est_base_price"] = (df["loc_ppsf"] * clean_area) / 1e5
        df["log_est_base_price"] = np.log1p(np.clip(df["est_base_price"], 0, None))
        df["is_prime_loc"] = df["locality"].isin(PRIME_LOCS).astype(int)
        df["metro_x_prime"] = df["metro_km"] * df["is_prime_loc"]
        df["area_x_grade"] = clean_area * (df["grade_ord"] + 1)
        df["area_x_furn"] = clean_area * (df["furn_ord"] + 1)
        df["area_x_age"] = clean_area * df["age_years"] / 100.0
        df["area_x_amen"] = clean_area * df["amenities_score"] / 100.0
        df["est_price_x_grade"] = df["est_base_price"] * df["grade_ord"]
        df["est_price_x_age"] = df["est_base_price"] * df["age_years"] / 10.0

        df["bhk_cat"] = df["bhk"].astype(str)
        df["month_cat"] = df["listing_month"].astype(str)
        return df.drop(columns=["area_sqft", "school_rating"], errors="ignore")

    def fit_transform_oof(self, X, price_lakh, y_strat, n_splits=5, seed=SEED):
        """
        Cross-fitted target encoding for training rows (zero self-target leakage):
        each training row's loc_ppsf and loc_med_price are computed without its own
        inner fold, while self is fitted on the full training partition for val/test.
        """
        tp = np.asarray(price_lakh, dtype=float)
        ys = np.asarray(y_strat, dtype=int)
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

        parts = []
        for f_tr, f_va in skf.split(X, ys):
            fold_eng = EnhancedDomainEngineer(smoothing=self.smoothing)
            fold_eng.fit(X.iloc[f_tr], price_lakh=tp[f_tr])
            parts.append(fold_eng.transform(X.iloc[f_va]))

        self.fit(X, price_lakh=tp)
        return pd.concat(parts, axis=0).loc[X.index]


NUM_V2 = [
    "area_clean", "log_area", "area_typo", "school_missing", "school_filled",
    "bhk", "bathrooms", "floor", "total_floors", "age_years", "parking_slots",
    "metro_km", "amenities_score", "floor_ratio", "is_top_floor", "is_ground_floor",
    "area_per_bhk", "bath_to_bhk", "furn_ord", "is_furnished", "grade_ord", "is_grade_a",
    "is_2bhk", "is_4bhk", "is_old_gt25", "is_old_gt15", "is_new_le2",
    "is_festive_month", "is_slow_month", "near_metro_1km", "far_metro_5km",
    "log_metro", "log_age", "loc_ppsf", "loc_med_price", "est_base_price",
    "log_est_base_price", "is_prime_loc", "metro_x_prime", "area_x_grade",
    "area_x_furn", "area_x_age", "area_x_amen", "est_price_x_grade", "est_price_x_age"
]
POLY_CORE = [
    "area_clean", "log_area", "bhk", "bathrooms", "age_years", "metro_km",
    "amenities_score", "school_filled", "floor_ratio", "floor", "parking_slots",
    "furn_ord", "grade_ord", "loc_ppsf", "est_base_price", "metro_x_prime"
]
POLY_REST = [c for c in NUM_V2 if c not in POLY_CORE]
CAT_V2 = ["locality", "furnishing", "facing", "builder_grade", "bhk_cat", "month_cat"]


def make_reg_matrices_multi(df_tr, df_eval_list):
    ct_poly = ColumnTransformer([
        ("poly", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("p", PolynomialFeatures(2, include_bias=False)),
        ]), POLY_CORE),
        ("rest", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
        ]), POLY_REST),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_V2),
    ])
    loc_ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    L_tr = loc_ohe.fit_transform(df_tr[["locality"]])

    def add_loc_inter(M, L, df):
        a = df["area_clean"].values[:, None] / 1000.0
        m = df["metro_km"].values[:, None] / 5.0
        g = df["grade_ord"].values[:, None]
        return np.hstack([M, L * a, L * m, L * g])

    Xtr = add_loc_inter(ct_poly.fit_transform(df_tr), L_tr, df_tr)
    eval_mats = [
        add_loc_inter(ct_poly.transform(df_e), loc_ohe.transform(df_e[["locality"]]), df_e)
        for df_e in df_eval_list
    ]
    return Xtr, eval_mats


def make_tree_matrices_multi(df_tr, df_eval_list, scale=False):
    num_steps = [("imp", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("sc", StandardScaler()))
    ct = ColumnTransformer([
        ("num", Pipeline(num_steps), NUM_V2),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_V2),
    ])
    Xtr = ct.fit_transform(df_tr)
    return Xtr, [ct.transform(df_e) for df_e in df_eval_list]


def make_spline_matrices_multi(df_tr, df_eval_list):
    ct_sp = ColumnTransformer([
        ("sp", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("sp", SplineTransformer(n_knots=5, degree=3)),
        ]), ["area_clean", "age_years", "metro_km", "amenities_score", "school_filled", "floor_ratio", "est_base_price"]),
        ("num", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
        ]), ["is_2bhk", "is_4bhk", "is_old_gt25", "is_festive_month", "is_slow_month",
             "is_prime_loc", "is_furnished", "is_grade_a", "metro_x_prime", "parking_slots"]),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_V2),
    ])
    Xtr = ct_sp.fit_transform(df_tr)
    return Xtr, [ct_sp.transform(df_e) for df_e in df_eval_list]


def make_reg_matrices(df_tr, df_va, df_te):
    Xtr, (Xva, Xte) = make_reg_matrices_multi(df_tr, [df_va, df_te])
    return Xtr, Xva, Xte


def make_tree_matrices(df_tr, df_va, df_te, scale=False):
    Xtr, (Xva, Xte) = make_tree_matrices_multi(df_tr, [df_va, df_te], scale=scale)
    return Xtr, Xva, Xte


def make_spline_matrices(df_tr, df_va, df_te):
    Xtr, (Xva, Xte) = make_spline_matrices_multi(df_tr, [df_va, df_te])
    return Xtr, Xva, Xte


def finite_conformal_quantile(scores, alpha=0.20):
    arr = np.asarray(scores, dtype=float)
    n = len(arr)
    if n == 0:
        return 0.15
    level = min(1.0, np.ceil((1.0 - alpha) * (n + 1)) / n)
    return float(np.quantile(arr, level, method="higher"))


def wilson_ci(successes, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = successes / n
    denom = 1.0 + (z ** 2) / n
    center = (p + (z ** 2) / (2 * n)) / denom
    margin = (z * np.sqrt((p * (1 - p) + (z ** 2) / (4 * n)) / n)) / denom
    return float(max(0.0, center - margin)), float(min(1.0, center + margin))


def fit_predict_base_models(X_tr_raw, yr_tr, yc_tr, X_eval_list, seed_val):
    """
    Fits all V2 regression and classification base models strictly on (X_tr_raw, yr_tr, yc_tr)
    using cross-fitted target encoding for training rows and full-partition encoding for eval sets.
    """
    tr_bhk_m = X_tr_raw.groupby("bhk")["area_sqft"].median()
    tr_ok = (X_tr_raw["area_sqft"].values <= 3.5 * X_tr_raw["bhk"].map(tr_bhk_m).values)
    yr_tr_clean = yr_tr[tr_ok]

    # Cross-fitted target encoding for training rows -> zero self-target leakage
    eng = EnhancedDomainEngineer(smoothing=5.0)
    df_tr_full = eng.fit_transform_oof(X_tr_raw, yr_tr, yc_tr, n_splits=5, seed=seed_val)
    df_tr_clean = df_tr_full.iloc[tr_ok]
    df_eval_list = [eng.transform(df_e) for df_e in X_eval_list]

    n_eval = len(X_eval_list)
    reg_preds = [{} for _ in range(n_eval)]
    clf_preds = [{} for _ in range(n_eval)]

    # --- REGRESSION BASE MODELS ---
    Xtr_pc, eval_pc = make_reg_matrices_multi(df_tr_clean, df_eval_list)
    m_pc = RidgeCV(alphas=np.logspace(0, 3, 25)).fit(Xtr_pc, yr_tr_clean)
    for i, Xe in enumerate(eval_pc):
        reg_preds[i]["Poly2+LocInter (clean-train)"] = np.clip(m_pc.predict(Xe), 5.0, None)

    Xtr_pf, eval_pf = make_reg_matrices_multi(df_tr_full, df_eval_list)
    m_pf = RidgeCV(alphas=np.logspace(0, 3, 25)).fit(Xtr_pf, yr_tr)
    for i, Xe in enumerate(eval_pf):
        reg_preds[i]["Poly2+LocInter (full-train)"] = np.clip(m_pf.predict(Xe), 5.0, None)

    Xtr_tc, eval_tc = make_tree_matrices_multi(df_tr_clean, df_eval_list, scale=False)
    m_xr = XGBRegressor(
        n_estimators=550, max_depth=3, learning_rate=0.03, subsample=0.8,
        colsample_bytree=0.75, min_child_weight=4, reg_lambda=4.0, reg_alpha=0.5,
        tree_method="hist", random_state=seed_val, n_jobs=-1
    ).fit(Xtr_tc, yr_tr_clean)
    for i, Xe in enumerate(eval_tc):
        reg_preds[i]["XGB_reg (clean-train)"] = np.clip(m_xr.predict(Xe), 5.0, None)

    m_hr = HistGradientBoostingRegressor(
        max_iter=350, max_depth=4, learning_rate=0.035, min_samples_leaf=15,
        l2_regularization=3.0, random_state=seed_val
    ).fit(Xtr_tc, yr_tr_clean)
    for i, Xe in enumerate(eval_tc):
        reg_preds[i]["HistGB_reg (clean-train)"] = np.clip(m_hr.predict(Xe), 5.0, None)

    Xtr_sc, eval_sc = make_tree_matrices_multi(df_tr_clean, df_eval_list, scale=True)
    m_mr = MLPRegressor(
        hidden_layer_sizes=(128, 64), alpha=1.0, learning_rate_init=0.005,
        early_stopping=True, max_iter=300, random_state=seed_val
    ).fit(Xtr_sc, yr_tr_clean)
    for i, Xe in enumerate(eval_sc):
        reg_preds[i]["MLP_reg (clean-train)"] = np.clip(m_mr.predict(Xe), 5.0, None)

    # --- CLASSIFICATION BASE MODELS ---
    Xtr_cs, eval_cs = make_tree_matrices_multi(df_tr_full, df_eval_list, scale=True)
    Xtr_ct, eval_ct = make_tree_matrices_multi(df_tr_full, df_eval_list, scale=False)
    Xtr_sp, eval_sp = make_spline_matrices_multi(df_tr_full, df_eval_list)

    m_lr = LogisticRegression(max_iter=2000).fit(Xtr_cs, yc_tr)
    for i, Xe in enumerate(eval_cs):
        clf_preds[i]["LogReg_v2 (L2)"] = m_lr.predict_proba(Xe)[:, 1]

    m_lr_sp = LogisticRegression(max_iter=2000).fit(Xtr_sp, yc_tr)
    for i, Xe in enumerate(eval_sp):
        clf_preds[i]["LogReg_v2 (Spline+L2)"] = m_lr_sp.predict_proba(Xe)[:, 1]

    m_xc = XGBClassifier(
        n_estimators=320, max_depth=2, learning_rate=0.04, subsample=0.8,
        colsample_bytree=0.7, min_child_weight=5, reg_lambda=4.0, reg_alpha=0.5,
        tree_method="hist", random_state=seed_val, n_jobs=-1
    ).fit(Xtr_ct, yc_tr)
    for i, Xe in enumerate(eval_ct):
        clf_preds[i]["XGB_clf_v2"] = m_xc.predict_proba(Xe)[:, 1]

    m_hc = HistGradientBoostingClassifier(
        max_iter=220, max_depth=3, learning_rate=0.035, min_samples_leaf=25,
        l2_regularization=4.0, random_state=seed_val
    ).fit(Xtr_ct, yc_tr)
    for i, Xe in enumerate(eval_ct):
        clf_preds[i]["HistGB_clf_v2"] = m_hc.predict_proba(Xe)[:, 1]

    m_ac = AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=2, random_state=SEED),
        n_estimators=150, learning_rate=0.08, random_state=seed_val
    ).fit(Xtr_ct, yc_tr)
    for i, Xe in enumerate(eval_ct):
        clf_preds[i]["AdaBoost_clf_v2"] = m_ac.predict_proba(Xe)[:, 1]

    m_mc = MLPClassifier(
        hidden_layer_sizes=(64, 32), alpha=2.0, learning_rate_init=0.002,
        early_stopping=True, max_iter=200, random_state=seed_val
    ).fit(Xtr_cs, yc_tr)
    for i, Xe in enumerate(eval_cs):
        clf_preds[i]["MLP_clf_v2"] = m_mc.predict_proba(Xe)[:, 1]

    return reg_preds, clf_preds


def main():
    _, test, X, y_reg, y_clf, X_test = load_data()
    outer_folds = get_folds(X, y_clf)
    localities = sorted(X["locality"].unique().tolist())

    bhk_med_all = X.groupby("bhk")["area_sqft"].median()
    clean_mask_all = (X["area_sqft"] <= 3.5 * X["bhk"].map(bhk_med_all)).values

    outer_base_oof_reg = {k: np.zeros(len(X)) for k in REG_NAMES}
    outer_base_oof_clf = {k: np.zeros(len(X)) for k in CLF_NAMES}

    nested_oof_r = np.zeros(len(X))
    nested_test_r = np.zeros(len(X_test))
    nested_oof_c = np.zeros(len(X))
    nested_test_c = np.zeros(len(X_test))

    fold_reg_weights, fold_clf_weights = [], []
    fold_reg_clean_metrics, fold_clf_metrics = [], []
    fold_thresholds, fold_global_q80s = [], []
    fold_loc_q80s = {loc: [] for loc in localities}

    untouched_badge_pred = np.zeros(len(X), dtype=int)
    untouched_covered_global = np.zeros(len(X), dtype=bool)
    untouched_covered_local = np.zeros(len(X), dtype=bool)

    eps = 1e-6
    INNER_SPLITS = 4
    INNER_PREC_TARGET = 0.735  # Conservative inner target so untouched outer precision clears >=72%

    print("=== RUNNING GENUINE 5x4 NESTED STACKING WITH CROSS-FITTED TARGET ENCODING ===")
    for outer_idx, (tr_outer, va_outer) in enumerate(outer_folds, 1):
        X_tr_out = X.iloc[tr_outer]
        yr_tr_out = y_reg[tr_outer]
        yc_tr_out = y_clf[tr_outer]

        X_va_out = X.iloc[va_outer]
        yr_va_out = y_reg[va_outer]
        yc_va_out = y_clf[va_outer]

        # ------------------------------------------------------------------
        # STEP 1: INNER 4-FOLD CV STRICTLY INSIDE tr_outer (va_outer UNTOUCHED)
        # ------------------------------------------------------------------
        inner_skf = StratifiedKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=SEED + 100 * outer_idx)
        inner_oof_r = {k: np.zeros(len(tr_outer)) for k in REG_NAMES}
        inner_oof_c = {k: np.zeros(len(tr_outer)) for k in CLF_NAMES}

        for inner_idx, (in_tr, in_va) in enumerate(inner_skf.split(X_tr_out, yc_tr_out), 1):
            r_list, c_list = fit_predict_base_models(
                X_tr_out.iloc[in_tr],
                yr_tr_out[in_tr],
                yc_tr_out[in_tr],
                [X_tr_out.iloc[in_va]],
                seed_val=SEED + 100 * outer_idx + inner_idx,
            )
            for k in REG_NAMES:
                inner_oof_r[k][in_va] = r_list[0][k]
            for k in CLF_NAMES:
                inner_oof_c[k][in_va] = c_list[0][k]

        # ------------------------------------------------------------------
        # STEP 2: FIT WEIGHTS, THRESHOLD & LOCALITY CONFORMAL BANDS ON INNER OOF
        # ------------------------------------------------------------------
        tr_out_bhk = X_tr_out.groupby("bhk")["area_sqft"].median()
        tr_out_clean = (X_tr_out["area_sqft"].values <= 3.5 * X_tr_out["bhk"].map(tr_out_bhk).values)

        R_in = np.column_stack([inner_oof_r[k] for k in REG_NAMES])
        res_r = minimize(
            lambda w: float(np.mean((yr_tr_out[tr_out_clean] - R_in[tr_out_clean] @ w) ** 2)),
            np.ones(len(REG_NAMES)) / len(REG_NAMES),
            bounds=[(0.0, 1.0)] * len(REG_NAMES),
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        )
        wr = res_r.x / np.sum(res_r.x)
        fold_reg_weights.append(wr)

        # Calibrate global & locality-conditional finite-sample conformal 80% relative bands
        in_blend_r = np.clip(R_in @ wr, 5.0, None)
        rel_err_in_clean = np.abs(yr_tr_out[tr_out_clean] - in_blend_r[tr_out_clean]) / np.clip(in_blend_r[tr_out_clean], 1.0, None)
        q80_global = finite_conformal_quantile(rel_err_in_clean, alpha=0.20)
        fold_global_q80s.append(q80_global)

        in_locs_clean = X_tr_out["locality"].values[tr_out_clean]
        loc_q80_fold = {}
        for loc in localities:
            m_l = in_locs_clean == loc
            q_l = finite_conformal_quantile(rel_err_in_clean[m_l], alpha=0.20) if m_l.sum() >= 30 else q80_global
            loc_q80_fold[loc] = q_l
            fold_loc_q80s[loc].append(q_l)

        # Optimize classification ensemble weights strictly on inner OOF log-loss
        C_in = np.column_stack([inner_oof_c[k] for k in CLF_NAMES])
        def inner_logloss(w):
            p = np.clip(C_in @ w, eps, 1 - eps)
            return float(-np.mean(yc_tr_out * np.log(p) + (1 - yc_tr_out) * np.log(1 - p)))

        res_c = minimize(
            inner_logloss,
            np.ones(len(CLF_NAMES)) / len(CLF_NAMES),
            bounds=[(0.0, 1.0)] * len(CLF_NAMES),
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        )
        wc = res_c.x / np.sum(res_c.x)
        fold_clf_weights.append(wc)

        # Select conservative operating threshold on inner OOF so untouched precision clears >=72%
        in_blend_c = np.clip(C_in @ wc, 0.0, 1.0)
        th_f = 0.58
        for t in np.linspace(0.45, 0.75, 61):
            if classification_metrics(yc_tr_out, in_blend_c, threshold=float(t))["Precision"] >= INNER_PREC_TARGET:
                th_f = round(float(t), 3)
                break
        fold_thresholds.append(th_f)

        # ------------------------------------------------------------------
        # STEP 3: REFIT BASE MODELS ON FULL tr_outer -> PREDICT UNTOUCHED va_outer & TEST
        # ------------------------------------------------------------------
        (va_reg_dict, te_reg_dict), (va_clf_dict, te_clf_dict) = fit_predict_base_models(
            X_tr_out, yr_tr_out, yc_tr_out, [X_va_out, X_test], seed_val=SEED + 1000 + outer_idx
        )
        for k in REG_NAMES:
            outer_base_oof_reg[k][va_outer] = va_reg_dict[k]
        for k in CLF_NAMES:
            outer_base_oof_clf[k][va_outer] = va_clf_dict[k]

        R_va = np.column_stack([va_reg_dict[k] for k in REG_NAMES])
        R_te = np.column_stack([te_reg_dict[k] for k in REG_NAMES])
        pred_va_r = np.clip(R_va @ wr, 5.0, None)
        pred_te_r = np.clip(R_te @ wr, 5.0, None)
        nested_oof_r[va_outer] = pred_va_r
        nested_test_r += pred_te_r / len(outer_folds)

        C_va = np.column_stack([va_clf_dict[k] for k in CLF_NAMES])
        C_te = np.column_stack([te_clf_dict[k] for k in CLF_NAMES])
        prob_va_c = np.clip(C_va @ wc, 0.0, 1.0)
        prob_te_c = np.clip(C_te @ wc, 0.0, 1.0)
        nested_oof_c[va_outer] = prob_va_c
        nested_test_c += prob_te_c / len(outer_folds)

        # Evaluate untouched outer fold metrics, badge precision, and conformal interval coverage
        va_clean_rel = clean_mask_all[va_outer]
        fold_reg_clean_metrics.append(regression_metrics(yr_va_out[va_clean_rel], pred_va_r[va_clean_rel]))
        fold_clf_metrics.append(classification_metrics(yc_va_out, prob_va_c))

        untouched_badge_pred[va_outer] = (prob_va_c >= th_f).astype(int)
        va_rel_err = np.abs(yr_va_out - pred_va_r) / np.clip(pred_va_r, 1.0, None)
        untouched_covered_global[va_outer] = va_rel_err <= q80_global
        va_loc_bands = np.array([loc_q80_fold[loc] for loc in X_va_out["locality"].values])
        untouched_covered_local[va_outer] = va_rel_err <= va_loc_bands

        print(
            f"  Outer Fold {outer_idx}/5 | Clean R2={fold_reg_clean_metrics[-1]['R2']:.4f} "
            f"| AUC={fold_clf_metrics[-1]['ROC_AUC']:.4f} | th={th_f:.3f} "
            f"| global_q80=±{q80_global*100:.1f}% | Shivajinagar_q80=±{loc_q80_fold['Shivajinagar']*100:.1f}%"
        )

    # Summarize cross-fitted weights & parameters
    mean_wr = np.mean(fold_reg_weights, axis=0)
    mean_wr = mean_wr / np.sum(mean_wr)
    mean_wc = np.mean(fold_clf_weights, axis=0)
    mean_wc = mean_wc / np.sum(mean_wc)
    mean_q80_global = float(np.mean(fold_global_q80s))
    mean_loc_q80 = {loc: round(float(np.mean(fold_loc_q80s[loc])), 5) for loc in localities}
    mean_th = round(float(np.mean(fold_thresholds)), 3)

    reg_w_map = {k: round(float(v), 4) for k, v in zip(REG_NAMES, mean_wr)}
    clf_w_map = {k: round(float(v), 4) for k, v in zip(CLF_NAMES, mean_wc)}

    nested_reg_clean_oof = regression_metrics(y_reg[clean_mask_all], nested_oof_r[clean_mask_all])
    nested_clf_oof = classification_metrics(y_clf, nested_oof_c)
    nested_lb = leaderboard_score(nested_reg_clean_oof["R2"], nested_clf_oof["ROC_AUC"])

    # Untouched outer-fold threshold operating performance + 95% Wilson CIs
    tn, fp, fn, tp = confusion_matrix(y_clf, untouched_badge_pred).ravel()
    op_prec = float(tp / (tp + fp)) if (tp + fp) else 0.0
    op_rec = float(tp / (tp + fn)) if (tp + fn) else 0.0
    op_acc = float((tp + tn) / len(y_clf))
    op_f1 = float(2 * op_prec * op_rec / (op_prec + op_rec)) if (op_prec + op_rec) else 0.0
    prec_ci = wilson_ci(tp, tp + fp)
    rec_ci = wilson_ci(tp, tp + fn)

    # Untouched outer-fold coverage: locality-conditional conformal vs global
    clean_cov_local = untouched_covered_local[clean_mask_all]
    clean_cov_global = untouched_covered_global[clean_mask_all]
    overall_cov_local = float(clean_cov_local.mean())
    overall_cov_local_ci = wilson_ci(int(clean_cov_local.sum()), int(clean_cov_local.size))
    overall_cov_global = float(clean_cov_global.mean())

    cov_by_loc = {}
    clean_locs = X.loc[clean_mask_all, "locality"].values
    for loc in localities:
        m_loc = clean_locs == loc
        c_loc = clean_cov_local[m_loc]
        c_glob = clean_cov_global[m_loc]
        ci_l, ci_u = wilson_ci(int(c_loc.sum()), int(c_loc.size))
        cov_by_loc[loc] = {
            "n_clean": int(c_loc.size),
            "conformal_band_pct": round(mean_loc_q80[loc] * 100, 2),
            "coverage": round(float(c_loc.mean()), 4),
            "ci_95_low": round(ci_l, 4),
            "ci_95_high": round(ci_u, 4),
            "global_band_coverage": round(float(c_glob.mean()), 4),
        }

    def mean_std(mlist, key):
        vals = [m[key] for m in mlist]
        return float(np.mean(vals)), float(np.std(vals))

    r2_m, r2_s = mean_std(fold_reg_clean_metrics, "R2")
    rmse_m, rmse_s = mean_std(fold_reg_clean_metrics, "RMSE")
    mae_m, mae_s = mean_std(fold_reg_clean_metrics, "MAE")
    mape_m, mape_s = mean_std(fold_reg_clean_metrics, "MAPE")

    auc_m, auc_s = mean_std(fold_clf_metrics, "ROC_AUC")
    gini_m, gini_s = mean_std(fold_clf_metrics, "Gini")
    f1_m, f1_s = mean_std(fold_clf_metrics, "F1")
    acc_m, acc_s = mean_std(fold_clf_metrics, "Accuracy")
    prec_m, prec_s = mean_std(fold_clf_metrics, "Precision")
    rec_m, rec_s = mean_std(fold_clf_metrics, "Recall")

    print("\n=== GENUINE 5x4 NESTED-CV SUMMARY (ZERO OUTER-FOLD OR SELF-TARGET LEAKAGE) ===")
    print(f"  Nested Clean Reg : R2={r2_m:.4f} ± {r2_s:.4f} | RMSE={rmse_m:.2f} ± {rmse_s:.2f} | MAE={mae_m:.2f} ± {mae_s:.2f} | MAPE={mape_m:.2f}%")
    print(f"  Nested Clf       : AUC={auc_m:.4f} ± {auc_s:.4f} | Gini={gini_m:.4f} ± {gini_s:.4f} | F1@0.50={f1_m:.4f} | Acc={acc_m:.4f}")
    print(f"  Nested OOF LB    : {nested_lb:.2f}")
    print(f"  Mean Reg Weights : {reg_w_map}")
    print(f"  Mean Clf Weights : {clf_w_map}")

    print("\n=== UNTOUCHED OUTER-FOLD THRESHOLD & LOCALITY-CONFORMAL INTERVAL AUDIT ===")
    print(f"  Inner-selected thresholds (target >=73.5%) : {fold_thresholds} (mean={mean_th:.3f})")
    print(f"  Untouched Operating Precision              : {op_prec*100:.2f}% (95% CI: [{prec_ci[0]*100:.2f}%, {prec_ci[1]*100:.2f}%]) [Business goal >=72.0%]")
    print(f"  Untouched Operating Recall                 : {op_rec*100:.2f}% (95% CI: [{rec_ci[0]*100:.2f}%, {rec_ci[1]*100:.2f}%]) | F1={op_f1:.4f} | Acc={op_acc:.4f}")
    print(f"  Untouched Overall Coverage (Locality Conf) : {overall_cov_local*100:.2f}% (95% CI: [{overall_cov_local_ci[0]*100:.2f}%, {overall_cov_local_ci[1]*100:.2f}%])")
    print(f"  Shivajinagar Coverage (Global -> Conformal): {cov_by_loc['Shivajinagar']['global_band_coverage']*100:.2f}% -> {cov_by_loc['Shivajinagar']['coverage']*100:.2f}% (band=±{cov_by_loc['Shivajinagar']['conformal_band_pct']:.2f}%)")

    audit_payload = {
        "validation_protocol": "genuine_nested_cv_5x4_with_cross_fitted_te",
        "outer_folds": len(outer_folds),
        "inner_folds": INNER_SPLITS,
        "reg_model_names": REG_NAMES,
        "clf_model_names": CLF_NAMES,
        "reg_weights": reg_w_map,
        "clf_weights": clf_w_map,
        "fold_reg_weights": [[round(float(x), 4) for x in w] for w in fold_reg_weights],
        "fold_clf_weights": [[round(float(x), 4) for x in w] for w in fold_clf_weights],
        "nested_reg_clean_cv": {
            "R2_mean": r2_m, "R2_std": r2_s,
            "RMSE_mean": rmse_m, "RMSE_std": rmse_s,
            "MAE_mean": mae_m, "MAE_std": mae_s,
            "MAPE_mean": mape_m, "MAPE_std": mape_s,
            "OOF_R2": nested_reg_clean_oof["R2"],
            "OOF_RMSE": nested_reg_clean_oof["RMSE"],
            "OOF_MAE": nested_reg_clean_oof["MAE"],
        },
        "nested_clf_cv": {
            "Accuracy_mean": acc_m, "Accuracy_std": acc_s,
            "Precision_mean": prec_m, "Precision_std": prec_s,
            "Recall_mean": rec_m, "Recall_std": rec_s,
            "F1_mean": f1_m, "F1_std": f1_s,
            "ROC_AUC_mean": auc_m, "ROC_AUC_std": auc_s,
            "Gini_mean": gini_m, "Gini_std": gini_s,
            "OOF_ROC_AUC": nested_clf_oof["ROC_AUC"],
            "OOF_Gini": nested_clf_oof["Gini"],
        },
        "nested_oof_lb": float(nested_lb),
        "threshold_audit": {
            "business_goal_precision": 0.72,
            "inner_calibration_target": INNER_PREC_TARGET,
            "fold_thresholds": fold_thresholds,
            "mean_threshold": mean_th,
            "untouched_precision": round(op_prec, 4),
            "untouched_precision_ci95": [round(prec_ci[0], 4), round(prec_ci[1], 4)],
            "untouched_recall": round(op_rec, 4),
            "untouched_recall_ci95": [round(rec_ci[0], 4), round(rec_ci[1], 4)],
            "untouched_f1": round(op_f1, 4),
            "untouched_accuracy": round(op_acc, 4),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        },
        "interval_audit": {
            "method": "locality_conditional_finite_sample_split_conformal",
            "nominal_coverage": 0.80,
            "fold_q80_rel": [round(float(x), 5) for x in fold_global_q80s],
            "mean_q80_rel": round(mean_q80_global, 5),
            "locality_q80_rel": mean_loc_q80,
            "untouched_overall_coverage": round(overall_cov_local, 4),
            "untouched_overall_ci95": [round(overall_cov_local_ci[0], 4), round(overall_cov_local_ci[1], 4)],
            "untouched_global_band_overall_coverage": round(overall_cov_global, 4),
            "by_locality": cov_by_loc,
        },
        "base_reg_clean_oof": {k: regression_metrics(y_reg[clean_mask_all], outer_base_oof_reg[k][clean_mask_all]) for k in REG_NAMES},
        "base_clf_oof": {k: classification_metrics(y_clf, outer_base_oof_clf[k]) for k in CLF_NAMES},
    }

    audit_path = RESULTS_DIR / "v2_validation_audit.json"
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit_payload, f, indent=2)

    np.savez_compressed(
        PREDS_DIR / "v2_ensemble_preds.npz",
        oof_reg=nested_oof_r,
        oof_clf=nested_oof_c,
        test_reg=nested_test_r,
        test_clf=nested_test_c,
    )

    sub = pd.DataFrame({
        ID_COL: test[ID_COL],
        TARGET_REG: np.clip(nested_test_r, 0, None),
        TARGET_CLF: np.clip(nested_test_c, 0, 1),
    })
    sub.to_csv(OUTPUT_DIR / "submission.csv", index=False)
    print(f"\n[Saved] {audit_path}, {PREDS_DIR / 'v2_ensemble_preds.npz'}, and outputs/submission.csv ({sub.shape})")


if __name__ == "__main__":
    main()
