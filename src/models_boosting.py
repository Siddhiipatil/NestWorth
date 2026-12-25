import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import AdaBoostRegressor, AdaBoostClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from xgboost import XGBRegressor, XGBClassifier

from src.config import FIG_DIR, OUTPUT_DIR, SEED, ID_COL, TARGET_REG, TARGET_CLF
from src.features import NestWorthFeatureEngineer, build_column_transformer, build_model_pipeline
from src.metrics import regression_metrics, classification_metrics, leaderboard_score
from src.cv_utils import load_data, get_folds, summarize_reg_folds, summarize_clf_folds, save_stage_outputs

sns.set_theme(style="whitegrid")


def tune_adaboost_reg(X, y_reg, y_clf):
    grid = [
        {"max_depth": 4, "n_estimators": 100, "learning_rate": 0.05},
        {"max_depth": 5, "n_estimators": 150, "learning_rate": 0.08},
        {"max_depth": 6, "n_estimators": 150, "learning_rate": 0.05},
        {"max_depth": 6, "n_estimators": 200, "learning_rate": 0.10},
    ]
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    best_cfg, best_r2 = None, -np.inf
    for cfg in grid:
        r2s = []
        for tr, va in skf.split(X, y_clf):
            est = AdaBoostRegressor(
                estimator=DecisionTreeRegressor(max_depth=cfg["max_depth"], min_samples_leaf=5, random_state=SEED),
                n_estimators=cfg["n_estimators"], learning_rate=cfg["learning_rate"], random_state=SEED
            )
            pipe = build_model_pipeline(est, y_is_log=True, scale_numeric=False)
            pipe.fit(X.iloc[tr], np.log1p(y_reg[tr]))
            r2s.append(regression_metrics(y_reg[va], np.expm1(pipe.predict(X.iloc[va])))["R2"])
        score = float(np.mean(r2s))
        if score > best_r2:
            best_r2, best_cfg = score, cfg
    print(f"Tuned AdaBoostRegressor  -> {best_cfg} (3-fold R2={best_r2:.4f})")
    return best_cfg


def tune_adaboost_clf(X, y_reg, y_clf):
    grid = [
        {"max_depth": 1, "n_estimators": 100, "learning_rate": 0.10},
        {"max_depth": 1, "n_estimators": 200, "learning_rate": 0.25},
        {"max_depth": 2, "n_estimators": 120, "learning_rate": 0.10},
        {"max_depth": 2, "n_estimators": 200, "learning_rate": 0.05},
    ]
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    best_cfg, best_auc = None, -np.inf
    for cfg in grid:
        aucs = []
        for tr, va in skf.split(X, y_clf):
            est = AdaBoostClassifier(
                estimator=DecisionTreeClassifier(max_depth=cfg["max_depth"], random_state=SEED),
                n_estimators=cfg["n_estimators"], learning_rate=cfg["learning_rate"], random_state=SEED
            )
            pipe = build_model_pipeline(est, y_is_log=False, scale_numeric=False)
            pipe.fit(X.iloc[tr], y_clf[tr], engineer__price_lakh=y_reg[tr])
            aucs.append(classification_metrics(y_clf[va], pipe.predict_proba(X.iloc[va])[:, 1])["ROC_AUC"])
        score = float(np.mean(aucs))
        if score > best_auc:
            best_auc, best_cfg = score, cfg
    print(f"Tuned AdaBoostClassifier -> {best_cfg} (3-fold AUC={best_auc:.4f})")
    return best_cfg


def fit_prep_transform(X_tr_in, yr_tr_in, X_list, y_is_log=False):
    prep = Pipeline([
        ("engineer", NestWorthFeatureEngineer(y_is_log=y_is_log)),
        ("preprocess", build_column_transformer(scale_numeric=False)),
    ])
    if y_is_log:
        prep.fit(X_tr_in, np.log1p(yr_tr_in))
    else:
        prep.fit(X_tr_in, None, engineer__price_lakh=yr_tr_in)
    return prep, [prep.transform(df) for df in X_list]


def tune_xgb_reg(X, y_reg, y_clf):
    grid = [
        {"max_depth": 3, "learning_rate": 0.03, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 3, "reg_lambda": 2.0},
        {"max_depth": 4, "learning_rate": 0.03, "subsample": 0.8, "colsample_bytree": 0.75, "min_child_weight": 3, "reg_lambda": 3.0},
        {"max_depth": 5, "learning_rate": 0.03, "subsample": 0.8, "colsample_bytree": 0.75, "min_child_weight": 5, "reg_lambda": 5.0},
        {"max_depth": 4, "learning_rate": 0.05, "subsample": 0.85, "colsample_bytree": 0.85, "min_child_weight": 2, "reg_lambda": 1.5},
        {"max_depth": 3, "learning_rate": 0.05, "subsample": 0.75, "colsample_bytree": 0.7, "min_child_weight": 4, "reg_lambda": 4.0},
    ]
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    best_cfg, best_r2 = None, -np.inf
    for cfg in grid:
        r2s = []
        for tr, va in skf.split(X, y_clf):
            idx_in_tr, idx_in_es = train_test_split(tr, test_size=0.15, random_state=SEED, stratify=y_clf[tr])
            _, (X_in_tr, X_in_es, X_va_p) = fit_prep_transform(
                X.iloc[idx_in_tr], y_reg[idx_in_tr], [X.iloc[idx_in_tr], X.iloc[idx_in_es], X.iloc[va]], y_is_log=True
            )
            model = XGBRegressor(
                n_estimators=1500, early_stopping_rounds=40, eval_metric="rmse",
                random_state=SEED, n_jobs=-1, **cfg
            )
            model.fit(X_in_tr, np.log1p(y_reg[idx_in_tr]), eval_set=[(X_in_es, np.log1p(y_reg[idx_in_es]))], verbose=False)
            pred_va = np.clip(np.expm1(model.predict(X_va_p)), 0, None)
            r2s.append(regression_metrics(y_reg[va], pred_va)["R2"])
        score = float(np.mean(r2s))
        if score > best_r2:
            best_r2, best_cfg = score, cfg
    print(f"Tuned XGBRegressor       -> {best_cfg} (3-fold R2={best_r2:.4f})")
    return best_cfg


def tune_xgb_clf(X, y_reg, y_clf):
    grid = [
        {"max_depth": 3, "learning_rate": 0.03, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 5, "reg_lambda": 3.0},
        {"max_depth": 4, "learning_rate": 0.03, "subsample": 0.8, "colsample_bytree": 0.75, "min_child_weight": 5, "reg_lambda": 5.0},
        {"max_depth": 3, "learning_rate": 0.05, "subsample": 0.85, "colsample_bytree": 0.75, "min_child_weight": 8, "reg_lambda": 4.0},
        {"max_depth": 2, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 4, "reg_lambda": 2.0},
        {"max_depth": 5, "learning_rate": 0.02, "subsample": 0.75, "colsample_bytree": 0.7, "min_child_weight": 6, "reg_lambda": 6.0},
    ]
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    best_cfg, best_auc = None, -np.inf
    for cfg in grid:
        aucs = []
        for tr, va in skf.split(X, y_clf):
            idx_in_tr, idx_in_es = train_test_split(tr, test_size=0.15, random_state=SEED, stratify=y_clf[tr])
            _, (X_in_tr, X_in_es, X_va_p) = fit_prep_transform(
                X.iloc[idx_in_tr], y_reg[idx_in_tr], [X.iloc[idx_in_tr], X.iloc[idx_in_es], X.iloc[va]], y_is_log=False
            )
            model = XGBClassifier(
                n_estimators=1500, early_stopping_rounds=40, eval_metric="auc",
                random_state=SEED, n_jobs=-1, **cfg
            )
            model.fit(X_in_tr, y_clf[idx_in_tr], eval_set=[(X_in_es, y_clf[idx_in_es])], verbose=False)
            prob_va = model.predict_proba(X_va_p)[:, 1]
            aucs.append(classification_metrics(y_clf[va], prob_va)["ROC_AUC"])
        score = float(np.mean(aucs))
        if score > best_auc:
            best_auc, best_cfg = score, cfg
    print(f"Tuned XGBClassifier      -> {best_cfg} (3-fold AUC={best_auc:.4f})")
    return best_cfg


def run_boosting():
    _, test, X, y_reg, y_clf, X_test = load_data()
    folds = get_folds(X, y_clf)

    print("\n=== STAGE 5: CV HYPERPARAMETER TUNING (AdaBoost & XGBoost) ===")
    ada_reg_cfg = tune_adaboost_reg(X, y_reg, y_clf)
    ada_clf_cfg = tune_adaboost_clf(X, y_reg, y_clf)
    xgb_reg_cfg = tune_xgb_reg(X, y_reg, y_clf)
    xgb_clf_cfg = tune_xgb_clf(X, y_reg, y_clf)

    reg_rows, oof_reg_dict, test_reg_dict = [], {}, {}
    clf_rows, oof_clf_dict, test_clf_dict = [], {}, {}

    # 1. AdaBoostRegressor (5-fold CV)
    oof, test_pred, fold_m = np.zeros(len(X)), np.zeros(len(X_test)), []
    for tr_idx, va_idx in folds:
        est = AdaBoostRegressor(
            estimator=DecisionTreeRegressor(max_depth=ada_reg_cfg["max_depth"], min_samples_leaf=5, random_state=SEED),
            n_estimators=ada_reg_cfg["n_estimators"], learning_rate=ada_reg_cfg["learning_rate"], random_state=SEED
        )
        pipe = build_model_pipeline(est, y_is_log=True, scale_numeric=False)
        pipe.fit(X.iloc[tr_idx], np.log1p(y_reg[tr_idx]))
        p_va = np.clip(np.expm1(pipe.predict(X.iloc[va_idx])), 0, None)
        p_te = np.clip(np.expm1(pipe.predict(X_test)), 0, None)
        oof[va_idx] = p_va
        test_pred += p_te / len(folds)
        fold_m.append(regression_metrics(y_reg[va_idx], p_va))
    row = summarize_reg_folds("AdaBoostRegressor (tuned)", "5_Boosting", fold_m, oof, y_reg, extra={"best_params": ada_reg_cfg})
    reg_rows.append(row); oof_reg_dict[row["Model"]] = oof; test_reg_dict[row["Model"]] = test_pred

    # 2. XGBRegressor (5-fold CV + leak-free early stopping)
    oof, test_pred, fold_m, best_iters_reg = np.zeros(len(X)), np.zeros(len(X_test)), [], []
    last_reg_model, last_reg_prep = None, None
    for tr_idx, va_idx in folds:
        idx_in_tr, idx_in_es = train_test_split(tr_idx, test_size=0.15, random_state=SEED, stratify=y_clf[tr_idx])
        prep, (X_in_tr, X_in_es, X_va_p, X_te_p) = fit_prep_transform(
            X.iloc[idx_in_tr], y_reg[idx_in_tr],
            [X.iloc[idx_in_tr], X.iloc[idx_in_es], X.iloc[va_idx], X_test], y_is_log=True
        )
        model = XGBRegressor(
            n_estimators=2000, early_stopping_rounds=40, eval_metric="rmse",
            random_state=SEED, n_jobs=-1, **xgb_reg_cfg
        )
        model.fit(X_in_tr, np.log1p(y_reg[idx_in_tr]), eval_set=[(X_in_es, np.log1p(y_reg[idx_in_es]))], verbose=False)
        best_iters_reg.append(int(model.best_iteration))
        p_va = np.clip(np.expm1(model.predict(X_va_p)), 0, None)
        p_te = np.clip(np.expm1(model.predict(X_te_p)), 0, None)
        oof[va_idx] = p_va
        test_pred += p_te / len(folds)
        fold_m.append(regression_metrics(y_reg[va_idx], p_va))
        last_reg_model, last_reg_prep = model, prep
    row = summarize_reg_folds("XGBRegressor (tuned+ES)", "5_Boosting", fold_m, oof, y_reg,
                              extra={"best_params": xgb_reg_cfg, "mean_best_iteration": float(np.mean(best_iters_reg))})
    reg_rows.append(row); oof_reg_dict[row["Model"]] = oof; test_reg_dict[row["Model"]] = test_pred
    xgb_oof_reg, xgb_test_reg = oof, test_pred

    # 3. AdaBoostClassifier (5-fold CV)
    oof, test_pred, fold_m = np.zeros(len(X)), np.zeros(len(X_test)), []
    for tr_idx, va_idx in folds:
        est = AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=ada_clf_cfg["max_depth"], random_state=SEED),
            n_estimators=ada_clf_cfg["n_estimators"], learning_rate=ada_clf_cfg["learning_rate"], random_state=SEED
        )
        pipe = build_model_pipeline(est, y_is_log=False, scale_numeric=False)
        pipe.fit(X.iloc[tr_idx], y_clf[tr_idx], engineer__price_lakh=y_reg[tr_idx])
        p_va = pipe.predict_proba(X.iloc[va_idx])[:, 1]
        p_te = pipe.predict_proba(X_test)[:, 1]
        oof[va_idx] = p_va
        test_pred += p_te / len(folds)
        fold_m.append(classification_metrics(y_clf[va_idx], p_va))
    row = summarize_clf_folds("AdaBoostClassifier (tuned)", "5_Boosting", fold_m, oof, y_clf, extra={"best_params": ada_clf_cfg})
    clf_rows.append(row); oof_clf_dict[row["Model"]] = oof; test_clf_dict[row["Model"]] = test_pred

    # 4. XGBClassifier (5-fold CV + leak-free early stopping)
    oof, test_pred, fold_m, best_iters_clf = np.zeros(len(X)), np.zeros(len(X_test)), [], []
    last_clf_model, last_clf_prep = None, None
    for tr_idx, va_idx in folds:
        idx_in_tr, idx_in_es = train_test_split(tr_idx, test_size=0.15, random_state=SEED, stratify=y_clf[tr_idx])
        prep, (X_in_tr, X_in_es, X_va_p, X_te_p) = fit_prep_transform(
            X.iloc[idx_in_tr], y_reg[idx_in_tr],
            [X.iloc[idx_in_tr], X.iloc[idx_in_es], X.iloc[va_idx], X_test], y_is_log=False
        )
        model = XGBClassifier(
            n_estimators=2000, early_stopping_rounds=40, eval_metric="auc",
            random_state=SEED, n_jobs=-1, **xgb_clf_cfg
        )
        model.fit(X_in_tr, y_clf[idx_in_tr], eval_set=[(X_in_es, y_clf[idx_in_es])], verbose=False)
        best_iters_clf.append(int(model.best_iteration))
        p_va = model.predict_proba(X_va_p)[:, 1]
        p_te = model.predict_proba(X_te_p)[:, 1]
        oof[va_idx] = p_va
        test_pred += p_te / len(folds)
        fold_m.append(classification_metrics(y_clf[va_idx], p_va))
        last_clf_model, last_clf_prep = model, prep
    row = summarize_clf_folds("XGBClassifier (tuned+ES)", "5_Boosting", fold_m, oof, y_clf,
                              extra={"best_params": xgb_clf_cfg, "mean_best_iteration": float(np.mean(best_iters_clf))})
    clf_rows.append(row); oof_clf_dict[row["Model"]] = oof; test_clf_dict[row["Model"]] = test_pred
    xgb_oof_clf, xgb_test_clf = oof, test_pred

    print("\n=== STAGE 5: BOOSTING 5-FOLD CV RESULTS ===")
    for r in reg_rows:
        print(f"{r['Model']:28s} | R2={r['R2_mean']:.4f} ± {r['R2_std']:.4f} | RMSE={r['RMSE_mean']:.2f} | MAE={r['MAE_mean']:.2f}")
    for c in clf_rows:
        print(f"{c['Model']:28s} | AUC={c['ROC_AUC_mean']:.4f} ± {c['ROC_AUC_std']:.4f} | Gini={c['Gini_mean']:.4f} | F1={c['F1_mean']:.4f}")

    xgb_lb = leaderboard_score(regression_metrics(y_reg, xgb_oof_reg)["R2"], classification_metrics(y_clf, xgb_oof_clf)["ROC_AUC"])
    print(f"XGBoost Combined OOF Leaderboard Est: {xgb_lb:.2f}")

    # Plot XGBoost Feature Importances
    fnames_reg = [n.replace("num__", "").replace("cat__", "") for n in last_reg_prep.named_steps["preprocess"].get_feature_names_out()]
    fnames_clf = [n.replace("num__", "").replace("cat__", "") for n in last_clf_prep.named_steps["preprocess"].get_feature_names_out()]
    imp_reg = pd.Series(last_reg_model.feature_importances_, index=fnames_reg).nlargest(15).sort_values()
    imp_clf = pd.Series(last_clf_model.feature_importances_, index=fnames_clf).nlargest(15).sort_values()

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    imp_reg.plot(kind="barh", ax=axes[0], color="#6366f1")
    axes[0].set_title(f"XGBoost Top 15 Features — price_lakh (avg trees={int(np.mean(best_iters_reg))})")
    imp_clf.plot(kind="barh", ax=axes[1], color="#14b8a6")
    axes[1].set_title(f"XGBoost Top 15 Features — sold_30d (avg trees={int(np.mean(best_iters_clf))})")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "stage5_xgb_feature_importance.png", dpi=150)
    plt.close()

    # Save standalone XGBoost submission candidate
    sub = pd.DataFrame({
        ID_COL: test[ID_COL],
        TARGET_REG: np.clip(xgb_test_reg, 0, None),
        TARGET_CLF: np.clip(xgb_test_clf, 0, 1),
    })
    sub.to_csv(OUTPUT_DIR / "submission_xgb.csv", index=False)
    print(f"Saved candidate leaderboard file -> {OUTPUT_DIR / 'submission_xgb.csv'}")

    save_stage_outputs("stage5_boosting", reg_rows, clf_rows, oof_reg_dict, test_reg_dict, oof_clf_dict, test_clf_dict)


if __name__ == "__main__":
    run_boosting()
