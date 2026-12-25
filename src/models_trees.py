import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier, plot_tree
from sklearn.ensemble import (
    BaggingRegressor, BaggingClassifier,
    RandomForestRegressor, RandomForestClassifier,
)

from src.config import FIG_DIR, SEED
from src.features import build_model_pipeline
from src.metrics import regression_metrics, classification_metrics
from src.cv_utils import load_data, get_folds, summarize_reg_folds, summarize_clf_folds, save_stage_outputs

sns.set_theme(style="whitegrid")


def tune_decision_tree_depth(X, y_reg, y_clf, folds, depths=(3, 4, 5, 6, 7, 8, 10, 12)):
    best_reg_d, best_reg_r2 = None, -np.inf
    best_clf_d, best_clf_auc = None, -np.inf
    reg_curve, clf_curve = [], []

    for d in depths:
        r2s, aucs = [], []
        for tr_idx, va_idx in folds:
            X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
            yr_tr, yr_va = y_reg[tr_idx], y_reg[va_idx]
            yc_tr, yc_va = y_clf[tr_idx], y_clf[va_idx]

            rp = build_model_pipeline(DecisionTreeRegressor(max_depth=d, min_samples_leaf=5, random_state=SEED), y_is_log=True, scale_numeric=False)
            rp.fit(X_tr, np.log1p(yr_tr))
            r2s.append(regression_metrics(yr_va, np.expm1(rp.predict(X_va)))["R2"])

            cp = build_model_pipeline(DecisionTreeClassifier(max_depth=d, min_samples_leaf=10, random_state=SEED), y_is_log=False, scale_numeric=False)
            cp.fit(X_tr, yc_tr, engineer__price_lakh=yr_tr)
            aucs.append(classification_metrics(yc_va, cp.predict_proba(X_va)[:, 1])["ROC_AUC"])

        mean_r2, mean_auc = float(np.mean(r2s)), float(np.mean(aucs))
        reg_curve.append((d, mean_r2))
        clf_curve.append((d, mean_auc))
        if mean_r2 > best_reg_r2:
            best_reg_r2, best_reg_d = mean_r2, d
        if mean_auc > best_clf_auc:
            best_clf_auc, best_clf_d = mean_auc, d

    print(f"\nBest DecisionTree max_depth -> Reg: {best_reg_d} (CV R2={best_reg_r2:.4f}) | Clf: {best_clf_d} (CV AUC={best_clf_auc:.4f})")
    return best_reg_d, best_clf_d, reg_curve, clf_curve


def run_trees_and_bagging():
    _, _, X, y_reg, y_clf, X_test = load_data()
    folds = get_folds(X, y_clf)

    best_reg_d, best_clf_d, reg_curve, clf_curve = tune_decision_tree_depth(X, y_reg, y_clf, folds)

    reg_models = [
        (f"DecisionTree (depth={best_reg_d})", lambda: build_model_pipeline(
            DecisionTreeRegressor(max_depth=best_reg_d, min_samples_leaf=5, random_state=SEED), y_is_log=True, scale_numeric=False)),
        ("BaggingRegressor", lambda: build_model_pipeline(
            BaggingRegressor(
                estimator=DecisionTreeRegressor(max_depth=12, min_samples_leaf=3, random_state=SEED),
                n_estimators=150, oob_score=True, n_jobs=-1, random_state=SEED
            ), y_is_log=True, scale_numeric=False)),
        ("RandomForestRegressor", lambda: build_model_pipeline(
            RandomForestRegressor(
                n_estimators=300, max_depth=14, min_samples_leaf=2,
                max_features="sqrt", oob_score=True, n_jobs=-1, random_state=SEED
            ), y_is_log=True, scale_numeric=False)),
    ]

    clf_models = [
        (f"DecisionTree (depth={best_clf_d})", lambda: build_model_pipeline(
            DecisionTreeClassifier(max_depth=best_clf_d, min_samples_leaf=10, random_state=SEED), y_is_log=False, scale_numeric=False)),
        ("BaggingClassifier", lambda: build_model_pipeline(
            BaggingClassifier(
                estimator=DecisionTreeClassifier(max_depth=10, min_samples_leaf=5, random_state=SEED),
                n_estimators=150, oob_score=True, n_jobs=-1, random_state=SEED
            ), y_is_log=False, scale_numeric=False)),
        ("RandomForestClassifier", lambda: build_model_pipeline(
            RandomForestClassifier(
                n_estimators=300, max_depth=12, min_samples_leaf=4,
                max_features="sqrt", oob_score=True, n_jobs=-1, random_state=SEED
            ), y_is_log=False, scale_numeric=False)),
    ]

    reg_rows, oof_reg_dict, test_reg_dict = [], {}, {}
    print("\n=== STAGE 4: TREES, BAGGING & RANDOM FOREST (price_lakh) ===")
    for name, pipe_fn in reg_models:
        oof = np.zeros(len(X))
        test_pred = np.zeros(len(X_test))
        fold_m, oobs = [], []

        for tr_idx, va_idx in folds:
            X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
            yr_tr, yr_va = y_reg[tr_idx], y_reg[va_idx]

            pipe = pipe_fn()
            pipe.fit(X_tr, np.log1p(yr_tr))
            pred_va = np.clip(np.expm1(pipe.predict(X_va)), 0, None)
            pred_te = np.clip(np.expm1(pipe.predict(X_test)), 0, None)

            oof[va_idx] = pred_va
            test_pred += pred_te / len(folds)
            fold_m.append(regression_metrics(yr_va, pred_va))
            if hasattr(pipe.named_steps["model"], "oob_score_"):
                oobs.append(float(pipe.named_steps["model"].oob_score_))

        extra = {"OOB_R2_log_mean": float(np.mean(oobs))} if oobs else {}
        row = summarize_reg_folds(name, "4_Trees_Bagging_RF", fold_m, oof, y_reg, extra=extra)
        reg_rows.append(row)
        oof_reg_dict[name] = oof
        test_reg_dict[name] = test_pred
        oob_str = f" | OOB_R2(log)={extra['OOB_R2_log_mean']:.4f}" if oobs else ""
        print(f"{name:26s} | R2={row['R2_mean']:.4f} ± {row['R2_std']:.4f} | RMSE={row['RMSE_mean']:.2f} | MAE={row['MAE_mean']:.2f}{oob_str}")

    clf_rows, oof_clf_dict, test_clf_dict = [], {}, {}
    print("\n=== STAGE 4: TREES, BAGGING & RANDOM FOREST (sold_30d) ===")
    for name, pipe_fn in clf_models:
        oof = np.zeros(len(X))
        test_pred = np.zeros(len(X_test))
        fold_m, oobs = [], []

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
            if hasattr(pipe.named_steps["model"], "oob_score_"):
                oobs.append(float(pipe.named_steps["model"].oob_score_))

        extra = {"OOB_Acc_mean": float(np.mean(oobs))} if oobs else {}
        row = summarize_clf_folds(name, "4_Trees_Bagging_RF", fold_m, oof, y_clf, extra=extra)
        clf_rows.append(row)
        oof_clf_dict[name] = oof
        test_clf_dict[name] = test_pred
        oob_str = f" | OOB_Acc={extra['OOB_Acc_mean']:.4f}" if oobs else ""
        print(f"{name:26s} | AUC={row['ROC_AUC_mean']:.4f} ± {row['ROC_AUC_std']:.4f} | Gini={row['Gini_mean']:.4f} | F1={row['F1_mean']:.4f}{oob_str}")

    # Depth-tuning curves + plotted Decision Trees
    dt_reg_full = build_model_pipeline(DecisionTreeRegressor(max_depth=best_reg_d, min_samples_leaf=5, random_state=SEED), y_is_log=True, scale_numeric=False)
    dt_reg_full.fit(X, np.log1p(y_reg))
    fnames_reg = [n.replace("num__", "").replace("cat__", "") for n in dt_reg_full.named_steps["preprocess"].get_feature_names_out()]

    dt_clf_full = build_model_pipeline(DecisionTreeClassifier(max_depth=best_clf_d, min_samples_leaf=10, random_state=SEED), y_is_log=False, scale_numeric=False)
    dt_clf_full.fit(X, y_clf, engineer__price_lakh=y_reg)
    fnames_clf = [n.replace("num__", "").replace("cat__", "") for n in dt_clf_full.named_steps["preprocess"].get_feature_names_out()]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot([x[0] for x in reg_curve], [x[1] for x in reg_curve], marker="o", color="#4f46e5")
    axes[0].set_title(f"DT Depth Tuning — Regression (best={best_reg_d})")
    axes[0].set_xlabel("max_depth"); axes[0].set_ylabel("5-Fold CV R²")

    axes[1].plot([x[0] for x in clf_curve], [x[1] for x in clf_curve], marker="o", color="#10b981")
    axes[1].set_title(f"DT Depth Tuning — Classification (best={best_clf_d})")
    axes[1].set_xlabel("max_depth"); axes[1].set_ylabel("5-Fold CV ROC-AUC")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "stage4_dt_depth_tuning.png", dpi=150)
    plt.close()

    plt.figure(figsize=(20, 8))
    plot_tree(dt_reg_full.named_steps["model"], feature_names=fnames_reg, max_depth=3, filled=True, rounded=True, fontsize=8)
    plt.title(f"Depth-Tuned Decision Tree Regressor (Top 3 Splits, best max_depth={best_reg_d})")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "stage4_decision_tree_reg.png", dpi=150)
    plt.close()

    plt.figure(figsize=(20, 8))
    plot_tree(dt_clf_full.named_steps["model"], feature_names=fnames_clf, class_names=["Not Sold", "Sold 30d"], max_depth=3, filled=True, rounded=True, fontsize=8)
    plt.title(f"Depth-Tuned Decision Tree Classifier (Top 3 Splits, best max_depth={best_clf_d})")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "stage4_decision_tree_clf.png", dpi=150)
    plt.close()

    # Random Forest Feature Importances
    rf_reg_full = build_model_pipeline(RandomForestRegressor(n_estimators=300, max_depth=14, min_samples_leaf=2, max_features="sqrt", oob_score=True, n_jobs=-1, random_state=SEED), y_is_log=True, scale_numeric=False)
    rf_reg_full.fit(X, np.log1p(y_reg))
    rf_clf_full = build_model_pipeline(RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=4, max_features="sqrt", oob_score=True, n_jobs=-1, random_state=SEED), y_is_log=False, scale_numeric=False)
    rf_clf_full.fit(X, y_clf, engineer__price_lakh=y_reg)

    imp_reg = pd.Series(rf_reg_full.named_steps["model"].feature_importances_, index=fnames_reg).nlargest(15).sort_values()
    imp_clf = pd.Series(rf_clf_full.named_steps["model"].feature_importances_, index=fnames_clf).nlargest(15).sort_values()

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    imp_reg.plot(kind="barh", ax=axes[0], color="#4f46e5")
    axes[0].set_title(f"RF Top 15 Feature Importances — price_lakh (OOB R²={rf_reg_full.named_steps['model'].oob_score_:.3f})")
    imp_clf.plot(kind="barh", ax=axes[1], color="#10b981")
    axes[1].set_title(f"RF Top 15 Feature Importances — sold_30d (OOB Acc={rf_clf_full.named_steps['model'].oob_score_:.3f})")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "stage4_rf_feature_importance.png", dpi=150)
    plt.close()

    save_stage_outputs("stage4_trees", reg_rows, clf_rows, oof_reg_dict, test_reg_dict, oof_clf_dict, test_clf_dict)


if __name__ == "__main__":
    run_trees_and_bagging()
