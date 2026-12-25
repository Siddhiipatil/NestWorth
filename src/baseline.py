import os
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.model_selection import StratifiedKFold

from src.config import TRAIN_PATH, TEST_PATH, OUTPUT_DIR, SEED, N_SPLITS, TARGET_REG, TARGET_CLF, ID_COL
from src.features import build_model_pipeline
from src.metrics import regression_metrics, classification_metrics, leaderboard_score


def run_baseline():
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    X = train.drop(columns=[ID_COL, TARGET_REG, TARGET_CLF])
    y_reg = train[TARGET_REG].values
    y_clf = train[TARGET_CLF].values
    X_test = test.drop(columns=[ID_COL])

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    oof_reg = np.zeros(len(train))
    oof_clf = np.zeros(len(train))
    test_reg = np.zeros(len(test))
    test_clf = np.zeros(len(test))

    r2_folds, auc_folds, lb_folds = [], [], []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y_clf), 1):
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        yr_tr, yr_va = y_reg[tr_idx], y_reg[va_idx]
        yc_tr, yc_va = y_clf[tr_idx], y_clf[va_idx]

        # Regression: Log-target Ridge inside leak-free pipeline
        reg_pipe = build_model_pipeline(Ridge(alpha=10.0), y_is_log=True, scale_numeric=True)
        reg_pipe.fit(X_tr, np.log1p(yr_tr))
        pred_reg_va = np.expm1(reg_pipe.predict(X_va))
        oof_reg[va_idx] = pred_reg_va
        test_reg += np.expm1(reg_pipe.predict(X_test)) / N_SPLITS

        # Classification: Logistic Regression inside leak-free pipeline
        clf_pipe = build_model_pipeline(LogisticRegression(max_iter=1000, C=1.0), y_is_log=False, scale_numeric=True)
        clf_pipe.fit(X_tr, yc_tr, engineer__price_lakh=yr_tr)
        pred_clf_va = clf_pipe.predict_proba(X_va)[:, 1]
        oof_clf[va_idx] = pred_clf_va
        test_clf += clf_pipe.predict_proba(X_test)[:, 1] / N_SPLITS

        rm = regression_metrics(yr_va, pred_reg_va)
        cm = classification_metrics(yc_va, pred_clf_va)
        lb = leaderboard_score(rm["R2"], cm["ROC_AUC"])

        r2_folds.append(rm["R2"])
        auc_folds.append(cm["ROC_AUC"])
        lb_folds.append(lb)
        print(f"Fold {fold} | R2={rm['R2']:.4f} | RMSE={rm['RMSE']:.2f} | AUC={cm['ROC_AUC']:.4f} | Gini={cm['Gini']:.4f} | LB={lb:.2f}")

    oof_rm = regression_metrics(y_reg, oof_reg)
    oof_cm = classification_metrics(y_clf, oof_clf)
    oof_lb = leaderboard_score(oof_rm["R2"], oof_cm["ROC_AUC"])

    print("\n=== BASELINE 5-FOLD CV SUMMARY ===")
    print(f"Regression     : R2={np.mean(r2_folds):.4f} ± {np.std(r2_folds):.4f} | RMSE={oof_rm['RMSE']:.2f} | MAE={oof_rm['MAE']:.2f} | MAPE={oof_rm['MAPE']:.2f}%")
    print(f"Classification : AUC={np.mean(auc_folds):.4f} ± {np.std(auc_folds):.4f} | Gini={oof_cm['Gini']:.4f} | F1={oof_cm['F1']:.4f} | Acc={oof_cm['Accuracy']:.4f}")
    print(f"Leaderboard Est: {np.mean(lb_folds):.2f} ± {np.std(lb_folds):.2f} (OOF combined: {oof_lb:.2f})")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    sub = pd.DataFrame({
        ID_COL: test[ID_COL],
        TARGET_REG: np.clip(test_reg, 0, None),
        TARGET_CLF: np.clip(test_clf, 0, 1),
    })
    sub_path = OUTPUT_DIR / "submission.csv"
    sub.to_csv(sub_path, index=False)
    print(f"\nSaved {sub_path} -> shape={sub.shape}, nulls={int(sub.isna().sum().sum())}")
    print(sub.head(3))


if __name__ == "__main__":
    run_baseline()
