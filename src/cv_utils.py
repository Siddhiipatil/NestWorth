import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.config import TRAIN_PATH, TEST_PATH, OUTPUT_DIR, SEED, N_SPLITS, TARGET_REG, TARGET_CLF, ID_COL
from src.metrics import regression_metrics, classification_metrics

RESULTS_DIR = OUTPUT_DIR / "results"
PREDS_DIR = OUTPUT_DIR / "preds"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PREDS_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    X = train.drop(columns=[ID_COL, TARGET_REG, TARGET_CLF])
    y_reg = train[TARGET_REG].values.astype(float)
    y_clf = train[TARGET_CLF].values.astype(int)
    X_test = test.drop(columns=[ID_COL])
    return train, test, X, y_reg, y_clf, X_test


def get_folds(X, y_clf):
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    return list(skf.split(X, y_clf))


def summarize_reg_folds(model_name, stage, fold_metrics, oof_pred, y_reg, extra=None):
    row = {"Stage": stage, "Model": model_name, "Task": "Regression"}
    for k in ["RMSE", "MAE", "MAPE", "R2"]:
        vals = [m[k] for m in fold_metrics]
        row[f"{k}_mean"] = float(np.mean(vals))
        row[f"{k}_std"] = float(np.std(vals))
    oof_m = regression_metrics(y_reg, oof_pred)
    row["OOF_R2"] = oof_m["R2"]
    row["OOF_RMSE"] = oof_m["RMSE"]
    if extra:
        row.update(extra)
    return row


def summarize_clf_folds(model_name, stage, fold_metrics, oof_prob, y_clf, extra=None):
    row = {"Stage": stage, "Model": model_name, "Task": "Classification"}
    for k in ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "Gini"]:
        vals = [m[k] for m in fold_metrics]
        row[f"{k}_mean"] = float(np.mean(vals))
        row[f"{k}_std"] = float(np.std(vals))
    oof_m = classification_metrics(y_clf, oof_prob)
    row["OOF_ROC_AUC"] = oof_m["ROC_AUC"]
    row["OOF_Gini"] = oof_m["Gini"]
    if extra:
        row.update(extra)
    return row


def save_stage_outputs(stage_key, reg_rows, clf_rows, oof_reg_dict, test_reg_dict, oof_clf_dict, test_clf_dict):
    with open(RESULTS_DIR / f"{stage_key}.json", "w", encoding="utf-8") as f:
        json.dump({"regression": reg_rows, "classification": clf_rows}, f, indent=2)

    np.savez_compressed(
        PREDS_DIR / f"{stage_key}_preds.npz",
        **{f"oof_reg__{k}": v for k, v in oof_reg_dict.items()},
        **{f"test_reg__{k}": v for k, v in test_reg_dict.items()},
        **{f"oof_clf__{k}": v for k, v in oof_clf_dict.items()},
        **{f"test_clf__{k}": v for k, v in test_clf_dict.items()},
    )
    print(f"[Saved] {RESULTS_DIR / f'{stage_key}.json'} & {PREDS_DIR / f'{stage_key}_preds.npz'}")
