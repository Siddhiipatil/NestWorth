"""
Residual Predictability Audit (non-linear Random Forest diagnostic on leftover
V2 out-of-fold residuals). A negative OOB R² indicates that this diagnostic
model could not extract additional predictable structure beyond the baseline;
it does not mathematically prove an absolute Bayes-optimal noise ceiling.
"""
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from src.cv_utils import load_data, PREDS_DIR, RESULTS_DIR
from src.config import SEED


def run_residual_audit():
    _, _, X, y_reg, y_clf, _ = load_data()
    preds_path = PREDS_DIR / "v2_ensemble_preds.npz"
    if not preds_path.exists():
        raise FileNotFoundError(
            f"Required V2 nested OOF predictions not found at {preds_path}. Run `python -m src.optimize_lb` first."
        )

    preds = np.load(preds_path)
    oof_r = preds["oof_reg"]
    oof_c = preds["oof_clf"]

    bhk_med = X.groupby("bhk")["area_sqft"].median()
    clean_mask = (X["area_sqft"] <= 3.5 * X["bhk"].map(bhk_med)).values

    clean_resid = y_reg[clean_mask] - oof_r[clean_mask]
    rel_resid = clean_resid / np.clip(y_reg[clean_mask], 1.0, None)

    loc_bias = (
        pd.Series(clean_resid)
        .groupby(X.loc[clean_mask, "locality"].values)
        .agg(["count", "mean", "std"])
        .round(2)
    )

    X_clean_enc = pd.get_dummies(X.loc[clean_mask].fillna(-1), drop_first=False)
    rf_res = RandomForestRegressor(
        n_estimators=200, max_depth=8, min_samples_leaf=15,
        oob_score=True, random_state=SEED, n_jobs=-1
    ).fit(X_clean_enc, clean_resid)

    clf_resid = y_clf - oof_c
    X_all_enc = pd.get_dummies(X.fillna(-1), drop_first=False)
    rf_cres = RandomForestRegressor(
        n_estimators=200, max_depth=6, min_samples_leaf=20,
        oob_score=True, random_state=SEED, n_jobs=-1
    ).fit(X_all_enc, clf_resid)

    print("=== RESIDUAL PREDICTABILITY AUDIT (V2 NESTED OOF) ===")
    print(f"Clean Price Residual Std : {clean_resid.std():.2f} Lakh | Rel Std: {rel_resid.std()*100:.2f}%")
    print("Mean residual by locality (Lakh INR):")
    print(loc_bias.to_string())
    print(f"\nDiagnostic RF OOB R² on price residuals   : {rf_res.oob_score_:.4f}")
    print(f"Diagnostic RF OOB R² on sold_30d residuals: {rf_cres.oob_score_:.4f}")
    print("Interpretation: Negative OOB R² shows the tested non-linear residual model did not improve over zero-residual prediction on these features.")

    out = {
        "clean_price_resid_std_lakh": round(float(clean_resid.std()), 3),
        "clean_price_rel_resid_std_pct": round(float(rel_resid.std() * 100), 2),
        "rf_price_residual_oob_r2": round(float(rf_res.oob_score_), 4),
        "rf_clf_residual_oob_r2": round(float(rf_cres.oob_score_), 4),
        "locality_mean_residual": loc_bias["mean"].to_dict(),
    }
    with open(RESULTS_DIR / "residual_audit.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[Saved] {RESULTS_DIR / 'residual_audit.json'}")


if __name__ == "__main__":
    run_residual_audit()
