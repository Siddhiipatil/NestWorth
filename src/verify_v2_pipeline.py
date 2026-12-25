"""
Explicit leakage, self-target isolation, and genuine nested-CV audit for the
final V2 production pipeline (EnhancedDomainEngineer.fit_transform_oof, all three
V2 matrix builders, and 5x4 nested stacking artifacts).
"""
import json
import numpy as np

from src.cv_utils import load_data, get_folds, RESULTS_DIR
from src.optimize_lb import (
    EnhancedDomainEngineer, make_reg_matrices, make_tree_matrices, make_spline_matrices
)
from src.config import SEED


def verify_zero_self_target_leakage(X, y_reg, y_clf):
    """
    Mathematical unit test for self-target isolation:
    Perturb a single training row's target by +500 Lakh and assert that row's own
    cross-fitted loc_ppsf, loc_med_price, and est_base_price change by strictly 0.0.
    """
    test_row_pos = 0
    y_perturbed = y_reg.copy()
    y_perturbed[test_row_pos] += 500.0

    eng_a = EnhancedDomainEngineer(smoothing=5.0)
    df_a = eng_a.fit_transform_oof(X, y_reg, y_clf, n_splits=5, seed=SEED)

    eng_b = EnhancedDomainEngineer(smoothing=5.0)
    df_b = eng_b.fit_transform_oof(X, y_perturbed, y_clf, n_splits=5, seed=SEED)

    for col in ["loc_ppsf", "loc_med_price", "est_base_price"]:
        diff = abs(float(df_a[col].iloc[test_row_pos] - df_b[col].iloc[test_row_pos]))
        assert diff < 1e-12, f"Self-target leakage detected in {col}: delta={diff}"
    return True


def verify_v2_leak_free():
    _, _, X, y_reg, y_clf, X_test = load_data()
    folds = get_folds(X, y_clf)

    # 1. Mathematical self-target isolation test
    verify_zero_self_target_leakage(X, y_reg, y_clf)

    baner_ppsf_folds = []
    baner_med_price_folds = []
    clean_counts = []
    reg_shapes, tree_shapes, spline_shapes = set(), set(), set()

    for fold, (tr_idx, va_idx) in enumerate(folds, 1):
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        yr_tr, yc_tr = y_reg[tr_idx], y_clf[tr_idx]

        tr_bhk_med = X_tr.groupby("bhk")["area_sqft"].median()
        tr_ok = (X_tr["area_sqft"].values <= 3.5 * X_tr["bhk"].map(tr_bhk_med).values)
        clean_counts.append(int(tr_ok.sum()))

        # Cross-fitted target encoding on tr_idx; full-fold fit transforms va_idx and X_test
        eng = EnhancedDomainEngineer(smoothing=5.0)
        df_tr_full = eng.fit_transform_oof(X_tr, yr_tr, yc_tr, n_splits=5, seed=SEED + fold)
        df_tr_clean = df_tr_full.iloc[tr_ok]
        df_va = eng.transform(X_va)
        df_te = eng.transform(X_test)

        baner_ppsf_folds.append(round(float(eng.loc_ppsf_["Baner"]), 2))
        baner_med_price_folds.append(round(float(eng.loc_med_price_["Baner"]), 2))

        for name, mats, shape_set in [
            ("reg_poly_loc", make_reg_matrices(df_tr_clean, df_va, df_te), reg_shapes),
            ("tree_scaled", make_tree_matrices(df_tr_full, df_va, df_te, scale=True), tree_shapes),
            ("spline_clf", make_spline_matrices(df_tr_full, df_va, df_te), spline_shapes),
        ]:
            Xtr_m, Xva_m, Xte_m = mats
            for split_name, M in [("train", Xtr_m), ("val", Xva_m), ("test", Xte_m)]:
                assert np.isfinite(M).all(), f"Fold {fold} {name} {split_name}: non-finite values!"
            assert Xtr_m.shape[1] == Xva_m.shape[1] == Xte_m.shape[1], f"Shape mismatch in {name}"
            shape_set.add(Xtr_m.shape[1])

    assert len(set(baner_ppsf_folds)) == len(folds), "V2 loc_ppsf_ must vary strictly per training fold!"
    assert len(reg_shapes) == 1 and len(tree_shapes) == 1 and len(spline_shapes) == 1, "Feature dims drifted across folds!"

    audit_p = RESULTS_DIR / "v2_validation_audit.json"
    nested_verified = False
    if audit_p.exists():
        audit = json.loads(audit_p.read_text(encoding="utf-8"))
        assert audit.get("validation_protocol") == "genuine_nested_cv_5x4_with_cross_fitted_te", "Expected genuine 5x4 nested CV protocol!"
        frw = audit["fold_reg_weights"]
        fcw = audit["fold_clf_weights"]
        assert len(frw) == len(folds) and len(fcw) == len(folds), "Nested weight count mismatch"
        assert len({tuple(w) for w in frw}) > 1, "Nested reg weights identical across folds!"
        assert len({tuple(w) for w in fcw}) > 1, "Nested clf weights identical across folds!"
        nested_verified = True

    print("=== V2 PRODUCTION PIPELINE LEAKAGE, SELF-ISOLATION & NESTED-CV AUDIT PASSED ===")
    print(f"Self-Target Leakage Perturbation Test     : PASSED (delta = 0.0000000000)")
    print(f"V2 Matrix Dims (Poly+Loc / Tree / Spline) : {next(iter(reg_shapes))} / {next(iter(tree_shapes))} / {next(iter(spline_shapes))}")
    print(f"Train/Val/Test Non-Finite Count           : 0 / 0 / 0")
    print(f"Clean Train Rows per Fold                 : {clean_counts}")
    print(f"Baner V2 loc_ppsf per Fold                : {baner_ppsf_folds} (strictly train-fold fitted)")
    print(f"Genuine 5x4 Nested Stacking Protocol      : {'VERIFIED' if nested_verified else 'Pending Stage 7b run'}")


if __name__ == "__main__":
    verify_v2_leak_free()
