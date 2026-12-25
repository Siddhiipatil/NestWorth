import numpy as np
from sklearn.pipeline import Pipeline

from src.features import NestWorthFeatureEngineer, build_column_transformer
from src.cv_utils import load_data, get_folds


def verify_leak_free_pipeline():
    _, _, X, y_reg, y_clf, X_test = load_data()
    folds = get_folds(X, y_clf)

    baner_ppsf_per_fold = []
    for fold, (tr_idx, va_idx) in enumerate(folds, 1):
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        yr_tr = y_reg[tr_idx]

        prep = Pipeline([
            ("engineer", NestWorthFeatureEngineer(y_is_log=True)),
            ("preprocess", build_column_transformer(scale_numeric=True)),
        ])
        X_tr_mat = prep.fit_transform(X_tr, np.log1p(yr_tr))
        X_va_mat = prep.transform(X_va)
        X_te_mat = prep.transform(X_test)

        assert not np.isnan(X_tr_mat).any(), f"Fold {fold}: NaNs in train matrix"
        assert not np.isnan(X_va_mat).any(), f"Fold {fold}: NaNs in val matrix"
        assert not np.isnan(X_te_mat).any(), f"Fold {fold}: NaNs in test matrix"
        assert X_tr_mat.shape[1] == X_va_mat.shape[1] == X_te_mat.shape[1]

        baner_ppsf = prep.named_steps["engineer"].locality_ppsf_["Baner"]
        baner_ppsf_per_fold.append(round(baner_ppsf, 2))

    # Confirm fold-specific statistics (proves fitting happens strictly per training fold)
    assert len(set(baner_ppsf_per_fold)) == len(folds), "Locality PPSF must vary per training fold!"
    feat_names = prep.named_steps["preprocess"].get_feature_names_out()

    print("=== STAGE 2: LEAK-FREE PIPELINE AUDIT PASSED ===")
    print(f"Transformed feature count : {len(feat_names)}")
    print(f"Train/Val/Test NaN count  : 0 / 0 / 0")
    print(f"Baner locality_ppsf/fold  : {baner_ppsf_per_fold} (strictly train-fold fitted)")
    print(f"Premium localities (fold5): {sorted(prep.named_steps['engineer'].premium_localities_)}")


if __name__ == "__main__":
    verify_leak_free_pipeline()
