"""
NestWorth (Team 5) — One-Command Full Reproducible Pipeline + Final Automated Verification
Reproduces Stages 1–7, V2 nested-CV ensemble, V2 leakage & cross-fitting audit,
residual predictability audit, production model bundle, synchronized Model Card &
evaluation report, and runs a strict final automated schema/finiteness/inference test.
"""
import subprocess
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd


STEPS = [
    ("Stage 1: EDA & Figures", [sys.executable, "-m", "src.eda"]),
    ("Stage 2: V1 Leak-Free Pipeline Audit", [sys.executable, "-m", "src.verify_pipeline"]),
    ("Stage 3: Regression Family", [sys.executable, "-m", "src.models_regression"]),
    ("Stage 4: Trees, Bagging & Random Forest", [sys.executable, "-m", "src.models_trees"]),
    ("Stage 5: Boosting (AdaBoost & XGBoost)", [sys.executable, "-m", "src.models_boosting"]),
    ("Stage 6: Neural Network (PyTorch ANN)", [sys.executable, "-m", "src.models_ann"]),
    ("Stage 7: V1 Master Evaluation, SHAP & Report", [sys.executable, "-m", "src.evaluate"]),
    ("Stage 7b: V2 Nested-CV Ensemble & Calibration", [sys.executable, "-m", "src.optimize_lb"]),
    ("Stage 7c: V2 Leakage & Cross-Fitting Audit", [sys.executable, "-m", "src.verify_v2_pipeline"]),
    ("Stage 7d: Residual Predictability Audit", [sys.executable, "-m", "src.check_residuals"]),
    ("Final: Train & Save Production App Bundle", [sys.executable, "-m", "src.train_production"]),
    ("Final: Sync Evaluation Report, Table & Model Card", [sys.executable, "-m", "src.sync_docs"]),
]


def verify_final_artifacts():
    from src.train_production import predict_reg_ensemble, predict_clf_ensemble

    required = [
        Path("outputs/submission.csv"),
        Path("outputs/comparison_table.csv"),
        Path("outputs/evaluation_report.md"),
        Path("outputs/results/v2_validation_audit.json"),
        Path("outputs/results/residual_audit.json"),
        Path("outputs/models/nestworth_production.joblib"),
        Path("notebooks/01_eda.ipynb"),
        Path("MODEL_CARD.md"),
        Path("app/app.py"),
    ]
    for req in required:
        assert req.exists(), f"Missing required artifact: {req}"

    sub = pd.read_csv("outputs/submission.csv")
    test = pd.read_csv("data/test.csv")
    assert list(sub.columns) == ["id", "price_lakh", "sold_30d"], f"Invalid schema: {list(sub.columns)}"
    assert len(sub) == len(test) == 1500, f"Row count mismatch: {len(sub)}"
    assert (sub["id"].values == test["id"].values).all(), "Test ID alignment mismatch!"
    assert sub.isna().sum().sum() == 0, "NaNs found in submission.csv!"
    assert np.isfinite(sub["price_lakh"].values).all() and (sub["price_lakh"] > 0).all(), "Invalid price_lakh!"
    assert np.isfinite(sub["sold_30d"].values).all() and sub["sold_30d"].between(0, 1).all(), "Invalid sold_30d!"

    # Verify saved production bundle loads cleanly and predicts finite outputs on Baner demo story
    bundle = joblib.load("outputs/models/nestworth_production.joblib")
    demo = pd.DataFrame([{
        "locality": "Baner", "area_sqft": 950.0, "bhk": 2, "bathrooms": 2,
        "floor": 6, "total_floors": 14, "age_years": 8, "furnishing": "Semi-furnished",
        "parking_slots": 1, "metro_km": 2.5, "school_rating": 3.8, "amenities_score": 6,
        "facing": "East", "builder_grade": "B", "listing_month": 6,
    }])
    p_reg = float(predict_reg_ensemble(bundle, demo)[0])
    p_clf = float(predict_clf_ensemble(bundle, demo)[0])
    assert np.isfinite(p_reg) and 20.0 <= p_reg <= 300.0, f"Unexpected demo price: {p_reg}"
    assert np.isfinite(p_clf) and 0.0 <= p_clf <= 1.0, f"Unexpected demo prob: {p_clf}"

    print("\n" + "=" * 72)
    print(">>> FINAL AUTOMATED VERIFICATION PASSED")
    print("=" * 72)
    print(f"  submission.csv : shape={sub.shape}, nulls=0, price=[{sub['price_lakh'].min():.1f}, {sub['price_lakh'].max():.1f}], prob=[{sub['sold_30d'].min():.3f}, {sub['sold_30d'].max():.3f}]")
    print(f"  production app : Baner demo -> ₹{p_reg:.1f}L | 30d prob={p_clf*100:.1f}%")
    print("  All required artifacts, audits, and synced docs verified.")


def main():
    for title, cmd in STEPS:
        print(f"\n{'=' * 72}\n>>> {title}\n{'=' * 72}", flush=True)
        subprocess.run(cmd, check=True)
    verify_final_artifacts()


if __name__ == "__main__":
    main()
