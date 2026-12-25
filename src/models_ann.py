import copy
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.config import FIG_DIR, SEED
from src.features import NestWorthFeatureEngineer, build_column_transformer
from src.metrics import regression_metrics, classification_metrics
from src.cv_utils import load_data, get_folds, summarize_reg_folds, summarize_clf_folds, save_stage_outputs, RESULTS_DIR

sns.set_theme(style="whitegrid")


def set_torch_seed(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)


class TabularMLP(nn.Module):
    def __init__(self, in_features, hidden=(128, 64, 32), dropout=0.2):
        super().__init__()
        layers = []
        prev = in_features
        for h in hidden:
            layers.extend([
                nn.Linear(prev, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_one_fold_mlp(X_tr, y_tr, X_es, y_es, X_va, X_te, task="reg", max_epochs=150, patience=18, lr=1e-3):
    set_torch_seed(SEED)
    model = TabularMLP(X_tr.shape[1], hidden=(128, 64, 32), dropout=0.2)
    criterion = nn.SmoothL1Loss() if task == "reg" else nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=6)

    ds_tr = TensorDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.float32))
    dl_tr = DataLoader(ds_tr, batch_size=64, shuffle=True, drop_last=True)

    t_es_x = torch.tensor(X_es, dtype=torch.float32)
    t_es_y = torch.tensor(y_es, dtype=torch.float32)

    best_loss = np.inf
    best_state = None
    no_improve = 0
    tr_curve, va_curve = [], []

    for epoch in range(max_epochs):
        model.train()
        batch_losses = []
        for bx, by in dl_tr:
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())

        model.eval()
        with torch.no_grad():
            es_loss = criterion(model(t_es_x), t_es_y).item()

        tr_curve.append(float(np.mean(batch_losses)))
        va_curve.append(float(es_loss))
        scheduler.step(es_loss)

        if es_loss < best_loss - 1e-5:
            best_loss = es_loss
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        va_raw = model(torch.tensor(X_va, dtype=torch.float32)).numpy()
        te_raw = model(torch.tensor(X_te, dtype=torch.float32)).numpy()

    if task == "reg":
        va_pred = np.clip(np.expm1(np.clip(va_raw, -5, 7)), 0, None)
        te_pred = np.clip(np.expm1(np.clip(te_raw, -5, 7)), 0, None)
    else:
        va_pred = 1.0 / (1.0 + np.exp(-np.clip(va_raw, -20, 20)))
        te_pred = 1.0 / (1.0 + np.exp(-np.clip(te_raw, -20, 20)))

    return va_pred, te_pred, tr_curve, va_curve


def run_ann():
    _, _, X, y_reg, y_clf, X_test = load_data()
    folds = get_folds(X, y_clf)

    print("\n=== STAGE 6: PYTORCH ANN (MLP WITH SCALED INPUTS & EARLY STOPPING) ===")

    # Regression MLP
    oof_reg, test_reg, fold_m_reg = np.zeros(len(X)), np.zeros(len(X_test)), []
    reg_tr_curves, reg_va_curves = [], []
    for fold, (tr_idx, va_idx) in enumerate(folds, 1):
        idx_in_tr, idx_in_es = train_test_split(tr_idx, test_size=0.15, random_state=SEED, stratify=y_clf[tr_idx])
        prep = Pipeline([
            ("engineer", NestWorthFeatureEngineer(y_is_log=True)),
            ("preprocess", build_column_transformer(scale_numeric=True)),
        ])
        prep.fit(X.iloc[idx_in_tr], np.log1p(y_reg[idx_in_tr]))
        X_in_tr = prep.transform(X.iloc[idx_in_tr])
        X_in_es = prep.transform(X.iloc[idx_in_es])
        X_va_p = prep.transform(X.iloc[va_idx])
        X_te_p = prep.transform(X_test)

        p_va, p_te, tr_c, va_c = train_one_fold_mlp(
            X_in_tr, np.log1p(y_reg[idx_in_tr]), X_in_es, np.log1p(y_reg[idx_in_es]),
            X_va_p, X_te_p, task="reg", max_epochs=150, patience=18, lr=2e-3
        )
        oof_reg[va_idx] = p_va
        test_reg += p_te / len(folds)
        fold_m_reg.append(regression_metrics(y_reg[va_idx], p_va))
        reg_tr_curves.append(tr_c); reg_va_curves.append(va_c)

    reg_row = summarize_reg_folds(
        "PyTorch MLP (ANN)", "6_ANN", fold_m_reg, oof_reg, y_reg,
        extra={"mean_epochs": float(np.mean([len(c) for c in reg_tr_curves]))}
    )

    # Classification MLP
    oof_clf, test_clf, fold_m_clf = np.zeros(len(X)), np.zeros(len(X_test)), []
    clf_tr_curves, clf_va_curves = [], []
    for fold, (tr_idx, va_idx) in enumerate(folds, 1):
        idx_in_tr, idx_in_es = train_test_split(tr_idx, test_size=0.15, random_state=SEED, stratify=y_clf[tr_idx])
        prep = Pipeline([
            ("engineer", NestWorthFeatureEngineer(y_is_log=False)),
            ("preprocess", build_column_transformer(scale_numeric=True)),
        ])
        prep.fit(X.iloc[idx_in_tr], None, engineer__price_lakh=y_reg[idx_in_tr])
        X_in_tr = prep.transform(X.iloc[idx_in_tr])
        X_in_es = prep.transform(X.iloc[idx_in_es])
        X_va_p = prep.transform(X.iloc[va_idx])
        X_te_p = prep.transform(X_test)

        p_va, p_te, tr_c, va_c = train_one_fold_mlp(
            X_in_tr, y_clf[idx_in_tr], X_in_es, y_clf[idx_in_es],
            X_va_p, X_te_p, task="clf", max_epochs=120, patience=15, lr=1e-3
        )
        oof_clf[va_idx] = p_va
        test_clf += p_te / len(folds)
        fold_m_clf.append(classification_metrics(y_clf[va_idx], p_va))
        clf_tr_curves.append(tr_c); clf_va_curves.append(va_c)

    clf_row = summarize_clf_folds(
        "PyTorch MLP (ANN)", "6_ANN", fold_m_clf, oof_clf, y_clf,
        extra={"mean_epochs": float(np.mean([len(c) for c in clf_tr_curves]))}
    )

    print(f"PyTorch MLP (Reg) | R2={reg_row['R2_mean']:.4f} ± {reg_row['R2_std']:.4f} | RMSE={reg_row['RMSE_mean']:.2f} | MAE={reg_row['MAE_mean']:.2f} | avg_epochs={reg_row['mean_epochs']:.1f}")
    print(f"PyTorch MLP (Clf) | AUC={clf_row['ROC_AUC_mean']:.4f} ± {clf_row['ROC_AUC_std']:.4f} | Gini={clf_row['Gini_mean']:.4f} | F1={clf_row['F1_mean']:.4f} | avg_epochs={clf_row['mean_epochs']:.1f}")

    # Plot Learning Curves (all folds + best fold highlighted)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for i, (tr_c, va_c) in enumerate(zip(reg_tr_curves, reg_va_curves)):
        alpha = 0.9 if i == 0 else 0.25
        axes[0].plot(tr_c, color="#4f46e5", alpha=alpha, label="Train Loss (Fold 1)" if i == 0 else None)
        axes[0].plot(va_c, color="#ef4444", alpha=alpha, linestyle="--", label="Val Loss (Fold 1)" if i == 0 else None)
    axes[0].set_title("PyTorch MLP Learning Curves — price_lakh (SmoothL1 on log1p)")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss"); axes[0].legend()

    for i, (tr_c, va_c) in enumerate(zip(clf_tr_curves, clf_va_curves)):
        alpha = 0.9 if i == 0 else 0.25
        axes[1].plot(tr_c, color="#10b981", alpha=alpha, label="Train Loss (Fold 1)" if i == 0 else None)
        axes[1].plot(va_c, color="#f59e0b", alpha=alpha, linestyle="--", label="Val Loss (Fold 1)" if i == 0 else None)
    axes[1].set_title("PyTorch MLP Learning Curves — sold_30d (BCEWithLogits)")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss"); axes[1].legend()

    plt.tight_layout()
    plt.savefig(FIG_DIR / "stage6_ann_learning_curves.png", dpi=150)
    plt.close()

    save_stage_outputs(
        "stage6_ann",
        [reg_row], [clf_row],
        {"PyTorch MLP (ANN)": oof_reg}, {"PyTorch MLP (ANN)": test_reg},
        {"PyTorch MLP (ANN)": oof_clf}, {"PyTorch MLP (ANN)": test_clf},
    )

    # Direct ANN vs Tree/Boosting Comparison Summary
    print("\n--- ANN vs Tree & Boosting Models (5-Fold CV Comparison) ---")
    comp_reg, comp_clf = [], []
    for fname in ["stage4_trees.json", "stage5_boosting.json", "stage6_ann.json"]:
        p = RESULTS_DIR / fname
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            comp_reg.extend(data["regression"])
            comp_clf.extend(data["classification"])
    if comp_reg:
        print("\nRegression (sorted by CV R²):")
        print(pd.DataFrame(comp_reg)[["Model", "R2_mean", "R2_std", "RMSE_mean", "MAE_mean"]].sort_values("R2_mean", ascending=False).to_string(index=False))
    if comp_clf:
        print("\nClassification (sorted by CV ROC-AUC):")
        print(pd.DataFrame(comp_clf)[["Model", "ROC_AUC_mean", "ROC_AUC_std", "Gini_mean", "F1_mean"]].sort_values("ROC_AUC_mean", ascending=False).to_string(index=False))


if __name__ == "__main__":
    run_ann()
