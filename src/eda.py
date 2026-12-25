import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import TRAIN_PATH, TEST_PATH, FIG_DIR

os.makedirs(FIG_DIR, exist_ok=True)
sns.set_theme(style="whitegrid")


def run_eda():
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    print("=== 1. AREA_SQFT 10X TYPO CHECK ===")
    bhk_med = train.groupby("bhk")["area_sqft"].median()
    tr_typos = train[train["area_sqft"] > 3.5 * train["bhk"].map(bhk_med)]
    te_typos = test[test["area_sqft"] > 3.5 * test["bhk"].map(bhk_med)]
    print(f"Train 10x typos (>3.5x BHK median): {len(tr_typos)} rows (max={train['area_sqft'].max()})")
    print(f"Test  10x typos (>3.5x BHK median): {len(te_typos)} rows (max={test['area_sqft'].max()})")
    if len(tr_typos) > 0:
        print(tr_typos[["id", "locality", "bhk", "area_sqft", "price_lakh"]].head(5))

    print("\n=== 2. FLOOR > TOTAL_FLOORS CHECK ===")
    print("Train invalid floors:", int((train["floor"] > train["total_floors"]).sum()))
    print("Test  invalid floors:", int((test["floor"] > test["total_floors"]).sum()))

    print("\n=== 3. PRICE BY LOCALITY ===")
    loc_summary = train.groupby("locality").agg(
        count=("price_lakh", "count"),
        median_price=("price_lakh", "median"),
        mean_price=("price_lakh", "mean"),
        skew_price=("price_lakh", "skew"),
        sold_30d_rate=("sold_30d", "mean"),
        school_null_pct=("school_rating", lambda s: s.isna().mean() * 100),
    ).sort_values("median_price", ascending=False)
    print(loc_summary.round(2))

    print("\n=== 4. NUMERIC CORRELATIONS WITH TARGETS ===")
    num_df = train.select_dtypes(include=[np.number]).drop(columns=["id"])
    corr = pd.DataFrame({
        "corr_price_lakh": num_df.corr()["price_lakh"],
        "corr_sold_30d": num_df.corr()["sold_30d"],
    }).drop(["price_lakh", "sold_30d"])
    print(corr.sort_values("corr_sold_30d", key=abs, ascending=False).round(3))

    print("\n=== 5. SOLD_30D RATE BY CATEGORICALS ===")
    for col in ["furnishing", "builder_grade", "facing"]:
        print(f"\n-- {col} --")
        print(train.groupby(col)[["price_lakh", "sold_30d"]].mean().round(3))

    # --- Plot 1: Price Distribution (Raw vs Log) & Locality Boxplot ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    sns.histplot(train["price_lakh"], kde=True, ax=axes[0], color="#4f46e5")
    axes[0].set_title(f"Raw price_lakh (skew={train['price_lakh'].skew():.2f})")

    sns.histplot(np.log1p(train["price_lakh"]), kde=True, ax=axes[1], color="#10b981")
    axes[1].set_title(f"log1p(price_lakh) (skew={np.log1p(train['price_lakh']).skew():.2f})")

    order = loc_summary.index
    sns.boxplot(data=train, x="price_lakh", y="locality", order=order, ax=axes[2], palette="viridis", hue="locality", legend=False)
    axes[2].set_title("Price Distribution by Locality")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "eda_01_price_locality.png", dpi=150)
    plt.close()

    # --- Plot 2: Area Outliers (10x Typos) vs Price ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    is_typo = train["area_sqft"] > 3.5 * train["bhk"].map(bhk_med)
    sns.scatterplot(x=train["area_sqft"], y=train["price_lakh"], hue=is_typo, ax=axes[0], alpha=0.6)
    axes[0].set_title(f"Raw area_sqft vs price_lakh ({is_typo.sum()} 10x typos)")

    clean_area = train["area_sqft"].astype(float).copy()
    clean_area.loc[is_typo] = clean_area.loc[is_typo] / 10.0
    sns.scatterplot(x=clean_area, y=train["price_lakh"], hue=train["bhk"], palette="tab10", ax=axes[1], alpha=0.6)
    axes[1].set_title("Cleaned area_sqft vs price_lakh (by BHK)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "eda_02_area_outliers.png", dpi=150)
    plt.close()

    # --- Plot 3: Missing school_rating & sold_30d Drivers ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    loc_summary["school_null_pct"].sort_values().plot(kind="barh", ax=axes[0], color="#f59e0b")
    axes[0].set_title("Missing school_rating (%) by Locality")
    axes[0].set_xlabel("% Missing")

    loc_summary["sold_30d_rate"].sort_values().plot(kind="barh", ax=axes[1], color="#3b82f6")
    axes[1].axvline(train["sold_30d"].mean(), color="red", linestyle="--", label="Overall avg")
    axes[1].set_title("30-Day Sale Rate by Locality")
    axes[1].legend()

    sns.heatmap(num_df.corr(), cmap="coolwarm", center=0, ax=axes[2], cbar_kws={"shrink": 0.8})
    axes[2].set_title("Numeric Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "eda_03_missing_and_sold30d.png", dpi=150)
    plt.close()

    print(f"\nSaved 3 EDA figures to {FIG_DIR}")


if __name__ == "__main__":
    run_eda()
