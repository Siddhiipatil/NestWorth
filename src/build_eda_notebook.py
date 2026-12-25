import os
import sys
from pathlib import Path
import nbformat as nbf
from jupyter_client import KernelManager
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent
os.environ["NESTWORTH_ROOT"] = str(ROOT)

nb = nbf.v4.new_notebook()

cells = [
    nbf.v4.new_markdown_cell(
        "# Stage 1: NestWorth Pune Housing — Exploratory Data Analysis & Data Quality\n\n"
        "**Case Study:** Predict flat resale price (`price_lakh`, regression) and 30-day quick sale (`sold_30d`, classification) across 12 Pune localities (`4,000` training rows, `1,500` test rows)."
    ),
    nbf.v4.new_code_cell(
        "import os\n"
        "from pathlib import Path\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "import matplotlib.pyplot as plt\n"
        "import seaborn as sns\n\n"
        "sns.set_theme(style='whitegrid')\n"
        "candidates = [Path.cwd(), *Path.cwd().parents]\n"
        "if 'NESTWORTH_ROOT' in os.environ:\n"
        "    candidates.insert(0, Path(os.environ['NESTWORTH_ROOT']))\n"
        "DATA_DIR = next(p / 'data' for p in candidates if (p / 'data' / 'train.csv').exists())\n"
        "train = pd.read_csv(DATA_DIR / 'train.csv')\n"
        "test = pd.read_csv(DATA_DIR / 'test.csv')\n"
        "print(f'Loaded from: {DATA_DIR}')\n"
        "print(f'Train shape: {train.shape} | Test shape: {test.shape}')\n"
        "train.head()"
    ),
    nbf.v4.new_markdown_cell("## 1. Missing Values & Schema Audit"),
    nbf.v4.new_code_cell(
        "missing_df = pd.DataFrame({\n"
        "    'dtype': train.dtypes,\n"
        "    'train_nulls': train.isna().sum(),\n"
        "    'train_null_pct': (train.isna().mean() * 100).round(2),\n"
        "    'test_nulls': test.reindex(columns=train.columns).isna().sum(),\n"
        "    'test_null_pct': (test.reindex(columns=train.columns).isna().mean() * 100).round(2),\n"
        "})\n"
        "display(missing_df)\n"
        "print('\\nDuplicates in train:', train.duplicated().sum(), '| Invalid floor > total_floors:', (train['floor'] > train['total_floors']).sum())"
    ),
    nbf.v4.new_markdown_cell("## 2. Outlier Detection: 10x `area_sqft` Typos & Price Anomalies"),
    nbf.v4.new_code_cell(
        "bhk_med = train.groupby('bhk')['area_sqft'].median()\n"
        "train_typo_mask = train['area_sqft'] > 3.5 * train['bhk'].map(bhk_med)\n"
        "test_typo_mask = test['area_sqft'] > 3.5 * test['bhk'].map(bhk_med)\n"
        "print(f'Train 10x area typos: {train_typo_mask.sum()} rows (max={train[\"area_sqft\"].max()} sqft)')\n"
        "print(f'Test  10x area typos: {test_typo_mask.sum()} rows (max={test[\"area_sqft\"].max()} sqft)')\n"
        "display(train.loc[train_typo_mask, ['id', 'locality', 'bhk', 'area_sqft', 'price_lakh', 'sold_30d']].head(10))\n\n"
        "fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))\n"
        "sns.scatterplot(x=train['area_sqft'], y=train['price_lakh'], hue=train_typo_mask, ax=axes[0], alpha=0.65)\n"
        "axes[0].set_title(f'Raw area_sqft vs price_lakh ({train_typo_mask.sum()} 10x typos)')\n"
        "clean_area = train['area_sqft'].astype(float).where(~train_typo_mask, train['area_sqft'] / 10.0)\n"
        "sns.scatterplot(x=clean_area, y=train['price_lakh'], hue=train['bhk'], palette='tab10', ax=axes[1], alpha=0.65)\n"
        "axes[1].set_title('Cleaned area_sqft vs price_lakh (by BHK)')\n"
        "plt.tight_layout()\n"
        "plt.show()"
    ),
    nbf.v4.new_markdown_cell("## 3. Target Distributions, Skewness & Class Balance"),
    nbf.v4.new_code_cell(
        "raw_skew = train['price_lakh'].skew()\n"
        "log_skew = np.log1p(train['price_lakh']).skew()\n"
        "class_bal = train['sold_30d'].value_counts(normalize=True).mul(100).round(2)\n"
        "print(f'price_lakh -> mean={train[\"price_lakh\"].mean():.2f}, median={train[\"price_lakh\"].median():.2f}, raw_skew={raw_skew:.3f}, log1p_skew={log_skew:.3f}')\n"
        "print('sold_30d class balance (%):', class_bal.to_dict())\n\n"
        "fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))\n"
        "sns.histplot(train['price_lakh'], kde=True, ax=axes[0], color='#4f46e5')\n"
        "axes[0].set_title(f'Raw price_lakh (skew={raw_skew:.2f})')\n"
        "sns.histplot(np.log1p(train['price_lakh']), kde=True, ax=axes[1], color='#10b981')\n"
        "axes[1].set_title(f'log1p(price_lakh) (skew={log_skew:.2f})')\n"
        "sns.countplot(x='sold_30d', hue='sold_30d', data=train, ax=axes[2], palette=['#ef4444', '#22c55e'], legend=False)\n"
        "axes[2].set_title(f'sold_30d Balance (Pos={class_bal[1]}%)')\n"
        "plt.tight_layout()\n"
        "plt.show()"
    ),
    nbf.v4.new_markdown_cell("## 4. Locality Pricing, Liquidity Regime Split & Categorical Effects"),
    nbf.v4.new_code_cell(
        "loc_tbl = train.groupby('locality').agg(\n"
        "    listings=('price_lakh', 'count'),\n"
        "    median_price=('price_lakh', 'median'),\n"
        "    mean_price=('price_lakh', 'mean'),\n"
        "    price_skew=('price_lakh', 'skew'),\n"
        "    sold_30d_rate=('sold_30d', 'mean'),\n"
        "    school_null_pct=('school_rating', lambda s: s.isna().mean() * 100)\n"
        ").sort_values('median_price', ascending=False).round(2)\n"
        "display(loc_tbl)\n\n"
        "fig, axes = plt.subplots(1, 2, figsize=(15, 5))\n"
        "sns.boxplot(data=train, x='price_lakh', y='locality', order=loc_tbl.index, hue='locality', palette='viridis', legend=False, ax=axes[0])\n"
        "axes[0].set_title('Price Distribution Across 12 Pune Localities')\n"
        "loc_tbl['sold_30d_rate'].sort_values().plot(kind='barh', ax=axes[1], color='#3b82f6')\n"
        "axes[1].axvline(train['sold_30d'].mean(), color='red', linestyle='--', label='Overall Mean (49.4%)')\n"
        "axes[1].set_title('30-Day Sale Probability by Locality')\n"
        "axes[1].legend()\n"
        "plt.tight_layout()\n"
        "plt.show()\n\n"
        "for col in ['furnishing', 'builder_grade', 'facing']:\n"
        "    print(f'--- {col} ---')\n"
        "    display(train.groupby(col)[['price_lakh', 'sold_30d']].agg(['count', 'mean']).round(3))"
    ),
    nbf.v4.new_markdown_cell("## 5. Correlation Analysis (Cleaned Numeric Features vs Both Targets)"),
    nbf.v4.new_code_cell(
        "num_df = train.select_dtypes(include=[np.number]).drop(columns=['id']).copy()\n"
        "num_df['area_sqft_clean'] = clean_area\n"
        "corr = num_df.corr()\n"
        "display(corr[['price_lakh', 'sold_30d']].drop(['price_lakh', 'sold_30d']).sort_values('price_lakh', ascending=False).round(3))\n\n"
        "plt.figure(figsize=(11, 8))\n"
        "sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0, annot_kws={'size': 8})\n"
        "plt.title('Feature & Target Correlation Matrix')\n"
        "plt.tight_layout()\n"
        "plt.show()"
    ),
    nbf.v4.new_markdown_cell(
        "## 6. Key Written Insights (Data Quality & Business Takeaways)\n\n"
        "1. **Targeted Missingness (`school_rating` only):** Exactly `264` rows in train (`6.60%`) and `101` rows in test (`6.73%`) lack `school_rating`; all other 15 feature columns have zero nulls. Missingness spans all 12 localities (`4.5%` in Hinjewadi to `9.2%` in Baner), so we impute `school_rating` using **training-fold locality medians** plus a binary `school_rating_missing` indicator.\n"
        "2. **10x Area Entry Typos in Training Data:** `21` training listings have `area_sqft > 3.5x` their BHK median (up to `23,860` sq ft for regular 2-3 BHK flats), whereas `test.csv` contains `0` such typos (`max = 2,507` sq ft). Fixing these inside a custom fold-fitted transformer (`area / 10` + `area_typo_flag`) prevents extreme leverage distortion in linear and neural models.\n"
        "3. **Right-Skewed Prices Justify Log-Target Modeling:** `price_lakh` ranges from 24.8L to 451.1L (`mean = 97.3L` vs `median = 90.6L`), with heavy right skew across localities (up to `2.97` in Pimpri and `2.26` in Wakad). Applying `log1p(price_lakh)` stabilizes variance and substantially lowers skewness, making raw-vs-log target comparison essential in Stage 3.\n"
        "4. **Near-Balanced Classification Target:** `sold_30d` is almost perfectly balanced (`49.35%` sold within 30 days vs `50.65%` unsold), meaning ROC-AUC and F1 are directly informative without synthetic oversampling, and the decision threshold can be tuned cleanly around `0.50` for business precision/recall trade-offs.\n"
        "5. **Sharp Two-Tier Liquidity Split Across Pune Localities:** High-ticket central/western areas (Shivajinagar, Viman Nagar, Baner, Aundh, Kothrud, Kharadi; median 101-118L) close slowly (`32%-38%` sold in 30 days), whereas affordable IT-corridor and southern suburbs (Hinjewadi, Wakad, Hadapsar, Katraj, Pimpri, Undri; median 65-94L) move nearly twice as fast (`57%-64%`). Locality-tier interactions are therefore critical for `sold_30d`.\n"
        "6. **Furnishing & Builder Grade Drive Quick Sales:** Furnished flats sell within 30 days `63.4%` of the time (vs `45.0%` Semi-furnished and `46.8%` Unfurnished), and Grade-A builder flats sell `59.3%` of the time (vs `46.0%` for Grade B and C) while also commanding a ~20L price premium over Grade C.\n"
        "7. **Divergent Feature Drivers Across the Two Targets:** Property price is dominated by size (`area_sqft_clean`, `bhk`, `bathrooms`) and locality rate per sq ft, whereas 30-day liquidity is driven by affordability, `amenities_score` (`+0.154`), `furnishing`, `builder_grade`, lower `age_years` (`-0.105`), and proximity to metro (`-0.063`). `facing` has minimal standalone effect (`47%-51%`)."
    ),
]

nb["cells"] = cells
km = KernelManager()
km.kernel_cmd = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
client = NotebookClient(nb, timeout=180, km=km)
client.execute()

out_path = ROOT / "notebooks" / "01_eda.ipynb"
out_path.parent.mkdir(parents=True, exist_ok=True)
with open(out_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"Executed and saved {out_path} ({out_path.stat().st_size // 1024} KB)")
