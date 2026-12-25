import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FURNISHING_MAP = {"Unfurnished": 0, "Semi-furnished": 1, "Furnished": 2}
GRADE_MAP = {"C": 0, "B": 1, "A": 2}


class NestWorthFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Leak-free domain feature engineering fitted strictly on training folds.
    - Fixes 10x area_sqft typos using training-fold per-BHK medians
    - Computes smoothed locality price-per-sqft & premium locality flag on train fold only
    - Builds floor_ratio, age_band, metro_x_premium, cyclical month, ordinal encodings
    """
    def __init__(self, y_is_log=False, typo_multiplier=3.5, premium_quantile=0.75, smoothing=10.0):
        self.y_is_log = y_is_log
        self.typo_multiplier = typo_multiplier
        self.premium_quantile = premium_quantile
        self.smoothing = smoothing

    def _clean_area(self, df):
        area = df["area_sqft"].astype(float).copy()
        bhk = df["bhk"].fillna(self.global_bhk_median_)
        expected = bhk.map(self.bhk_area_median_).fillna(self.global_area_median_)
        typo_mask = area > (self.typo_multiplier * expected)
        area.loc[typo_mask] = area.loc[typo_mask] / 10.0
        return area, typo_mask.astype(int)

    def fit(self, X, y=None, price_lakh=None):
        df = X.copy()
        self.global_bhk_median_ = float(df["bhk"].median())
        self.global_area_median_ = float(df["area_sqft"].median())
        self.bhk_area_median_ = df.groupby("bhk")["area_sqft"].median().to_dict()

        clean_area, _ = self._clean_area(df)

        # Training-fold-only locality median school rating (for smarter imputation reference)
        self.loc_school_median_ = df.groupby("locality")["school_rating"].median().to_dict()
        self.global_school_median_ = float(df["school_rating"].median())

        # Determine continuous price_lakh strictly from training fold
        target_price = None
        if price_lakh is not None:
            target_price = pd.Series(np.asarray(price_lakh, dtype=float), index=df.index)
        elif y is not None:
            y_arr = np.asarray(y, dtype=float)
            if not set(np.unique(y_arr[~np.isnan(y_arr)])).issubset({0.0, 1.0}):
                target_price = pd.Series(
                    np.expm1(y_arr) if self.y_is_log else y_arr,
                    index=df.index
                )

        if target_price is not None:
            ppsf = (target_price * 1e5) / clean_area.replace(0, np.nan)
            self.global_ppsf_ = float(ppsf.median())
            stats = pd.DataFrame({"locality": df["locality"], "ppsf": ppsf}).dropna()
            grp = stats.groupby("locality")["ppsf"].agg(["count", "mean"])
            smoothed = (
                (grp["count"] * grp["mean"] + self.smoothing * self.global_ppsf_)
                / (grp["count"] + self.smoothing)
            )
            self.locality_ppsf_ = smoothed.to_dict()
            threshold = float(smoothed.quantile(self.premium_quantile))
            self.premium_localities_ = set(smoothed[smoothed >= threshold].index)
        else:
            self.global_ppsf_ = 0.0
            self.locality_ppsf_ = {}
            self.premium_localities_ = set()

        return self

    def transform(self, X):
        df = X.copy()
        clean_area, typo_flag = self._clean_area(df)
        df["area_sqft_clean"] = clean_area
        df["log_area_sqft"] = np.log1p(clean_area)
        df["area_typo_flag"] = typo_flag

        # School rating missingness flag + locality-aware fallback (train-fold medians only)
        df["school_rating_missing"] = df["school_rating"].isna().astype(int)
        loc_fallback = df["locality"].map(self.loc_school_median_).fillna(self.global_school_median_)
        df["school_rating_filled"] = df["school_rating"].fillna(loc_fallback)

        # Structural features
        total_floors_safe = df["total_floors"].replace(0, np.nan)
        df["floor_ratio"] = (df["floor"] / total_floors_safe).clip(0, 1)
        df["is_top_floor"] = (df["floor"] >= df["total_floors"]).astype(int)
        df["is_ground_floor"] = (df["floor"] == 0).astype(int)
        df["area_per_bhk"] = df["area_sqft_clean"] / df["bhk"].replace(0, np.nan)
        df["bath_to_bhk"] = df["bathrooms"] / df["bhk"].replace(0, np.nan)

        # Ordinal domain encodings
        df["furnishing_ord"] = df["furnishing"].map(FURNISHING_MAP).fillna(1)
        df["builder_grade_ord"] = df["builder_grade"].map(GRADE_MAP).fillna(1)

        # Age bands
        df["age_band"] = pd.cut(
            df["age_years"],
            bins=[-np.inf, 2, 7, 15, np.inf],
            labels=["new", "modern", "mid", "old"]
        ).astype(str)

        # Cyclical seasonality
        df["month_sin"] = np.sin(2 * np.pi * df["listing_month"] / 12.0)
        df["month_cos"] = np.cos(2 * np.pi * df["listing_month"] / 12.0)

        # Fold-safe locality PPSF & metro x premium interaction
        df["locality_ppsf"] = df["locality"].map(self.locality_ppsf_).fillna(self.global_ppsf_)
        df["est_base_price_lakh"] = (df["locality_ppsf"] * df["area_sqft_clean"]) / 1e5
        df["log_est_base_price"] = np.log1p(np.clip(df["est_base_price_lakh"], 0, None))
        df["is_premium_area"] = df["locality"].isin(self.premium_localities_).astype(int)
        df["metro_x_premium"] = df["metro_km"] * df["is_premium_area"]
        df["area_x_grade"] = df["area_sqft_clean"] * (df["builder_grade_ord"] + 1)

        return df.drop(columns=["area_sqft", "school_rating"], errors="ignore")


ENG_NUM_COLS = [
    "area_sqft_clean", "log_area_sqft", "area_typo_flag", "school_rating_missing",
    "school_rating_filled", "bhk", "bathrooms", "floor", "total_floors",
    "age_years", "parking_slots", "metro_km", "amenities_score", "listing_month",
    "floor_ratio", "is_top_floor", "is_ground_floor", "area_per_bhk", "bath_to_bhk",
    "furnishing_ord", "builder_grade_ord", "month_sin", "month_cos",
    "locality_ppsf", "est_base_price_lakh", "log_est_base_price",
    "is_premium_area", "metro_x_premium", "area_x_grade"
]
ENG_CAT_COLS = ["locality", "furnishing", "facing", "builder_grade", "age_band"]


def build_column_transformer(scale_numeric=True):
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), ENG_NUM_COLS),
            ("cat", Pipeline(cat_steps), ENG_CAT_COLS),
        ],
        remainder="drop",
    )


def build_model_pipeline(estimator, y_is_log=False, scale_numeric=True):
    return Pipeline([
        ("engineer", NestWorthFeatureEngineer(y_is_log=y_is_log)),
        ("preprocess", build_column_transformer(scale_numeric=scale_numeric)),
        ("model", estimator),
    ])
