import pandas as pd

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
sub = pd.read_csv("data/sample_submission.csv")

print("=== SHAPES ===")
print(f"train: {train.shape} | test: {test.shape} | sample_sub: {sub.shape}")

print("\n=== SAMPLE SUBMISSION HEAD ===")
print(sub.head(3))

print("\n=== TRAIN COLUMNS & DTYPES ===")
print(train.dtypes)

print("\n=== MISSING VALUES (TRAIN vs TEST) ===")
miss = pd.DataFrame({
    "train_nulls": train.isna().sum(),
    "test_nulls": test.isna().sum()
})
print(miss[(miss["train_nulls"] > 0) | (miss["test_nulls"] > 0)])

print("\n=== NUMERIC SUMMARY (TRAIN) ===")
print(train.describe().T[["min", "25%", "50%", "75%", "max"]])

print("\n=== CATEGORICAL UNIQUE VALUES ===")
for col in train.select_dtypes(include=["object", "category", "string"]).columns:
    print(f"{col} ({train[col].nunique()}): {train[col].dropna().unique()[:15]}")

print("\n=== TARGETS ===")
print("price_lakh:", train["price_lakh"].describe().to_dict())
print("sold_30d value counts:\n", train["sold_30d"].value_counts(normalize=True))
