from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"
MODEL_DIR = OUTPUT_DIR / "models"

TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"
SAMPLE_SUB_PATH = DATA_DIR / "sample_submission.csv"

SEED = 42
N_SPLITS = 5

TARGET_REG = "price_lakh"
TARGET_CLF = "sold_30d"
ID_COL = "id"

NUM_RAW = [
    "area_sqft", "bhk", "bathrooms", "floor", "total_floors",
    "age_years", "parking_slots", "metro_km", "school_rating",
    "amenities_score", "listing_month"
]
CAT_RAW = ["locality", "furnishing", "facing", "builder_grade"]
