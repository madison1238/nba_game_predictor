
import pandas as pd
from pathlib import Path

DATA_DIR = Path("../data")
PROCESSED_DIR = DATA_DIR / "processed"

games = pd.read_csv(PROCESSED_DIR / "matchups_features.csv",low_memory=False)
games["gameDateTimeEst"] = pd.to_datetime(games["gameDateTimeEst"])
games = games.sort_values("gameDateTimeEst").reset_index(drop=True)
feature_columns = [col for col in games.columns if col.startswith(("home_", "away_", "diff_"))]
target_column = "homeWin"

train_cutoff = games["gameDateTimeEst"].quantile(0.70)
validation_cutoff = games["gameDateTimeEst"].quantile(0.85)
train = games[games["gameDateTimeEst"] <= train_cutoff].copy()
validation = games[(games["gameDateTimeEst"] > train_cutoff) &(games["gameDateTimeEst"] <= validation_cutoff)].copy()
test = games[ games["gameDateTimeEst"] > validation_cutoff].copy()

X_train = train[feature_columns]
y_train = train[target_column]

X_val = validation[feature_columns]
y_val = validation[target_column]

X_test = test[feature_columns]
y_test = test[target_column]

for name, dataset in [
    ("X_train", X_train),
    ("y_train", y_train),
    ("X_val", X_val),
    ("y_val", y_val),
    ("X_test", X_test),
    ("y_test", y_test),
]:
    dataset.to_csv(PROCESSED_DIR / f"{name}.csv", index=False)

print("TRAINING DATA PREPARATION COMPLETE")
print(f"\nNumber of input features: {len(feature_columns)}")

print("\nDataset sizes:")
print(f"Training:   {len(X_train):,}")
print(f"Validation: {len(X_val):,}")
print(f"Testing:    {len(X_test):,}")

print("\nMissing feature values:")
print(f"Training:   {X_train.isna().sum().sum():,}")
print(f"Validation: {X_val.isna().sum().sum():,}")
print(f"Testing:    {X_test.isna().sum().sum():,}")

print("\nHome win percentages:")
print(f"Training:   {y_train.mean() * 100:.2f}%")
print(f"Validation: {y_val.mean() * 100:.2f}%")
print(f"Testing:    {y_test.mean() * 100:.2f}%")

print("\nSaved all six datasets to:", PROCESSED_DIR)
