"""Train a logistic regression win-probability model on the feature table."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
FEATURES_PATH = DATA_DIR / "features.parquet"
MODEL_PATH = DATA_DIR / "model.pkl"

FEATURE_COLS = ["offensive_epa", "defensive_epa", "pace_proxy", "rest_days", "is_home"]
TARGET_COL = "won"


def load_training_table() -> pd.DataFrame:
    """Load the feature table, dropping rows missing a feature or the target."""
    df = pd.read_parquet(FEATURES_PATH)

    required_cols = FEATURE_COLS + [TARGET_COL]
    missing_mask = df[required_cols].isnull().any(axis=1)
    n_dropped = int(missing_mask.sum())

    if n_dropped:
        print(f"Dropping {n_dropped} rows with missing values:")
        for col in required_cols:
            col_missing = int(df[col].isnull().sum())
            if col_missing:
                # These are early-season games with no trailing history at
                # all yet (a team's first tracked game, with no prior
                # season to blend from either) — see features.py.
                print(f"  {col}: {col_missing} missing")

    return df.loc[~missing_mask].reset_index(drop=True)


def time_based_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on all seasons except the most recent; test on the most recent season."""
    test_season = df["season"].max()
    train_df = df[df["season"] < test_season].reset_index(drop=True)
    test_df = df[df["season"] == test_season].reset_index(drop=True)

    print(f"Train seasons: {sorted(train_df['season'].unique())} ({len(train_df)} rows)")
    print(f"Test season: {test_season} ({len(test_df)} rows)")

    return train_df, test_df


def train_model(train_df: pd.DataFrame) -> LogisticRegression:
    model = LogisticRegression()
    model.fit(train_df[FEATURE_COLS], train_df[TARGET_COL])
    return model


if __name__ == "__main__":
    features = load_training_table()
    train_df, test_df = time_based_split(features)

    model = train_model(train_df)

    print("\nLearned coefficients:")
    for name, coef in zip(FEATURE_COLS, model.coef_[0]):
        print(f"  {name}: {coef:.4f}")
    print(f"  intercept: {model.intercept_[0]:.4f}")

    joblib.dump(model, MODEL_PATH)
    print(f"\nSaved model to {MODEL_PATH}")
