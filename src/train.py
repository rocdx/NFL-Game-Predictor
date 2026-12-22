"""Train a logistic regression win-probability model on the matchup feature table.

Trains the matchup-aware model (one row per game, home vs. away diff
features) by default. The original per-team constants/functions
(FEATURE_COLS, MODEL_PATH, load_training_table, ...) are kept intact and
still point at the old per-team model — predict.py depends on them —
they're just no longer invoked from __main__ here.
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

FEATURES_PATH = DATA_DIR / "features.parquet"
MODEL_PATH = DATA_DIR / "model.pkl"
FEATURE_COLS = ["offensive_epa", "defensive_epa", "pace_proxy", "rest_days", "is_home"]
TARGET_COL = "won"

MATCHUP_FEATURES_PATH = DATA_DIR / "matchup_features.parquet"
MATCHUP_MODEL_PATH = DATA_DIR / "matchup_model.pkl"
MATCHUP_FEATURE_COLS = [
    "off_epa_diff",
    "def_epa_diff",
    "pace_diff",
    "rest_diff",
    "qb_out_diff",
    "qb_questionable_diff",
]
MATCHUP_TARGET_COL = "home_team_won"


def _load_and_clean(path: Path, feature_cols: list[str], target_col: str) -> pd.DataFrame:
    """Load a feature table, dropping rows missing a feature or the target."""
    df = pd.read_parquet(path)

    required_cols = feature_cols + [target_col]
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


def load_training_table() -> pd.DataFrame:
    """Load the per-team feature table, dropping rows missing a feature or the target."""
    return _load_and_clean(FEATURES_PATH, FEATURE_COLS, TARGET_COL)


def load_matchup_training_table() -> pd.DataFrame:
    """Load the matchup feature table, dropping games missing a feature or the target."""
    return _load_and_clean(MATCHUP_FEATURES_PATH, MATCHUP_FEATURE_COLS, MATCHUP_TARGET_COL)


def time_based_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on all seasons except the most recent; test on the most recent season."""
    test_season = df["season"].max()
    train_df = df[df["season"] < test_season].reset_index(drop=True)
    test_df = df[df["season"] == test_season].reset_index(drop=True)

    print(f"Train seasons: {sorted(train_df['season'].unique())} ({len(train_df)} rows)")
    print(f"Test season: {test_season} ({len(test_df)} rows)")

    return train_df, test_df


def train_model(
    train_df: pd.DataFrame, feature_cols: list[str] = FEATURE_COLS, target_col: str = TARGET_COL
) -> LogisticRegression:
    model = LogisticRegression()
    model.fit(train_df[feature_cols], train_df[target_col])
    return model


if __name__ == "__main__":
    matchup_features = load_matchup_training_table()
    train_df, test_df = time_based_split(matchup_features)

    model = train_model(train_df, MATCHUP_FEATURE_COLS, MATCHUP_TARGET_COL)

    print("\nLearned coefficients:")
    for name, coef in zip(MATCHUP_FEATURE_COLS, model.coef_[0]):
        print(f"  {name}: {coef:.4f}")
    print(f"  intercept: {model.intercept_[0]:.4f}")

    joblib.dump(model, MATCHUP_MODEL_PATH)
    print(f"\nSaved model to {MATCHUP_MODEL_PATH}")
