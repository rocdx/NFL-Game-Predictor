import pandas as pd
import joblib

matchup_features = pd.read_parquet("data/matchup_features.parquet")
matchup_model = joblib.load("data/matchup_model.pkl")

feature_cols = ["off_epa_diff", "def_epa_diff", "pace_diff", "rest_diff"]
most_recent_season = matchup_features["season"].max()
test = matchup_features[matchup_features["season"] == most_recent_season].dropna(subset=feature_cols + ["home_team_won"])

probs = matchup_model.predict_proba(test[feature_cols])[:, 1]
print("--- Prediction spread ---")
print(pd.Series(probs).describe())

print("\n--- Correlation check ---")
print(test[feature_cols + ["home_team_won"]].corr()["home_team_won"])

print("\n--- Columns available ---")
print(test.columns.tolist())

game = test[(test["home_team"] == "MIA") & (test["away_team"] == "BUF") & (test["week"] == 10)]
print(game)
prob = matchup_model.predict_proba(game[feature_cols])[:, 1]
print(f"MIA win probability: {prob}")