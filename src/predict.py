"""Generate win probability predictions for a given week's matchups.

Loads the already-trained matchup-aware model (data/matchup_model.pkl) —
does not retrain. Feature values for the upcoming games are computed with
the exact same rolling-window / season-transition-weighting logic and the
same matchup diff formulas as features.py, reused directly from that
module, applied only to games strictly before the requested week.
"""

import argparse

import joblib
import pandas as pd

from features import (
    _load_injuries,
    _load_schedules,
    _load_team_stats,
    _merge_team_stats_and_schedule,
    _weighted_trailing_features,
    build_matchup_features,
)
from train import MATCHUP_FEATURE_COLS, MATCHUP_MODEL_PATH

# Per-team raw values checked for missing history before a game is scored —
# these feed the diffs that build_matchup_features() computes.
RAW_FEATURE_COLS = ["offensive_epa", "defensive_epa", "pace_proxy", "rest_days"]

# Placeholder raw values for a not-yet-played game. _weighted_trailing_features
# only reads these when appending a REG row to history for future rows to see
# — marking synthetic rows POST skips that append, so they're never used.
SYNTHETIC_SEASON_TYPE = "POST"


def _synthetic_row(game_id: str, season: int, week: int, team: str, opponent_team: str, rest_days, is_home: int) -> dict:
    return {
        "game_id": game_id,
        "season": season,
        "week": week,
        "team": team,
        "opponent_team": opponent_team,
        "season_type": SYNTHETIC_SEASON_TYPE,
        "team_epa": float("nan"),
        "plays": float("nan"),
        "opponent_team_epa": float("nan"),
        "rest_days": rest_days,
        "is_home": is_home,
        "won": None,
    }


def compute_matchup_features(season: int, week: int) -> pd.DataFrame:
    """Compute trailing feature rows for every team playing in season/week.

    Returns one row per team-side (home and away) for each game that
    week, with offensive_epa/defensive_epa/pace_proxy/current_games_played
    computed from that team's games strictly before this week — the same
    logic features.py uses, just applied to a hypothetical next game.
    """
    team_stats = _load_team_stats()
    schedules = _load_schedules()

    week_games = schedules[(schedules["season"] == season) & (schedules["week"] == week)]
    if week_games.empty:
        raise ValueError(f"No games found in the schedule for season={season}, week={week}.")

    history = _merge_team_stats_and_schedule(team_stats, schedules)
    prior_history = history[
        (history["season"] < season) | ((history["season"] == season) & (history["week"] < week))
    ]

    synthetic_rows = []
    for game in week_games.itertuples():
        synthetic_rows.append(
            _synthetic_row(game.game_id, season, week, game.home_team, game.away_team, game.home_rest, 1)
        )
        synthetic_rows.append(
            _synthetic_row(game.game_id, season, week, game.away_team, game.home_team, game.away_rest, 0)
        )

    combined = pd.concat([prior_history, pd.DataFrame(synthetic_rows)], ignore_index=True)
    combined = combined.sort_values(["team", "season", "week"]).reset_index(drop=True)
    combined = _weighted_trailing_features(combined)

    matchup_features = combined[(combined["season"] == season) & (combined["week"] == week)]
    return matchup_features.reset_index(drop=True)


def predict_week(season: int, week: int) -> pd.DataFrame:
    """Predict home/away win probabilities for every game in season/week."""
    model = joblib.load(MATCHUP_MODEL_PATH)
    team_features = compute_matchup_features(season, week)

    # Same diff formulas the model was trained on, reused directly from
    # features.py rather than reimplemented here. cache=False: this is a
    # small hypothetical-game slice, not the real training set — must not
    # overwrite data/matchup_features.parquet.
    matchup_diffs = build_matchup_features(team_features=team_features, cache=False)

    rows = []
    for _, diff_row in matchup_diffs.iterrows():
        game_rows = team_features[team_features["game_id"] == diff_row["game_id"]]
        home = game_rows[game_rows["is_home"] == 1].iloc[0]
        away = game_rows[game_rows["is_home"] == 0].iloc[0]

        missing_home = home[RAW_FEATURE_COLS].isnull().any()
        missing_away = away[RAW_FEATURE_COLS].isnull().any()

        if missing_home or missing_away:
            rows.append(
                {
                    "home_team": diff_row["home_team"],
                    "away_team": diff_row["away_team"],
                    "home_win_prob": None,
                    "away_win_prob": None,
                    "warning": (
                        f"Not enough historical data for "
                        f"{home['team'] if missing_home else away['team']} yet — skipped."
                    ),
                }
            )
            continue

        home_win_prob = model.predict_proba(diff_row[MATCHUP_FEATURE_COLS].to_frame().T)[0, 1]
        rows.append(
            {
                "home_team": diff_row["home_team"],
                "away_team": diff_row["away_team"],
                "home_win_prob": home_win_prob,
                "away_win_prob": 1 - home_win_prob,
                "warning": None,
            }
        )

    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict win probabilities for a week's NFL games.")
    parser.add_argument("--season", type=int, required=True)
    parser.add_argument("--week", type=int, required=True)
    args = parser.parse_args()

    try:
        predictions = predict_week(args.season, args.week)
    except ValueError as e:
        raise SystemExit(f"Error: {e}")

    injuries = _load_injuries()
    if injuries[(injuries["season"] == args.season) & (injuries["week"] == args.week)].empty:
        print(
            f"\nWARNING: no cached injury report for season {args.season}, week {args.week}. "
            "QB injuries may be missed. Refresh the data with src/fetch_data.py."
        )

    ok = predictions[predictions["warning"].isnull()]
    skipped = predictions[predictions["warning"].notnull()]

    if not ok.empty:
        display = ok[["home_team", "away_team", "home_win_prob", "away_win_prob"]].copy()
        display["home_win_prob"] = display["home_win_prob"].map(lambda p: f"{p:.1%}")
        display["away_win_prob"] = display["away_win_prob"].map(lambda p: f"{p:.1%}")
        print(f"\nPredictions for season {args.season}, week {args.week}:\n")
        print(display.to_string(index=False))

    if not skipped.empty:
        print("\nWarnings:")
        for _, row in skipped.iterrows():
            print(f"  {row['home_team']} vs {row['away_team']}: {row['warning']}")
