"""Build the team-game feature table from cached weekly stats and schedules."""

from collections import defaultdict
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
TEAM_STATS_CACHE_PATH = DATA_DIR / "team_stats_weekly.parquet"
SCHEDULES_CACHE_PATH = DATA_DIR / "schedules.parquet"
FEATURES_CACHE_PATH = DATA_DIR / "features.parquet"

# Trailing window blends up to this many games total (current season +
# tail of previous season).
MAX_SLOTS = 8

# How much weight a team's current-season games get in the trailing
# average, keyed by current_games_played (games played so far this
# season, not counting the game being featured). The remaining weight
# (1 - current_weight) goes to games from the end of the previous
# season. Edit this table directly to retune the blend.
CURRENT_SEASON_WEIGHT_BY_GAMES_PLAYED = {
    0: 0.00,
    1: 0.10,
    2: 0.20,
    3: 0.35,
    4: 0.50,
    5: 0.65,
    6: 0.80,
    7: 0.90,
    8: 0.95,
    9: 1.00,  # 9+ games played this season
}
MAX_GAMES_PLAYED_KEY = max(CURRENT_SEASON_WEIGHT_BY_GAMES_PLAYED)

# nflreadpy's weekly team stats use each franchise's current abbreviation
# throughout its history, but load_schedules() uses whichever abbreviation
# was in use at the time of the game. Normalize the relocated franchises
# so the two sources join cleanly on team code.
TEAM_CODE_MAP = {"OAK": "LV", "SD": "LAC"}


def _load_team_stats() -> pd.DataFrame:
    if not TEAM_STATS_CACHE_PATH.exists():
        raise FileNotFoundError(
            f"{TEAM_STATS_CACHE_PATH} not found — run src/fetch_data.py first."
        )
    return pd.read_parquet(TEAM_STATS_CACHE_PATH)


def _load_schedules() -> pd.DataFrame:
    if not SCHEDULES_CACHE_PATH.exists():
        raise FileNotFoundError(
            f"{SCHEDULES_CACHE_PATH} not found — run src/fetch_data.py first."
        )
    schedules = pd.read_parquet(SCHEDULES_CACHE_PATH)
    schedules["home_team"] = schedules["home_team"].replace(TEAM_CODE_MAP)
    schedules["away_team"] = schedules["away_team"].replace(TEAM_CODE_MAP)
    return schedules


def _schedule_to_team_game(schedules: pd.DataFrame) -> pd.DataFrame:
    """Reshape one row per game into one row per team-game.

    Ties (rare, post-2012 OT rule) count as a loss for both teams —
    not addressed specially for v1.
    """
    home = schedules[["game_id", "home_team", "home_rest", "home_score", "away_score"]].rename(
        columns={"home_team": "team", "home_rest": "rest_days"}
    )
    home["is_home"] = 1
    home["won"] = (home["home_score"] > home["away_score"]).astype(int)

    away = schedules[["game_id", "away_team", "away_rest", "away_score", "home_score"]].rename(
        columns={"away_team": "team", "away_rest": "rest_days"}
    )
    away["is_home"] = 0
    away["won"] = (away["away_score"] > away["home_score"]).astype(int)

    cols = ["game_id", "team", "rest_days", "is_home", "won"]
    return pd.concat([home[cols], away[cols]], ignore_index=True)


def _weighted_trailing_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute weighted trailing offensive/defensive EPA and pace.

    For each team-game (rows must already be sorted by team, season,
    week), blends up to MAX_SLOTS games: the team's games so far this
    season (most recent first), weighted at `current_weight` looked up
    from CURRENT_SEASON_WEIGHT_BY_GAMES_PLAYED, plus, filling any
    remaining slots, the most recent games from the end of the
    previous season, weighted at `1 - current_weight`. Excludes the
    current game itself, so there's no data leakage. Postseason games
    are never used to fill a slot (current or prior season) — only
    REG games feed the trailing window — though a postseason game can
    still appear as a row to compute features for.
    """
    history = defaultdict(lambda: defaultdict(list))  # team -> season -> [(off, def, pace)]
    current_games_played_col = []
    offensive_epa_col = []
    defensive_epa_col = []
    pace_proxy_col = []

    for row in df.itertuples():
        current_season_games = history[row.team][row.season]
        prior_season_games = history[row.team][row.season - 1]

        current_games_played = len(current_season_games)
        current_games_played_col.append(current_games_played)

        current_weight = CURRENT_SEASON_WEIGHT_BY_GAMES_PLAYED[
            min(current_games_played, MAX_GAMES_PLAYED_KEY)
        ]
        prior_weight = 1 - current_weight

        n_current = min(current_games_played, MAX_SLOTS)
        n_prior = MAX_SLOTS - n_current
        current_slots = current_season_games[-n_current:] if n_current else []
        prior_slots = prior_season_games[-n_prior:] if n_prior else []

        weighted_games = [(current_weight, g) for g in current_slots] + [
            (prior_weight, g) for g in prior_slots
        ]
        weight_total = sum(w for w, _ in weighted_games)

        if weight_total == 0:
            offensive_epa_col.append(float("nan"))
            defensive_epa_col.append(float("nan"))
            pace_proxy_col.append(float("nan"))
        else:
            offensive_epa_col.append(sum(w * g[0] for w, g in weighted_games) / weight_total)
            defensive_epa_col.append(sum(w * g[1] for w, g in weighted_games) / weight_total)
            pace_proxy_col.append(sum(w * g[2] for w, g in weighted_games) / weight_total)

        # Record this game's own stats only after computing its features
        # above, so it never leaks into its own trailing window. Postseason
        # games are excluded from the trailing window pool entirely (both
        # as current- and prior-season slots) — only REG games feed future
        # trailing averages.
        if row.season_type == "REG":
            current_season_games.append((row.team_epa, row.opponent_team_epa, row.plays))

    df = df.copy()
    df["current_games_played"] = current_games_played_col
    df["offensive_epa"] = offensive_epa_col
    df["defensive_epa"] = defensive_epa_col
    df["pace_proxy"] = pace_proxy_col
    return df


def build_features() -> pd.DataFrame:
    """Build a one-row-per-team-game feature table.

    Joins weekly team stats with game schedules and computes rolling,
    no-leakage trailing averages for offensive/defensive EPA and pace.
    """
    team_stats = _load_team_stats().copy()
    schedules = _load_schedules()

    team_stats["team_epa"] = team_stats["passing_epa"] + team_stats["rushing_epa"]
    team_stats["plays"] = team_stats["attempts"] + team_stats["carries"]

    team_game = _schedule_to_team_game(schedules)

    df = team_stats.merge(team_game, on=["game_id", "team"], how="inner", validate="one_to_one")

    # defensive raw value: the EPA the opponent scored in this same game,
    # i.e. EPA this team allowed. Looked up here so it's available
    # alongside team_epa/plays when building trailing history below.
    opponent_epa = team_stats[["game_id", "team", "team_epa"]].rename(
        columns={"team": "opponent_team", "team_epa": "opponent_team_epa"}
    )
    df = df.merge(opponent_epa, on=["game_id", "opponent_team"], how="left")

    df = df.sort_values(["team", "season", "week"]).reset_index(drop=True)
    df = _weighted_trailing_features(df)

    # KNOWN LIMITATION (v1): a team's early games — in its first tracked
    # season, or early in a season with no previous-season tail to draw
    # on — are blended from fewer than MAX_SLOTS games. Not addressed
    # for v1.

    feature_cols = [
        "game_id",
        "season",
        "week",
        "team",
        "opponent_team",
        "offensive_epa",
        "defensive_epa",
        "pace_proxy",
        "current_games_played",
        "rest_days",
        "is_home",
        "won",
    ]
    features = df[feature_cols].sort_values(["season", "week", "team"]).reset_index(drop=True)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    features.to_parquet(FEATURES_CACHE_PATH, index=False)
    print(f"Cached {len(features)} rows to {FEATURES_CACHE_PATH}")

    return features


if __name__ == "__main__":
    features = build_features()
    print(features.shape)
    print(features.head(10))
