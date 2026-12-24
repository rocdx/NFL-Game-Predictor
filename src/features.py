"""Build the team-game feature table from cached weekly stats and schedules."""

from collections import defaultdict
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
TEAM_STATS_CACHE_PATH = DATA_DIR / "team_stats_weekly.parquet"
SCHEDULES_CACHE_PATH = DATA_DIR / "schedules.parquet"
FEATURES_CACHE_PATH = DATA_DIR / "features.parquet"
MATCHUP_FEATURES_CACHE_PATH = DATA_DIR / "matchup_features.parquet"
PLAYER_STATS_CACHE_PATH = DATA_DIR / "player_stats_weekly.parquet"
INJURIES_CACHE_PATH = DATA_DIR / "injuries.parquet"
ROSTERS_CACHE_PATH = DATA_DIR / "rosters_weekly.parquet"

# The trailing window holds at least this many games: every game so far
# this season, topped up from the tail of the previous season. Past this
# many current-season games it keeps growing rather than dropping old ones.
MIN_SLOTS = 8

# A current-season game this many games older than the latest one counts
# half as much. Best recency setting on 2019-2024 walk-forward log-loss.
RECENCY_HALF_LIFE_GAMES = 12

# Games used to decide who a team's expected starting QB is.
QB_LOOKBACK_GAMES = 4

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


def _load_player_stats() -> pd.DataFrame:
    if not PLAYER_STATS_CACHE_PATH.exists():
        raise FileNotFoundError(
            f"{PLAYER_STATS_CACHE_PATH} not found — run src/fetch_data.py first."
        )
    return pd.read_parquet(PLAYER_STATS_CACHE_PATH)


def _load_injuries() -> pd.DataFrame:
    if not INJURIES_CACHE_PATH.exists():
        raise FileNotFoundError(f"{INJURIES_CACHE_PATH} not found — run src/fetch_data.py first.")
    injuries = pd.read_parquet(INJURIES_CACHE_PATH)
    injuries["team"] = injuries["team"].replace(TEAM_CODE_MAP)
    injuries["season"] = injuries["season"].astype(int)
    injuries["week"] = injuries["week"].astype(int)
    return injuries


def _load_rosters() -> pd.DataFrame:
    if not ROSTERS_CACHE_PATH.exists():
        raise FileNotFoundError(f"{ROSTERS_CACHE_PATH} not found — run src/fetch_data.py first.")
    rosters = pd.read_parquet(ROSTERS_CACHE_PATH).dropna(subset=["gsis_id"])
    rosters["team"] = rosters["team"].replace(TEAM_CODE_MAP)
    return rosters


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
    week), blends all of the team's games so far this season, weighted
    at `current_weight` looked up from
    CURRENT_SEASON_WEIGHT_BY_GAMES_PLAYED, plus, if that is fewer than
    MIN_SLOTS games, the most recent games from the end of the previous
    season, weighted at `1 - current_weight`. Within the current season,
    recent games count more (RECENCY_HALF_LIFE_GAMES). Excludes the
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

        n_prior = max(0, MIN_SLOTS - current_games_played)
        prior_slots = prior_season_games[-n_prior:] if n_prior else []

        # Rescaled to average 1, so recency only shifts weight between
        # current-season games and leaves the current/prior split alone.
        recency = [
            0.5 ** (games_ago / RECENCY_HALF_LIFE_GAMES) for games_ago in reversed(range(current_games_played))
        ]
        recency_mean = sum(recency) / len(recency) if recency else 1.0

        weighted_games = [
            (current_weight * rec / recency_mean, g) for rec, g in zip(recency, current_season_games)
        ] + [(prior_weight, g) for g in prior_slots]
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


def _merge_team_stats_and_schedule(team_stats: pd.DataFrame, schedules: pd.DataFrame) -> pd.DataFrame:
    """Join weekly team stats with game schedules into one row per team-game.

    Adds team_epa, plays, and opponent_team_epa (the raw per-game values
    that _weighted_trailing_features rolls forward), plus rest_days/
    is_home/won from the schedule. Does not compute trailing features.
    """
    team_stats = team_stats.copy()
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

    return df


def build_features() -> pd.DataFrame:
    """Build a one-row-per-team-game feature table.

    Joins weekly team stats with game schedules and computes rolling,
    no-leakage trailing averages for offensive/defensive EPA and pace.
    """
    team_stats = _load_team_stats()
    schedules = _load_schedules()

    df = _merge_team_stats_and_schedule(team_stats, schedules)
    df = df.sort_values(["team", "season", "week"]).reset_index(drop=True)
    df = _weighted_trailing_features(df)

    # KNOWN LIMITATION (v1): a team's early games — in its first tracked
    # season, or early in a season with no previous-season tail to draw
    # on — are blended from fewer than MIN_SLOTS games. Not addressed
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


def build_qb_status(team_weeks: pd.DataFrame) -> pd.DataFrame:
    """Availability of each team's expected starting QB, one row per team_weeks row.

    The expected starter is the QB with the most attempts over the team's
    previous QB_LOOKBACK_GAMES games. The game's own attempts are never used:
    a QB who is out has none, so his backup would look like the starter.
    """
    stats = _load_player_stats()
    qbs = stats[(stats["position"] == "QB") & (stats["attempts"] > 0)]
    qbs_by_team = dict(list(qbs.groupby("team")))

    key = ["season", "week", "team", "gsis_id"]
    injuries = _load_injuries().dropna(subset=["gsis_id"])
    report = injuries.drop_duplicates(key, keep="last").set_index(key)["report_status"].to_dict()
    rosters = _load_rosters()
    roster = rosters.drop_duplicates(key, keep="last").set_index(key)["status"].to_dict()
    roster_weeks = sorted(set(zip(rosters["season"], rosters["week"])))

    rows = []
    for season, week, team in team_weeks[["season", "week", "team"]].itertuples(index=False, name=None):
        out = questionable = 0
        past = qbs_by_team[team]
        past = past[(past["season"] < season) | ((past["season"] == season) & (past["week"] < week))]
        if not past.empty:
            recent = past[["season", "week"]].drop_duplicates().sort_values(["season", "week"]).tail(QB_LOOKBACK_GAMES)
            starter = past.merge(recent, on=["season", "week"]).groupby("player_id")["attempts"].sum().idxmax()
            status = report.get((season, week, team, starter))
            # An upcoming week's roster may not be published yet, so use the latest one this season.
            roster_week = max((w for s, w in roster_weeks if s == season and w <= week), default=week)
            on_reserve = roster.get((season, roster_week, team, starter)) == "RES"
            out = int(status == "Out" or on_reserve)
            questionable = int(not out and status in ("Questionable", "Doubtful"))
        rows.append((season, week, team, out, questionable))
    return pd.DataFrame(rows, columns=["season", "week", "team", "qb_out", "qb_questionable"])


def build_matchup_features(team_features: pd.DataFrame | None = None, cache: bool = True) -> pd.DataFrame:
    """Build a one-row-per-game matchup table from the per-team feature table.

    Combines each game's two team-perspective rows (home and away) into a
    single row of diff features, so the model directly compares the two
    teams instead of scoring each one in isolation. `is_home` is dropped:
    every row is now framed from the home team's perspective by
    construction, so it would be a constant with no signal for the model
    — home-field advantage shows up in the intercept instead.

    Set cache=False to skip writing MATCHUP_FEATURES_CACHE_PATH — used by
    predict.py, which passes in a small hypothetical-game slice and must
    not overwrite the real training cache with it.
    """
    if team_features is None:
        if not FEATURES_CACHE_PATH.exists():
            raise FileNotFoundError(
                f"{FEATURES_CACHE_PATH} not found — run `python src/features.py` first."
            )
        team_features = pd.read_parquet(FEATURES_CACHE_PATH)

    home = team_features[team_features["is_home"] == 1]
    away = team_features[team_features["is_home"] == 0]

    matchup = home.merge(away, on="game_id", how="inner", suffixes=("_home", "_away"), validate="one_to_one")

    # defensive_epa is "higher = worse defense" (EPA allowed), so these are
    # sums, not differences — both terms push off_epa_diff up when home's
    # offense should do well (strong home offense + weak away defense), and
    # both terms push def_epa_diff up when home's defense is in trouble
    # (weak home defense + strong away offense) — expect a negative
    # coefficient on def_epa_diff.
    matchup["off_epa_diff"] = matchup["offensive_epa_home"] + matchup["defensive_epa_away"]
    matchup["def_epa_diff"] = matchup["defensive_epa_home"] + matchup["offensive_epa_away"]
    matchup["pace_diff"] = matchup["pace_proxy_home"] - matchup["pace_proxy_away"]
    matchup["rest_diff"] = matchup["rest_days_home"] - matchup["rest_days_away"]
    matchup["home_team_won"] = matchup["won_home"]

    matchup = matchup.rename(
        columns={"season_home": "season", "week_home": "week", "team_home": "home_team", "team_away": "away_team"}
    )

    qb_status = build_qb_status(team_features)
    for side in ("home", "away"):
        side_status = qb_status.rename(
            columns={"team": f"{side}_team", "qb_out": f"{side}_qb_out", "qb_questionable": f"{side}_qb_questionable"}
        )
        matchup = matchup.merge(side_status, on=["season", "week", f"{side}_team"], how="left", validate="one_to_one")
    matchup["qb_out_diff"] = matchup["home_qb_out"] - matchup["away_qb_out"]
    matchup["qb_questionable_diff"] = matchup["home_qb_questionable"] - matchup["away_qb_questionable"]

    matchup_cols = [
        "game_id",
        "season",
        "week",
        "home_team",
        "away_team",
        "off_epa_diff",
        "def_epa_diff",
        "pace_diff",
        "rest_diff",
        "home_qb_out",
        "home_qb_questionable",
        "away_qb_out",
        "away_qb_questionable",
        "qb_out_diff",
        "qb_questionable_diff",
        "home_team_won",
    ]
    matchup_features = matchup[matchup_cols].sort_values(["season", "week", "home_team"]).reset_index(drop=True)

    if cache:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        matchup_features.to_parquet(MATCHUP_FEATURES_CACHE_PATH, index=False)
        print(f"Cached {len(matchup_features)} rows to {MATCHUP_FEATURES_CACHE_PATH}")

    return matchup_features


if __name__ == "__main__":
    features = build_features()
    print(features.shape)
    print(features.head(10))

    matchup_features = build_matchup_features(features)
    print(matchup_features.shape)
    print(matchup_features.head(10))
