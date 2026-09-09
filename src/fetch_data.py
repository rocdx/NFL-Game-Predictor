"""Fetch and locally cache weekly team-level NFL stats via nflreadpy."""

import datetime
from pathlib import Path

import nflreadpy as nfl
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
TEAM_STATS_CACHE_PATH = DATA_DIR / "team_stats_weekly.parquet"
SCHEDULES_CACHE_PATH = DATA_DIR / "schedules.parquet"
N_SEASONS = 10


def _seasons(n_seasons: int, current_season: int | None = None) -> list[int]:
    """Return the last `n_seasons` season years, ending at `current_season`.

    Defaults to the real-world calendar year rather than
    nflreadpy's get_current_season(), which can lag behind — it reported
    2025 after 2026 schedule/stat data was already available. Pass
    current_season explicitly to override either way.
    """
    if current_season is None:
        current_season = datetime.date.today().year
    return list(range(current_season - n_seasons + 1, current_season + 1))


def _load_team_stats_available(seasons: list[int]) -> pd.DataFrame:
    """Load team stats for `seasons`, dropping the newest season(s) if their
    stats file isn't published yet (e.g. a season with no completed games)
    instead of failing the whole fetch.
    """
    print(f"Fetching weekly team stats for seasons {seasons[0]}-{seasons[-1]}...")
    try:
        return nfl.load_team_stats(seasons=seasons, summary_level="week").to_pandas()
    except ConnectionError:
        if len(seasons) == 1:
            raise
        print(f"  Season {seasons[-1]} stats not available yet — dropping it and retrying.")
        return _load_team_stats_available(seasons[:-1])


def fetch_team_stats(n_seasons: int = N_SEASONS, current_season: int | None = None) -> pd.DataFrame:
    """Load weekly team-level stats for the last `n_seasons` NFL seasons.

    Loads from the local parquet cache in data/ if it exists; otherwise
    pulls the data from nflreadpy and writes the cache for next time.
    """

    if TEAM_STATS_CACHE_PATH.exists():
        print(f"Loading cached data from {TEAM_STATS_CACHE_PATH}")
        return pd.read_parquet(TEAM_STATS_CACHE_PATH)

    seasons = _seasons(n_seasons, current_season)
    df = _load_team_stats_available(seasons)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(TEAM_STATS_CACHE_PATH, index=False)
    print(f"Cached {len(df)} rows to {TEAM_STATS_CACHE_PATH}")

    return df


def fetch_schedules(n_seasons: int = N_SEASONS, current_season: int | None = None) -> pd.DataFrame:
    """Load game schedules/results for the last `n_seasons` NFL seasons.

    Loads from the local parquet cache in data/ if it exists; otherwise
    pulls the data from nflreadpy and writes the cache for next time.
    """
    if SCHEDULES_CACHE_PATH.exists():
        print(f"Loading cached data from {SCHEDULES_CACHE_PATH}")
        return pd.read_parquet(SCHEDULES_CACHE_PATH)

    seasons = _seasons(n_seasons, current_season)
    print(f"Fetching schedules for seasons {seasons[0]}-{seasons[-1]}...")

    df = nfl.load_schedules(seasons=seasons).to_pandas()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(SCHEDULES_CACHE_PATH, index=False)
    print(f"Cached {len(df)} rows to {SCHEDULES_CACHE_PATH}")

    return df


if __name__ == "__main__":
    team_stats = fetch_team_stats()
    print(team_stats.shape)
    print(team_stats.head())

    schedules = fetch_schedules()
    print(schedules.shape)
    print(schedules.head())
