# NFL Weekly Game Predictor

## Goal
Predict win probability for each NFL matchup, week by week, to compare
against sportsbook moneyline odds. Output: terminal only for now.

## Stack
- nflreadpy for data (weekly NFLverse stats + schedules) — returns polars,
  converted to pandas via .to_pandas()
- pandas for feature engineering
- scikit-learn (LogisticRegression) for modeling
- seaborn for exploration/diagnostics

## Critical constraints (do not violate)
- NO DATA LEAKAGE: rolling features use .shift(1) before .rolling() — never
  include the current game's own stats.
- Train/test splits must be TIME-BASED (most recent season = test), never
  sklearn's default shuffled split.
- Primary eval metrics: log-loss and calibration curve. Baseline to beat:
  ~0.693 (always predicting 50/50).

## MODEL ARCHITECTURE: matchup-aware (current, as of this session)
Originally built as one-row-per-team (model only saw one team's own stats,
never the opponent's — this was a real, confirmed bug: e.g. MIA vs BUF
predicted 50/50 despite BUF being a clear favorite, because the model
literally never looked at BUF's numbers).

Fixed by restructuring to one row per GAME (`data/matchup_features.parquet`,
built via `build_matchup_features()` in features.py). Features:
- off_epa_diff = home_offensive_epa + away_defensive_epa  (SUM, not
  difference — defensive_epa is "EPA allowed" so higher=worse; a stingy
  away defense should LOWER this score, which a sum does correctly and a
  difference does not. Got this wrong once already — do not "fix" it back
  to a difference.)
- def_epa_diff = home_defensive_epa + away_offensive_epa  (same sum logic)
- pace_diff = home_pace_proxy - away_pace_proxy  (plain difference is fine here)
- rest_diff = home_rest_days - away_rest_days  (plain difference is fine here)
- qb_out_diff = home_qb_out - away_qb_out  (see QB availability below)
- qb_questionable_diff = home_qb_questionable - away_qb_questionable
- target: home_team_won

is_home was DROPPED from this version — it's now a constant (every row is
home-framed), so home-field advantage lives in the model's intercept instead.

Old per-team model/files (model.pkl, features.parquet, calibration_curve.png)
are kept for reference/comparison, untouched. Matchup version
(matchup_model.pkl, matchup_features.parquet, matchup_calibration_curve.png)
is what predict.py actually uses — this is the production path.

Validated results (original matchup model, before QB and window changes):
matchup model beats old per-team model on every metric
(log-loss 0.639 vs 0.669 vs 0.693 baseline; accuracy 62.1% vs 60.7%).
Confirmed via real sportsbook line comparison (Week 10 2025: IND/ATL and
CHI/NYG landed within ~1-5pts of devigged market odds; MIA/BUF moved from a
useless 50/50 to 33/67, much closer to the market's ~18/82).

## Trailing window (season-transition weighting + growing window)
Uses every REG game so far this season, topped up from the end of the prior
season to at least 8 games (MIN_SLOTS). It no longer drops games past 8.
Current/prior blend is an explicit lookup table (not a formula — deliberately
chosen for inspectability):
current_games_played -> current_weight:
0->0%, 1->10%, 2->20%, 3->35%, 4->50%, 5->65%, 6->80%, 7->90%, 8->95%, 9+->100%
These are per-game weights, normalized by their sum.
Within the current season, recent games count more: a game 12 games older than
the latest counts half as much (RECENCY_HALF_LIFE_GAMES).
Postseason games (season_type=="POST") are EXCLUDED from the trailing
window entirely — REG season only, both current- and prior-season slots.

Walk-forward log-loss, each season predicted from earlier seasons only
(2026 through Week 15):
- old last-8 window:            2019-24 0.6451 | 2025 0.6277 | 2026 0.6481
- growing, half-life 12 (used): 2019-24 0.6396 | 2025 0.6294 | 2026 0.6444
- growing, equal weights:       2019-24 0.6396 | 2025 0.6325 | 2026 0.6435
Slightly worse on 2025; adopted anyway as a deliberate choice, since recent
games best reflect a team's current state. The gain is small and late-season.

## QB availability
build_qb_status() in features.py, shared by training and prediction.
- Expected starter = most pass attempts over the team's previous 4 games.
  NEVER use the same week's attempts: a QB who is out has none, so the backup
  looks like the starter and qb_out is always 0 (this was a real bug).
- Out = "Out" on the injury report, or roster status RES. IR players drop off
  the injury report, so rosters are needed to catch them.
- Walk-forward 2019-2026 (Week 14) log-loss: 0.6426 with vs 0.6488 without;
  0.5884 vs 0.6443 in the 232 games with a QB out.
Gaps: every starter counts the same; benchings are not detected; after about
4 missed games the backup becomes the expected starter, so a QB returning from
IR gives no boost and the averages still include the backup's games.

## KNOWN LIMITATION (confirmed via real case study, not theoretical)
Week 1 predictions rely 100% on prior-season trailing data (0 current-season
games played yet) and CANNOT see offseason changes — players returning,
trades, coaching changes, etc. Concrete confirmed example: Week 1 2026
predicted KC as a 39% underdog to DEN, driven almost entirely by KC's
2025 trailing EPA collapsing to -7.05 in the last 8 games — which was
caused by Mahomes tearing his ACL/LCL in Week 15 2025. He's expected back
healthy for Week 1 2026, but the model has no way to know that. Similar
unexplained reversals vs. market lines also showed up for SEA/NE and
DAL/NYG in the same Week 1 2026 slate — likely same root cause (stale
end-of-season data not reflecting offseason reality). Treat early-season
(especially Week 1) predictions with real skepticism. The QB availability
feature does not fix this: it flags a QB who is out, not one who returns.
Mid-season predictions (5+ current games) should be more reliable.

## Data freshness gotcha (hit this once, will hit again)
`nfl.get_current_season()` lags behind the real calendar — it did NOT
return 2026 even after the 2026 season/schedule was live in nflverse's
data. Fixed: `_seasons()` in fetch_data.py now defaults to
`datetime.date.today().year` instead of relying on get_current_season(),
with a manual override param available.
Also: early in a new season, `load_team_stats()` 404s for the new season
(no games played yet, so no stats to serve) even though `load_schedules()`
already has the full schedule. Fixed: `_load_team_stats_available()`
catches this and retries with the newest season dropped, recursively.

## Data sources (confirmed)
- data/team_stats_weekly.parquet — one row per team-week. passing_epa,
  rushing_epa present; no combined offensive_epa/defensive_epa (derived).
  attempts/carries used for pace_proxy.
- data/schedules.parquet — one row per game. home_rest/away_rest (rest
  days, pre-computed), home_team/away_team, scores, historical betting
  lines (moneyline, spread) — useful for backtesting against real odds.
- data/player_stats_weekly.parquet — QB attempts, to find expected starters.
- data/injuries.parquet — weekly injury report (Out/Questionable/Doubtful).
- data/rosters_weekly.parquet — weekly QB roster status (RES = IR).

## Project structure
data/     - cached nflreadpy pulls (regenerate via fetch_data.py; NOT
            committed to git — data/*.parquet, *.pkl, *.png all gitignored)
src/fetch_data.py   - done, handles data-freshness edge cases above
src/features.py     - done — build_features() (per-team) +
                       build_matchup_features() (per-game, current prod path)
src/train.py        - done — trains both old and matchup models
src/evaluate.py     - done — log-loss, accuracy, calibration curve, both models
src/predict.py      - done — uses matchup_model.pkl by default
notebooks/          - unused so far

## Operational cadence
- WEEKLY (during season):
  rm data/{schedules,team_stats_weekly,player_stats_weekly,injuries,rosters_weekly}.parquet
  && python src/fetch_data.py, then python src/predict.py --season X --week N
  (all five files: a stale injury report means missed QB injuries)
- YEARLY (offseason, before next season starts): same refresh, then also
  rerun features.py -> train.py -> evaluate.py to retrain on the new window
- Retraining does NOT need to happen weekly — coefficients are stable;
  only the input data needs refreshing week to week.

## Known open questions / future additions (not needed for v1, prioritized)
1. RETURNING QBs + OPPONENT-ADJUSTED EPA — a QB back from IR gets no boost
   (see QB availability gaps), and trailing EPA ignores opponent strength.
2. Postseason game weighting: currently excluded entirely. Revisit AFTER
   opponent-adjusted EPA exists (needed to fairly compare playoff EPA,
   which faces tougher-than-average opponents, against regular-season EPA).
3. REMINDER: roster-continuity check (via load_rosters()/load_trades()) to
   adjust season-transition weighting — if a team retained key pieces,
   weight prior-season data higher during early-season blend; discount it
   if they lost major pieces (trades, free agency, coaching change).
4. Recency-weighted training (sample_weight in .fit()) or z-scoring EPA
   within-season, to handle league-wide era drift over the 10-season
   window — test both against held-out log-loss, don't assume either helps.
5. Real pace via load_pbp() instead of the attempts+carries proxy, if the
   proxy underperforms.
6. Spread prediction (separate regression on margin) vs. current win-prob-only.
7. --refresh flag on fetch_data.py so weekly data refresh doesn't require
   manually rm-ing cache files each time.
8. Eventually: localhost/web UI for viewing predictions, once model is
   validated further.

## Status
Matchup-aware model with QB availability and the growing window is in
production use via predict.py. The sportsbook is still more accurate overall,
so large disagreements with the market usually mean the model is missing
something. Next priority: returning QBs and opponent-adjusted EPA.
