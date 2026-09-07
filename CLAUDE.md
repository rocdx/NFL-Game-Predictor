# NFL Weekly Game Predictor

## Goal
Predict win probability for each NFL matchup, week by week, to compare
against sportsbook moneyline odds. Output is a calibrated probability
(e.g. "Team A: 63%"), not just a win/loss pick. Output format: terminal
only for now — no web UI/localhost until the model is validated.

## Stack
- nflreadpy for data (weekly NFLverse stats + schedules) — returns polars,
  converted to pandas via .to_pandas() since the rest of the stack expects pandas
- pandas for feature engineering
- scikit-learn (LogisticRegression) for modeling
- seaborn for exploration/diagnostics

## Critical constraints (do not violate)
- NO DATA LEAKAGE: any feature for a given game must only use data
  from strictly before that game (shift before rolling). Never include
  the current game's own stats as a feature. Once a game finishes, its
  stats become valid history for predicting future games only.
- Train/test splits must be TIME-BASED, not random (e.g. train on
  seasons 1-9, test on season 10, or walk-forward by week). Never use
  sklearn's default shuffled train_test_split for evaluation.
- Primary eval metrics: log-loss and a calibration curve (not just
  accuracy). Baseline to beat: log-loss ~0.693 (always predicting 50/50).
- No team-identity features (no team name/ID as input). Model should
  reason purely from numeric form (EPA, pace, rest), not "which team."

## Data sources (confirmed)
- `data/team_stats_weekly.parquet` — one row per team-week. Has
  passing_epa, rushing_epa (no combined offensive_epa, no defensive_epa —
  must derive), attempts/carries (pace proxy source). No dates, no rest days.
- `data/schedules.parquet` — one row per game. Has home_rest/away_rest
  (rest days, already computed — no need to derive from dates), home_team/
  away_team, scores, and historical betting lines (moneyline, spread) —
  useful later for backtesting against real sportsbook odds.

## Current features (v1) — src/features.py
- `offensive_epa`: passing_epa + rushing_epa, trailing window (see
  season-transition weighting below)
- `defensive_epa`: same trailing logic, computed from opponent's
  offensive_epa (i.e. EPA allowed) — derived via join on game_id/opponent
- `pace_proxy`: trailing window of (attempts + carries) per game
- `rest_days`: from schedule's home_rest/away_rest, matched per team
- `is_home`: 1 if home team, 0 otherwise
- `won`: target variable

## Season-transition weighting (important design decision)
Rolling features use an 8-game trailing window, but weight current-season
vs. previous-season games using an explicit lookup table (not a hard reset,
not unweighted cross-season carryover — both were tried and rejected):

current_games_played -> current_weight:
0 -> 0%, 1 -> 10%, 2 -> 20%, 3 -> 35%, 4 -> 50%, 5 -> 65%, 6 -> 80%,
7 -> 90%, 8 -> 95%, 9+ -> 100%

prior_weight = 1 - current_weight. Fill up to 8 slots preferring
current-season games (most recent first) at current_weight; fill
remaining slots with most recent previous-season games at prior_weight.
Defined as a named constant/dict near the top of features.py — do not
silently change this back to a simple rolling average or hard reset.
A `current_games_played` column is included in output for inspection.

Postseason games (season_type == "POST") are EXCLUDED from the trailing
window entirely, both current- and prior-season slots — REG games only.

## Known open questions / future additions (not needed for v1)
- Recency-weighted training via `sample_weight` in `.fit()`, or z-scoring
  EPA within each season to normalize for league-wide era drift — test
  both against held-out log-loss, don't assume either helps.
- Opponent-adjusted EPA, injuries/QB status as additional features.
- REMINDER: build a roster-continuity check (e.g. via nflreadpy's
  load_rosters()/load_trades()) to adjust the season-transition weighting
  above — if a team retained its key pieces, prior-season data should be
  weighted higher during the early-season blend; if they lost major
  pieces (trades, free agency, coaching change), discount it further.
- Real pace (via load_pbp()) instead of the attempts+carries proxy, if the
  proxy underperforms.
- Spread prediction (separate regression on margin) vs. current win-prob-only.
- Eventually: localhost/web UI for viewing predictions, once model is validated.
- Postseason game weighting: currently excluded from trailing window
  entirely (regular season only). Once baseline is validated, revisit —
  playoff EPA is real signal but reflects tougher-than-average opponents,
  so it needs a discount factor to be usable fairly. Best sequenced AFTER
  opponent-adjusted EPA is built, since that's what would let playoff EPA
  be fairly compared against regular-season EPA rather than using an
  arbitrary guessed discount number.

## Project structure
data/     - cached nflreadpy pulls (avoid re-fetching every run)
src/fetch_data.py   - nflreadpy calls (done)
src/features.py     - rolling EPA, pace, rest days, home/away (in progress)
src/train.py        - logistic regression + time-based split (not started)
src/evaluate.py     - log-loss, accuracy, calibration curve (not started)
notebooks/          - seaborn exploration/sanity checks (unused so far)

## Status
Building v1 baseline (5 features above). features.py rolling logic
verified leakage-free by manual spot-check (Week 6 2023 KC matched hand
calculation before season-transition weighting was added — recheck after
weighting change). Add future features one at a time after baseline works,
re-checking log-loss/calibration after each.