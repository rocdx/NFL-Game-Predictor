# NFL Weekly Game Predictor

## Goal
Predict win probability for each NFL matchup, week by week, to compare
against sportsbook moneyline odds. Output is a calibrated probability
(e.g. "Team A: 63%"), not just a win/loss pick.

## Stack
- nflreadpy for data (weekly NFLverse stats)
- pandas for feature engineering
- scikit-learn (LogisticRegression) for modeling
- seaborn for exploration/diagnostics

## Critical constraints (do not violate)
- NO DATA LEAKAGE: any feature for a given game must only use data
  from strictly before that game (rolling/trailing windows ending at
  week N-1). Never include the current game's own stats as a feature.
  Once a game finishes, its stats become valid history for predicting
  future games only.
- Train/test splits must be TIME-BASED, not random (e.g. train on
  seasons 1-9, test on season 10, or walk-forward by week). Never use
  sklearn's default shuffled train_test_split for evaluation — random
  shuffling leaks future information into training.
- Primary eval metrics: log-loss and a calibration curve (not just
  accuracy). Goal is well-calibrated probabilities, not just correct
  picks. Baseline to beat: log-loss ~0.693 (always predicting 50/50).
- No team-identity features (no team name/ID as input). Model should
  reason purely from numeric form (EPA, pace, rest), not "which team."

## Current features (v1)
- Offensive EPA (trailing average)
- Defensive EPA (trailing average)
- Pace
- Rest days
- Home field advantage (flag)

## Known open question — era/league drift
League-wide averages shift over a 10-season window (rule changes,
offensive trends). Two candidate fixes to test later, compared against
each other via held-out log-loss, not assumed:
1. Recency-weighted training via `sample_weight` in `.fit()`
   (e.g. weight = decay_rate ** seasons_ago)
2. Z-score EPA within each season (subtract that season's league
   average) before combining seasons, to normalize for era.

## Project structure
data/     - cached nflreadpy pulls (avoid re-fetching every run)
src/fetch_data.py   - nflreadpy calls
src/features.py     - rolling EPA, pace, rest days, home/away
src/train.py        - logistic regression + time-based split
src/evaluate.py     - log-loss, accuracy, calibration curve
notebooks/          - seaborn exploration/sanity checks

## Status
Building v1 baseline (5 features above). Add future features one at a
time, re-checking log-loss/calibration after each, in this rough order:
opponent-adjusted EPA, recency weighting or era normalization,
injuries/QB status.