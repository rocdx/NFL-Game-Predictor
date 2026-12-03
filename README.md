# NFL Game Win-Probability Predictor

A logistic regression model that predicts the home team's win probability for every NFL game, week by week, built to compare against sportsbook moneyline odds.

The model outputs calibrated probabilities (for example, "KC 63%") rather than just picking a winner, because a probability is what you need to compare against a betting line.

## Results

Evaluated on a held-out season with a time-based split (trained on earlier seasons, tested on the most recent one).

| Metric | Model | Baseline (always 50/50) |
|---|---|---|
| Accuracy | 62.6% | 50% |
| Log loss | 0.639 | 0.693 |

![Calibration curve](data/matchup_calibration_curve.png)

The calibration curve checks whether the probabilities mean what they say, so games the model calls 70% should be won about 70% of the time.

## How it works

**Data.** 10 seasons of weekly team stats and schedules from [nflverse](https://github.com/nflverse) via `nflreadpy`.

**Features.** Each game is one row, built from the difference between the two teams:

- `off_epa_diff` and `def_epa_diff`, offensive and defensive EPA (expected points added) matchups
- `pace_diff`, plays per game as a pace proxy
- `rest_diff`, days of rest

No team names or IDs are used. The model reasons only from how teams have been playing.

**No data leakage.** Every feature for a game is built only from games played strictly before it. Train and test sets are split by season, never shuffled randomly.

**Early-season weighting.** Rolling features use an 8-game trailing window. Early in a season there isn't enough current data, so the window blends in last season's games and shifts weight to the current season as games are played (10% current after 1 game, 50% after 4, 100% after 9). Postseason games are excluded.

## Project structure

```
src/
  fetch_data.py   pull and cache team stats and schedules
  features.py     leakage-safe rolling features and matchup diffs
  train.py        logistic regression with a time-based split
  evaluate.py     accuracy, log loss, and calibration curve
  predict.py      win probabilities for a given week
data/             cached data, trained models, calibration plots
```

## Running it

```bash
pip install -r requirements.txt
cd src
python fetch_data.py
python features.py
python train.py
python evaluate.py
python predict.py --season 2026 --week 1
```

## Next steps

- Injury and QB status features
- Roster continuity, so last season's data counts more for teams that kept their key players
- Opponent-adjusted EPA
- A full-season backtest against closing sportsbook lines
