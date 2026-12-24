# NFL Game Win-Probability Predictor

A logistic regression model that predicts the home team's win probability for every NFL game, week by week, built to compare against sportsbook moneyline odds.

The model outputs calibrated probabilities (for example, "KC 63%") rather than just picking a winner, because a probability is what you need to compare against a betting line.

## Results

Trained on the 2017-2025 seasons and tested on 2026 through Week 15 (224 games), which the model never saw in training.

| Metric | Model | Baseline (always 50/50) |
|---|---|---|
| Accuracy | 62.9% | 50% |
| Log loss | 0.644 | 0.693 |

![Calibration curve](data/matchup_calibration_curve.png)

The calibration curve checks whether the probabilities mean what they say, so games the model calls 70% should be won about 70% of the time.

## How it works

**Data.** 10 seasons of weekly team stats, schedules, QB stats, injury reports and rosters from [nflverse](https://github.com/nflverse) via `nflreadpy`.

**Features.** Each game is one row, built by comparing the two teams:

- `off_epa_diff` and `def_epa_diff`, offensive and defensive EPA (expected points added) matchups
- `pace_diff`, plays per game as a pace proxy
- `rest_diff`, days of rest
- `qb_out_diff` and `qb_questionable_diff`, whether each team's expected starting QB is out or questionable

No team names or IDs are used. The model reasons only from how teams have been playing.

**No data leakage.** Every feature for a game is built only from games played strictly before it. Train and test sets are split by season, never shuffled randomly.

**QB availability.** A team's expected starter is the QB with the most pass attempts over its previous 4 games. He counts as out if the injury report says so or he is on injured reserve. The model doesn't yet account for how good the QB is, or for a starter returning after a long absence.

**Growing window.** Team averages use every regular-season game played so far this season, with recent games counting more (a game 12 games older than the latest counts half as much). Early on there isn't enough current data, so last season's final games fill the window up to 8 games. Each current-season game's weight rises as the season goes on, and by the ninth game last season no longer counts. Postseason games are excluded.

## Project structure

```
src/
  fetch_data.py   pull and cache stats, schedules, injuries and rosters
  features.py     leakage-safe rolling features, QB status and matchup diffs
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
python predict.py --season 2026 --week 16
```

Downloaded data is cached. Before predicting a new week, delete the cached files so stats and injury reports are current. From the project root:

```bash
rm data/{schedules,team_stats_weekly,player_stats_weekly,injuries,rosters_weekly}.parquet
python src/fetch_data.py
```

## Next steps

- Credit for a starting QB returning from injury
- Roster continuity, so last season's data counts more for teams that kept their key players
- Opponent-adjusted EPA
- A full-season backtest against closing sportsbook lines
