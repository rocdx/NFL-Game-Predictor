"""Evaluate the trained win-probability model: log-loss, accuracy, calibration.

Evaluates the matchup-aware model (matchup_model.pkl) by default. The old
per-team model's saved outputs (model.pkl, calibration_curve.png, and the
0.6689 log-loss / 0.6070 accuracy reported previously) are left untouched
on disk for side-by-side comparison — this script now writes to
matchup_calibration_curve.png instead of overwriting the old plot.
"""

import math
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import accuracy_score, log_loss

from train import (
    MATCHUP_FEATURE_COLS,
    MATCHUP_MODEL_PATH,
    MATCHUP_TARGET_COL,
    load_matchup_training_table,
    time_based_split,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CALIBRATION_PLOT_PATH = DATA_DIR / "calibration_curve.png"  # old per-team model's plot (untouched)
MATCHUP_CALIBRATION_PLOT_PATH = DATA_DIR / "matchup_calibration_curve.png"

N_BINS = 10
BASELINE_LOGLOSS = math.log(2)  # always predicting 0.5


def build_calibration_table(y_true: pd.Series, y_prob, n_bins: int = N_BINS) -> pd.DataFrame:
    """Bucket predicted probabilities into equal-width bins and compare to actual win rate."""
    bin_edges = [i / n_bins for i in range(n_bins + 1)]
    bins = pd.cut(y_prob, bins=bin_edges, include_lowest=True)

    table = pd.DataFrame({"bin": bins, "predicted": y_prob, "actual": y_true.to_numpy()})
    summary = (
        table.groupby("bin", observed=True)
        .agg(n_games=("actual", "size"), predicted_avg=("predicted", "mean"), actual_win_rate=("actual", "mean"))
        .reset_index()
    )
    summary["bin_range"] = summary["bin"].astype(str)
    return summary[["bin_range", "n_games", "predicted_avg", "actual_win_rate"]]


def plot_calibration_curve(
    y_true: pd.Series, y_prob, output_path: Path, title: str = "Calibration curve", n_bins: int = N_BINS
) -> None:
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="uniform")

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    sns.lineplot(x=prob_pred, y=prob_true, marker="o", ax=ax, label="Model")

    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Actual win rate")
    ax.set_title(title)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_path)
    print(f"Saved calibration plot to {output_path}")


def evaluate() -> None:
    model = joblib.load(MATCHUP_MODEL_PATH)
    matchup_features = load_matchup_training_table()
    _, test_df = time_based_split(matchup_features)

    X_test = test_df[MATCHUP_FEATURE_COLS]
    y_test = test_df[MATCHUP_TARGET_COL]

    y_pred_proba = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    logloss = log_loss(y_test, y_pred_proba, labels=[0, 1])

    print("\nEvaluation metrics (matchup model):")
    print(f"  Accuracy:         {accuracy:.4f}")
    print(f"  Log-loss:         {logloss:.4f}")
    print(f"  Baseline log-loss: {BASELINE_LOGLOSS:.4f} (always predicting 0.5)")

    calibration_table = build_calibration_table(y_test, y_pred_proba)
    print("\nCalibration table:")
    print(calibration_table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    plot_calibration_curve(
        y_test, y_pred_proba, MATCHUP_CALIBRATION_PLOT_PATH, title="Calibration curve (matchup model)"
    )


if __name__ == "__main__":
    evaluate()
