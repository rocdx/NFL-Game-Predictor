"""Evaluate the trained win-probability model: log-loss, accuracy, calibration."""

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

from train import FEATURE_COLS, MODEL_PATH, TARGET_COL, load_training_table, time_based_split

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CALIBRATION_PLOT_PATH = DATA_DIR / "calibration_curve.png"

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


def plot_calibration_curve(y_true: pd.Series, y_prob, n_bins: int = N_BINS) -> None:
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="uniform")

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    sns.lineplot(x=prob_pred, y=prob_true, marker="o", ax=ax, label="Model")

    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Actual win rate")
    ax.set_title("Calibration curve")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend()

    fig.tight_layout()
    fig.savefig(CALIBRATION_PLOT_PATH)
    print(f"Saved calibration plot to {CALIBRATION_PLOT_PATH}")


def evaluate() -> None:
    model = joblib.load(MODEL_PATH)
    features = load_training_table()
    _, test_df = time_based_split(features)

    X_test = test_df[FEATURE_COLS]
    y_test = test_df[TARGET_COL]

    y_pred_proba = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    logloss = log_loss(y_test, y_pred_proba, labels=[0, 1])

    print("\nEvaluation metrics:")
    print(f"  Accuracy:         {accuracy:.4f}")
    print(f"  Log-loss:         {logloss:.4f}")
    print(f"  Baseline log-loss: {BASELINE_LOGLOSS:.4f} (always predicting 0.5)")

    calibration_table = build_calibration_table(y_test, y_pred_proba)
    print("\nCalibration table:")
    print(calibration_table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    plot_calibration_curve(y_test, y_pred_proba)


if __name__ == "__main__":
    evaluate()
