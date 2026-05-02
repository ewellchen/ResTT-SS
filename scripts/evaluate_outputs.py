# -*- coding: utf-8 -*-
"""Evaluate saved prediction files for all available models."""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


OUTPUT_DIR = Path("outputs")


def _as_1d(values):
    return np.asarray(values).reshape(-1)


def _metrics(y_true, y_pred):
    y_true = _as_1d(y_true)
    y_pred = _as_1d(y_pred)
    if y_true.shape[0] != y_pred.shape[0]:
        raise ValueError(
            "Length mismatch: y_true has %d values, y_pred has %d"
            % (y_true.shape[0], y_pred.shape[0])
        )
    mse = mean_squared_error(y_true, y_pred)
    return {
        "samples": y_true.shape[0],
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mae": mean_absolute_error(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
    }


def _load_pair_csv(path):
    data = np.loadtxt(path, delimiter=",")
    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError("%s must contain at least two columns" % path)
    return data[:, 0], data[:, 1]


def _tail_align(y_true, y_pred, samples):
    """Use the last common time steps for fair cross-model comparison."""

    y_true = _as_1d(y_true)
    y_pred = _as_1d(y_pred)
    return y_true[-samples:], y_pred[-samples:]


def load_model_outputs(output_dir=OUTPUT_DIR):
    """Load native saved predictions and their matching targets."""

    output_dir = Path(output_dir)
    true = np.load(output_dir / "true.npy")

    return [
        ("ResTT", true[19:], np.load(output_dir / "RTT.npy")),
        ("LSTM", true, np.load(output_dir / "lstm.npy")),
        ("SLSTM", *_load_pair_csv(output_dir / "SLSTM_DC.csv")),
        ("VA-LSTM", true, np.load(output_dir / "VAlstm.npy")),
        ("STA-LSTM", true, np.load(output_dir / "STAlstm.npy")),
    ]


def evaluate_outputs(output_dir=OUTPUT_DIR, common_samples=None):
    """Compute metrics on a shared tail segment for all available models."""

    output_dir = Path(output_dir)
    model_specs = load_model_outputs(output_dir)
    best_epochs = {}
    best_path = output_dir / "best_epochs.csv"
    if best_path.exists():
        best_frame = pd.read_csv(best_path)
        best_epochs = best_frame.drop_duplicates("model", keep="last").set_index("model")["best_epoch"].to_dict()

    if common_samples is None:
        common_samples = min(
            min(_as_1d(y_true).shape[0], _as_1d(y_pred).shape[0])
            for _, y_true, y_pred in model_specs
        )

    rows = []
    for model_name, y_true, y_pred in model_specs:
        native_samples = min(_as_1d(y_true).shape[0], _as_1d(y_pred).shape[0])
        y_true, y_pred = _tail_align(y_true, y_pred, common_samples)
        row = {"model": model_name}
        row.update(_metrics(y_true, y_pred))
        row["native_samples"] = native_samples
        row["best_epoch"] = best_epochs.get(model_name, np.nan)
        rows.append(row)

    results = pd.DataFrame(rows)
    results = results[["model", "samples", "native_samples", "best_epoch", "mse", "rmse", "mae", "r2"]]
    return results


def main():
    results = evaluate_outputs()
    output_path = OUTPUT_DIR / "model_results.csv"
    results.to_csv(output_path, index=False)
    print(results.to_string(index=False))
    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()
