# -*- coding: utf-8 -*-
"""Data loading, feature encoding, and metric helpers for ResTT experiments."""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import Dataset


@dataclass
class RegressionMetrics:
    """Regression metrics collected during evaluation."""

    mse: float
    rmse: float
    mae: float
    r2: float
    loss: float


def read_debutanizer_data(data_path):
    """Read the whitespace-separated Debutanizer data file."""

    return pd.read_csv(data_path, sep=r"\s+").values


def make_sliding_windows(data, seq_length=20, feature_dim=7, target_col=7):
    """Build sequence windows and aligned targets from tabular process data."""

    x_temp = data[:, :feature_dim]
    y_temp = data[:, target_col]

    x_windows = []
    y_windows = []
    for i in range(x_temp.shape[0] - seq_length + 1):
        x_windows.append(x_temp[i:i + seq_length, :])
        y_windows.append(y_temp[i + seq_length - 1:i + seq_length])

    x_windows = np.stack(x_windows, axis=1).transpose(1, 0, 2)
    y_windows = np.stack(y_windows, axis=1).squeeze()
    return x_windows, y_windows


def split_windows(x_windows, y_windows, train_size, label="Train"):
    """Return train or test windows using the original project split behavior."""

    if label == "Train":
        return x_windows[:train_size, :], y_windows[:train_size]
    if label == "Test":
        return x_windows[train_size:, :], y_windows[train_size:]
    raise ValueError("label must be 'Train' or 'Test'")


def load_data(data_path, label="Train", seq_length=20, train_ratio=0.8,
              feature_dim=7, target_col=7):
    """Load Debutanizer windows for a given split.

    The split uses ``int(raw_rows * train_ratio)`` to preserve the historical
    behavior of ``main.py``.
    """

    data = read_debutanizer_data(data_path)
    train_size = int(data.shape[0] * train_ratio)
    x_windows, y_windows = make_sliding_windows(
        data,
        seq_length=seq_length,
        feature_dim=feature_dim,
        target_col=target_col,
    )
    return split_windows(x_windows, y_windows, train_size, label=label)


def trig_feature_map(features):
    """Apply the trigonometric feature map used by the original ResTT script."""

    expanded = np.expand_dims(features, axis=1)
    encoded = np.concatenate(
        [
            np.cos(np.pi / 2 * expanded),
            np.sin(np.pi / 2 * expanded),
            np.cos(np.pi * expanded),
            np.sin(np.pi * expanded),
        ],
        axis=1,
    )
    return np.reshape(encoded, [encoded.shape[0], encoded.shape[1] * encoded.shape[2], encoded.shape[3]])


class DebutanizerDataset(Dataset):
    """Torch dataset for encoded Debutanizer sequence windows."""

    def __init__(self, data_path, label="Train", seq_length=20, transform=None,
                 train_ratio=0.8, feature_dim=7, target_col=7):
        features, labels = load_data(
            data_path,
            label=label,
            seq_length=seq_length,
            train_ratio=train_ratio,
            feature_dim=feature_dim,
            target_col=target_col,
        )
        self.train_set = trig_feature_map(features)
        self.train_labels = labels
        self.transform = transform

    def __getitem__(self, index):
        features, target = self.train_set[index], self.train_labels[index]
        if self.transform is not None:
            features = self.transform(features)
        return (
            torch.tensor(features, dtype=torch.float32),
            torch.tensor(target, dtype=torch.float32),
        )

    def __len__(self):
        return len(self.train_set)


def compute_regression_metrics(target, output, loss=0.0):
    """Compute standard regression metrics from NumPy-compatible arrays."""

    output_np = np.asarray(output).squeeze()
    target_np = np.asarray(target).squeeze()
    mse = mean_squared_error(target_np, output_np)
    return RegressionMetrics(
        mse=float(mse),
        rmse=float(np.sqrt(mse)),
        mae=float(mean_absolute_error(target_np, output_np)),
        r2=float(r2_score(target_np, output_np)),
        loss=float(loss),
    )
