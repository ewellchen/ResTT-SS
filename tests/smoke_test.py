# -*- coding: utf-8 -*-
"""Lightweight smoke tests for the ResTT project."""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import os
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from restt.data import DebutanizerDataset  # noqa: E402
from restt.importance import ResTTNodeImportance  # noqa: E402
from restt.layers import ResTT  # noqa: E402
from restt.training import dry_run  # noqa: E402


def test_dataset_and_model_forward():
    dataset = DebutanizerDataset(
        os.path.join(ROOT, "data", "debutanizer", "Debutanizer_Data.txt"),
        label="Train",
        seq_length=20,
        feature_dim=7,
    )
    features, target = dataset[0]
    assert tuple(features.shape) == (80, 7)
    assert target.ndim == 0

    model = ResTT(length=7, in_bond=80, hidden_bond=120, output_dim=1)
    output = model(features.unsqueeze(0)).squeeze()
    assert output.ndim == 0


def test_node_importance_shapes():
    model = ResTT(length=7, in_bond=80, hidden_bond=120, output_dim=1)
    analyzer = ResTTNodeImportance(model, device=torch.device("cpu"))
    _, energy_importance = analyzer.compute_node_energy()
    _, entropy_importance = analyzer.compute_node_entropy()
    assert energy_importance.shape == (7,)
    assert entropy_importance.shape == (7,)


def test_training_dry_run():
    args = argparse.Namespace(
        data_path=os.path.join(ROOT, "data", "debutanizer", "Debutanizer_Data.txt"),
        batch_size=8,
        test_batch_size=8,
        seq_length=20,
        feature_dim=7,
        hidden_bond=120,
    )
    dry_run(args, torch.device("cpu"))


if __name__ == "__main__":
    test_dataset_and_model_forward()
    test_node_importance_shapes()
    test_training_dry_run()
    print("smoke tests ok")
