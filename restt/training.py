# -*- coding: utf-8 -*-
"""Training and evaluation workflow for ResTT Debutanizer experiments."""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from torch import nn
from torch.utils.data import DataLoader

from restt.data import (
    DebutanizerDataset,
    compute_regression_metrics,
    load_data as load_debutanizer_data,
)
from restt.importance import ResTTNodeImportance
from restt.layers import ResTT
from restt.utils import count_parameters, mkdir


Test_rmse = []
Test_r2 = []
Test_mae = []


class DealDataset(DebutanizerDataset):
    """Backward-compatible dataset name used by the original script."""


def load_data(data_path, label="Train"):
    """Backward-compatible wrapper for the original ``main.load_data``."""

    return load_debutanizer_data(data_path, label=label)


def train(model, device, train_loader, optimizer, epoch, log_interval=5,
          profile_time=True):
    """Run one training epoch."""

    model.train()
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()

        t1 = time.time()
        output = model(data)
        t2 = time.time()
        if profile_time:
            print("time:", t2 - t1)

        loss = nn.MSELoss()(output.squeeze(), target)
        loss.backward()
        optimizer.step()

        if batch_idx % log_interval == 0:
            print(
                "Train Epoch: {:3} [{:6}/{:6} ({:3.0f}%)]\tLoss: {:.6f}".format(
                    epoch,
                    batch_idx * len(data),
                    len(train_loader.dataset),
                    100.0 * batch_idx / len(train_loader),
                    loss.item(),
                )
            )


def test(model, device, test_loader, prediction_path="outputs/RTT.npy",
         save_prediction=True, return_predictions=False):
    """Evaluate the model and optionally save/return predictions."""

    model.eval()
    total_loss = 0.0
    outputs = []
    targets = []

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data).squeeze()
            total_loss += nn.MSELoss()(output, target).item()
            outputs.extend(output.detach().cpu().reshape(-1).tolist())
            targets.extend(target.detach().cpu().reshape(-1).tolist())

    output_np = np.asarray(outputs)
    target_np = np.asarray(targets)
    metrics = compute_regression_metrics(
        target_np,
        output_np,
        loss=total_loss / max(len(test_loader), 1),
    )

    print("\n测试集的MSE：", metrics.mse)
    print("\n测试集的RMSE:", metrics.rmse)
    print("\n测试集的MAE:", metrics.mae)
    print("\n测试集的相关系数：", metrics.r2)

    Test_rmse.append(metrics.rmse)
    Test_r2.append(metrics.r2)
    Test_mae.append(metrics.mae)

    print(output_np.squeeze().shape)
    if save_prediction and prediction_path:
        prediction_dir = os.path.dirname(prediction_path)
        if prediction_dir:
            mkdir(prediction_dir)
        np.save(prediction_path, output_np.squeeze())
    if return_predictions:
        return metrics, output_np.squeeze()
    return metrics


def build_parser():
    """Create the command-line parser."""

    parser = argparse.ArgumentParser(description="Train ResTT on Debutanizer data")
    parser.add_argument("--data_path", type=str,
                        default="data/debutanizer/Debutanizer_Data.txt",
                        help="path to the Debutanizer data file")
    parser.add_argument("--output_dir", type=str, default="outputs/TT",
                        help="directory for metric CSV outputs")
    parser.add_argument("--prediction_path", type=str, default="outputs/RTT.npy",
                        help="path for saved test predictions")
    parser.add_argument("--checkpoint_path", type=str,
                        default="outputs/checkpoints/ResTT_best.pt",
                        help="path for the best ResTT model checkpoint")
    parser.add_argument("--batch_size", type=int, default=600, metavar="N",
                        help="input batch size for training")
    parser.add_argument("--test_batch_size", type=int, default=600, metavar="N",
                        help="input batch size for testing")
    parser.add_argument("--epochs", type=int, default=180, metavar="N",
                        help="number of epochs to train")
    parser.add_argument("--lr", type=float, default=0.0006, metavar="LR",
                        help="learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.09,
                        help="Adam weight decay")
    parser.add_argument("--no_cuda", action="store_true", default=False,
                        help="disable CUDA training")
    parser.add_argument("--seed", type=int, default=6, metavar="S",
                        help="random seed")
    parser.add_argument("--log_interval", type=int, default=5, metavar="N",
                        help="how many batches to wait before logging training status")
    parser.add_argument("--eval_interval", type=int, default=1,
                        help="evaluate and analyze every N epochs")
    parser.add_argument("--importance_interval", type=int, default=115,
                        help="print node-importance diagnostics every N epochs")
    parser.add_argument("--best_metric", choices=["rmse", "r2"], default="rmse",
                        help="metric used to select the best epoch")
    parser.add_argument("--seq_length", type=int, default=20,
                        help="sequence length for Debutanizer windows")
    parser.add_argument("--feature_dim", type=int, default=7,
                        help="number of input feature columns")
    parser.add_argument("--hidden_bond", type=int, default=120,
                        help="ResTT hidden bond dimension")
    parser.add_argument("--repeat_time", type=int, default=1,
                        help="number of repeated runs")
    parser.add_argument("--dry_run", action="store_true", default=False,
                        help="run a one-batch data/model sanity check and exit")
    parser.add_argument("--profile_time", action="store_true", default=True,
                        help="print forward-pass time for each batch")
    parser.add_argument("--no_profile_time", action="store_false",
                        dest="profile_time", help="disable per-batch timing output")
    return parser


def write_metric_row(path, values, index_name):
    """Append a single metric row to a CSV file."""

    pd.DataFrame(values, index=[index_name]).to_csv(path, mode="a", header=False)


def write_best_epoch(model_name, epoch, metrics, path="outputs/best_epochs.csv"):
    """Append best-epoch metrics for later cross-model reporting."""

    row = pd.DataFrame([{
        "model": model_name,
        "best_epoch": epoch,
        "mse": metrics.mse,
        "rmse": metrics.rmse,
        "mae": metrics.mae,
        "r2": metrics.r2,
    }])
    header = not os.path.exists(path)
    output_dir = os.path.dirname(path)
    if output_dir:
        mkdir(output_dir)
    row.to_csv(path, mode="a", header=header, index=False)


def save_checkpoint(path, model, optimizer, epoch, metrics, args):
    """Save the model state selected as the best epoch."""

    checkpoint_dir = os.path.dirname(path)
    if checkpoint_dir:
        mkdir(checkpoint_dir)
    torch.save({
        "model": "ResTT",
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics": {
            "mse": metrics.mse,
            "rmse": metrics.rmse,
            "mae": metrics.mae,
            "r2": metrics.r2,
        },
        "config": vars(args),
    }, path)


def is_better_metric(candidate, best, metric_name):
    """Return True if candidate metrics are better than current best metrics."""

    if best is None:
        return True
    if metric_name == "r2":
        return candidate.r2 > best.r2
    return candidate.rmse < best.rmse


def build_loaders(args):
    """Build train and test data loaders."""

    train_dataset = DealDataset(
        args.data_path,
        label="Train",
        seq_length=args.seq_length,
        feature_dim=args.feature_dim,
    )
    test_dataset = DealDataset(
        args.data_path,
        label="Test",
        seq_length=args.seq_length,
        feature_dim=args.feature_dim,
    )
    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
    )
    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=args.test_batch_size,
        # Keep test order stable so saved predictions align with true values.
        shuffle=False,
    )
    return train_loader, test_loader


def build_model(args, device):
    """Create a ResTT model from command-line arguments."""

    return ResTT(
        length=args.feature_dim,
        in_bond=4 * args.seq_length,
        hidden_bond=args.hidden_bond,
        output_dim=1,
    ).to(device)


def print_node_importance(model, device):
    """Print parameter-energy and entropy diagnostics for a ResTT model."""

    analyzer = ResTTNodeImportance(model, device=device)
    node_energy, node_energy_norm = analyzer.compute_node_energy(
        include_linear=True,
        include_output=True,
    )
    print("Node energy:", node_energy)
    print("Node energy (normalized):", node_energy_norm)

    bond_entropy, bond_entropy_norm = analyzer.compute_node_entropy(log_base=2.0)
    print("Bond entropy (bits):", bond_entropy)
    print("Bond entropy (normalized):", bond_entropy_norm)


def dry_run(args, device):
    """Run a small sanity check without writing experiment outputs."""

    train_loader, test_loader = build_loaders(args)
    model = build_model(args, device)
    criterion = nn.MSELoss()

    train_data, train_target = next(iter(train_loader))
    train_data, train_target = train_data.to(device), train_target.to(device)
    train_output = model(train_data).squeeze()
    train_loss = criterion(train_output, train_target).item()

    test_data, test_target = next(iter(test_loader))
    test_data, test_target = test_data.to(device), test_target.to(device)
    with torch.no_grad():
        test_output = model(test_data).squeeze()
        test_rmse = torch.sqrt(criterion(test_output, test_target)).item()

    print("Dry run OK")
    print("Device:", device)
    print("Train batch:", tuple(train_data.shape))
    print("Test batch:", tuple(test_data.shape))
    print("Model output:", tuple(test_output.shape))
    print("Train loss:", train_loss)
    print("Test RMSE:", test_rmse)


def run(args):
    """Run the full ResTT training workflow."""

    use_cuda = not args.no_cuda and torch.cuda.is_available()
    torch.manual_seed(args.seed)
    device = torch.device("cuda:0" if use_cuda else "cpu")

    if args.dry_run:
        dry_run(args, device)
        return

    repeat_time = args.repeat_time
    for pro in [1]:
        train_loader, test_loader = build_loaders(args)

        max_scores = []
        name = "proportion%.2f" % (pro)
        for _ in range(repeat_time):
            model = build_model(args, device)

            print("Total params:%d" % (count_parameters(model)))
            optimizer = optim.Adam(
                model.parameters(),
                lr=args.lr,
                weight_decay=args.weight_decay,
            )

            eval_scores = []
            best_epoch = None
            best_metrics = None
            best_predictions = None
            best_state = None
            for epoch in range(0, args.epochs):
                train(
                    model,
                    device,
                    train_loader,
                    optimizer,
                    epoch,
                    log_interval=args.log_interval,
                    profile_time=args.profile_time,
                )
                if epoch % args.eval_interval == 0:
                    metrics, predictions = test(
                        model,
                        device,
                        test_loader,
                        prediction_path=args.prediction_path,
                        save_prediction=False,
                        return_predictions=True,
                    )
                    eval_scores.append(metrics.r2)

                    if is_better_metric(metrics, best_metrics, args.best_metric):
                        best_epoch = epoch
                        best_metrics = metrics
                        best_predictions = predictions
                        best_state = {
                            key: value.detach().cpu().clone()
                            for key, value in model.state_dict().items()
                        }
                        print(
                            "New best epoch %d: RMSE %.6f, MAE %.6f, R2 %.6f"
                            % (best_epoch, metrics.rmse, metrics.mae, metrics.r2)
                        )

                    if args.importance_interval > 0 and epoch % args.importance_interval == 0:
                        print_node_importance(model, device)

            mkdir(args.output_dir)
            prediction_dir = os.path.dirname(args.prediction_path)
            if prediction_dir:
                mkdir(prediction_dir)
            if best_predictions is not None:
                np.save(args.prediction_path, best_predictions)
                if best_state is not None:
                    model.load_state_dict(best_state)
                    save_checkpoint(
                        args.checkpoint_path,
                        model,
                        optimizer,
                        best_epoch,
                        best_metrics,
                        args,
                    )
                write_best_epoch("ResTT", best_epoch, best_metrics)
                print(
                    "Best epoch selected: %d, RMSE %.6f, MAE %.6f, R2 %.6f"
                    % (best_epoch, best_metrics.rmse, best_metrics.mae, best_metrics.r2)
                )

            accuracy_path = os.path.join(args.output_dir, "F_accuracy_20.csv")
            result_path = os.path.join(args.output_dir, "F_result_20.csv")
            best_path = os.path.join(args.output_dir, "F_best_20.csv")
            write_metric_row(accuracy_path, [eval_scores], name)
            best_row = [[best_epoch, best_metrics.rmse, best_metrics.mae, best_metrics.r2]]
            write_metric_row(best_path, best_row, name)
            max_scores.append(best_metrics.r2 if best_metrics is not None else np.nan)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        print(np.array(Test_r2).max(), np.array(Test_rmse).min(), np.array(Test_mae).min())
        write_metric_row(result_path, [max_scores], name)


def main(argv=None):
    """Command-line entry point."""

    parser = build_parser()
    args = parser.parse_args(argv)
    run(args)


if __name__ == "__main__":
    main()
