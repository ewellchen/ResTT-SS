# -*- coding: utf-8 -*-
"""Node-level diagnostics for trained ResTT models."""

import numpy as np
import torch

from restt.layers import ResTT


class ResTTNodeImportance:
    """Compute simple node-importance scores from a ResTT model.

    Two complementary diagnostics are provided:

    - parameter energy: how much squared parameter mass is assigned to each node;
    - SVD entropy: how spread out each node core is across singular directions.

    These are model-parameter diagnostics. They do not require a dataset.
    """

    def __init__(self, model: ResTT, device: torch.device = None):
        if not isinstance(model, ResTT):
            raise TypeError("model must be an instance of restt.layers.ResTT")
        if device is None:
            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        self.model = model.to(device)
        self.device = device
        self.length = model.length
        self.in_bond = model.in_bond
        self.hidden_bond = model.hidden_bond
        self.output_dim = model.output_dim
        self.channel = model.channel

    def compute_node_energy(self, include_linear=True, include_output=True):
        """Return raw and normalized parameter energy for each ResTT node."""

        model = self.model
        energy = torch.zeros(self.length, dtype=torch.float64, device=self.device)

        for i, weight in enumerate(model.weights1):
            energy[i] += (weight.detach() ** 2).sum().double()

        if include_linear:
            for i, weight in enumerate(model.weights2):
                energy[i] += (weight.detach() ** 2).sum().double()

        if include_output:
            for weight in model.weights3:
                energy += (weight.detach() ** 2).sum().double() / self.length

        energy_np = np.asarray(energy.detach().cpu().tolist(), dtype=np.float64)
        total = float(energy_np.sum())
        if total <= 0:
            return energy_np, np.zeros_like(energy_np)
        return energy_np, energy_np / total

    @staticmethod
    def _core_matrix_from_weight(weight, node_index, length):
        """Flatten a ResTT node core into a matrix for SVD."""

        core = np.asarray(weight.detach().cpu().tolist())

        if node_index == 0:
            in_bond, hidden_bond, channel = core.shape
            return core.reshape(in_bond, hidden_bond * channel)

        if node_index == length - 1:
            hidden_bond, in_bond, out_dim, channel = core.shape
            return core.reshape(hidden_bond * in_bond, out_dim * channel)

        hidden_bond, in_bond, hidden_bond_right, channel = core.shape
        if hidden_bond != hidden_bond_right:
            raise ValueError(f"Unexpected core shape at node {node_index}: {core.shape}")
        return core.reshape(hidden_bond * in_bond, hidden_bond * channel)

    def compute_node_entropy(self, log_base=np.e):
        """Return SVD entropy and normalized entropy for each ResTT node."""

        entropy = np.zeros(self.length, dtype=np.float64)
        for i, weight in enumerate(self.model.weights1):
            matrix = self._core_matrix_from_weight(weight, i, self.length)
            try:
                _, singular_values, _ = np.linalg.svd(matrix, full_matrices=False)
            except np.linalg.LinAlgError:
                matrix = matrix + 1e-8 * np.random.randn(*matrix.shape)
                _, singular_values, _ = np.linalg.svd(matrix, full_matrices=False)

            squared = singular_values * singular_values
            total = squared.sum()
            if total <= 0:
                continue

            probabilities = squared / total
            value = -np.sum(probabilities * np.log(probabilities + 1e-12))
            if log_base != np.e:
                value = value / np.log(log_base)
            entropy[i] = value

        total_entropy = entropy.sum()
        if total_entropy <= 0:
            return entropy, np.zeros_like(entropy)
        return entropy, entropy / total_entropy


if __name__ == "__main__":
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = ResTT(length=7, in_bond=80, hidden_bond=120, output_dim=1).to(device)
    analyzer = ResTTNodeImportance(model, device=device)

    node_energy, node_energy_norm = analyzer.compute_node_energy()
    print("Node energy:", node_energy)
    print("Node energy (normalized):", node_energy_norm)

    node_entropy, node_entropy_norm = analyzer.compute_node_entropy(log_base=2.0)
    print("Node entropy (bits):", node_entropy)
    print("Node entropy (normalized):", node_entropy_norm)
