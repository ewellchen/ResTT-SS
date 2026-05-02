# -*- coding: utf-8 -*-
"""Tensor-train layers used by ResTT experiments.

The classes in this module intentionally keep the tensor shapes and contraction
equations from the original research code. The cleanup here focuses on naming,
comments, and removing unused scaffolding.
"""

import numpy as np
import torch
from torch import nn


def _normal_parameter(shape, std):
    """Create a trainable parameter initialized from N(0, std)."""

    return nn.Parameter(torch.normal(torch.zeros(shape), std=std))


class TT(nn.Module):
    """Tensor Train layer for image-like inputs.

    Expected input shape is ``(batch, in_bond, lengthX, lengthY)``. The layer
    extracts sliding kernel patches and contracts a TT core per spatial node.
    """

    def __init__(self, lengthX=14, lengthY=14, kernel_size=14, in_bond=1,
                 hidden_bond=1, output_dim=1, channel=1, std=0.01,
                 name="ResTT"):
        super(TT, self).__init__()
        self.name = name
        self.channel = channel
        self.lengthX = lengthX
        self.lengthY = lengthY
        self.length = self.lengthX * self.lengthY
        self.in_bond = in_bond
        self.hidden_bond = hidden_bond
        self.std = std
        self.output_dim = output_dim
        self.kernel_size = kernel_size

        weights = [_normal_parameter([in_bond, hidden_bond, channel], std)]
        for _ in range(self.length - 2):
            weights.append(_normal_parameter(
                [hidden_bond, in_bond, hidden_bond, channel], std
            ))
        weights.append(_normal_parameter(
            [hidden_bond, in_bond, output_dim, channel], std
        ))
        self.weights1 = nn.ParameterList(weights)

    def _patch_bucket(self, x):
        """Collect sliding patches as ``(batch, in_bond, node, patch)``."""

        buckets = []
        for k in range(self.lengthX - self.kernel_size + 1):
            for l in range(self.lengthY - self.kernel_size + 1):
                patch = torch.reshape(
                    x[:, :, k:k + self.kernel_size, l:l + self.kernel_size],
                    (-1, self.in_bond, self.kernel_size * self.kernel_size),
                )
                buckets.append(patch)
        return torch.stack(buckets, dim=3)

    def forward(self, x):
        input_bucket = self._patch_bucket(x)

        y = torch.tensordot(input_bucket[:, :, 0, :], self.weights1[0], dims=([1], [0]))
        y = y.permute(0, 1, 3, 2)
        for i in range(1, self.length - 1):
            contracted = torch.tensordot(
                input_bucket[:, :, i, :],
                self.weights1[i],
                dims=([1], [1]),
            ).permute(0, 1, 4, 2, 3)
            y = torch.einsum("nbcr,nbcrl->nbcl", y, contracted)

        contracted = torch.tensordot(
            input_bucket[:, :, self.length - 1, :],
            self.weights1[self.length - 1],
            dims=([1], [1]),
        ).permute(0, 1, 4, 2, 3)
        return torch.einsum("nbcr,nbcrl->nbcl", y, contracted)


class ResTT(nn.Module):
    """Residual Tensor Train layer for sequence/regression features.

    Expected input shape is ``(batch, in_bond, length)``. The residual path
    combines the multilinear TT branch with a linear branch at each node.
    """

    def __init__(self, length, kernel_size=14, in_bond=1, hidden_bond=1,
                 output_dim=1, channel=1, std=0.01, name="ResTT"):
        super(ResTT, self).__init__()
        self.name = name
        self.channel = channel
        self.length = length
        self.in_bond = in_bond
        self.hidden_bond = hidden_bond
        self.std = std
        self.output_dim = output_dim
        self.kernel_size = kernel_size

        tt_weights = [_normal_parameter([in_bond, hidden_bond, channel], std)]
        for _ in range(self.length - 2):
            tt_weights.append(_normal_parameter(
                [hidden_bond, in_bond, hidden_bond, channel], std
            ))
        tt_weights.append(_normal_parameter(
            [hidden_bond, in_bond, output_dim, channel], std
        ))
        self.weights1 = nn.ParameterList(tt_weights)

        residual_weights = [
            _normal_parameter([in_bond, hidden_bond, channel], std)
            for _ in range(self.length - 1)
        ]
        residual_weights.append(_normal_parameter([in_bond, output_dim, channel], std))
        self.weights2 = nn.ParameterList(residual_weights)

        self.weights3 = nn.ParameterList([
            _normal_parameter([hidden_bond, output_dim, channel], std)
        ])

    def forward(self, x):
        y = torch.tensordot(x[:, :, 0], self.weights1[0], dims=([1], [0]))
        y = y.permute(0, 2, 1)

        for i in range(1, self.length - 1):
            contracted = torch.tensordot(
                x[:, :, i],
                self.weights1[i],
                dims=([1], [1]),
            ).permute(0, 3, 1, 2)
            y_new = torch.einsum("ncb,ncbb->ncb", y, contracted)

            y_linear = torch.tensordot(
                x[:, :, i],
                self.weights2[i],
                dims=([1], [0]),
            ).permute(0, 2, 1)
            y = y + y_linear + y_new

        contracted = torch.tensordot(
            x[:, :, self.length - 1],
            self.weights1[self.length - 1],
            dims=([1], [1]),
        ).permute(0, 3, 1, 2)
        y_new = torch.einsum("ncb,ncbo->nco", y, contracted)

        y_linear = torch.tensordot(
            x[:, :, self.length - 1],
            self.weights2[self.length - 1],
            dims=([1], [0]),
        ).permute(0, 2, 1)

        output_weight = self.weights3[0].permute(1, 0, 2)
        y = torch.einsum("ncb,cbo->nco", y, output_weight)
        return y + y_linear + y_new


class TTBN(nn.Module):
    """Tensor Train layer with batch normalization between contractions."""

    def __init__(self, lengthX=14, lengthY=14, kernel_size=14, in_bond=1,
                 hidden_bond=1, output_dim=1, channel=1, std=0.01,
                 name="ResTT"):
        super(TTBN, self).__init__()
        self.name = name
        self.channel = channel
        self.lengthX = lengthX
        self.lengthY = lengthY
        self.length = self.lengthX * self.lengthY
        self.in_bond = in_bond
        self.hidden_bond = hidden_bond
        self.std = std
        self.output_dim = output_dim
        self.kernel_size = kernel_size

        weights = [_normal_parameter([in_bond, hidden_bond, channel], std)]
        for _ in range(self.length - 2):
            weights.append(_normal_parameter(
                [hidden_bond, in_bond, hidden_bond, channel], std
            ))
        weights.append(_normal_parameter(
            [hidden_bond, in_bond, output_dim, channel], std
        ))
        self.weights1 = nn.ParameterList(weights)
        self.bn = nn.BatchNorm1d(hidden_bond)

    def _patch_bucket(self, x):
        buckets = []
        for k in range(self.lengthX - self.kernel_size + 1):
            for l in range(self.lengthY - self.kernel_size + 1):
                patch = torch.reshape(
                    x[:, :, k:k + self.kernel_size, l:l + self.kernel_size],
                    (-1, self.in_bond, self.kernel_size * self.kernel_size),
                )
                buckets.append(patch)
        return torch.stack(buckets, dim=3)

    def forward(self, x):
        input_bucket = self._patch_bucket(x)

        y = torch.tensordot(input_bucket[:, :, 0, :], self.weights1[0], dims=([1], [0]))
        y = y.permute(0, 1, 3, 2)
        for i in range(1, self.length - 1):
            contracted = torch.tensordot(
                input_bucket[:, :, i, :],
                self.weights1[i],
                dims=([1], [1]),
            ).permute(0, 1, 4, 2, 3)
            y_new = torch.einsum("nbcr,nbcrl->ncbl", y, contracted)
            y = self.bn(y_new.view(-1, self.hidden_bond))
            y = y.view(
                -1,
                (self.lengthY - self.kernel_size + 1) ** 2,
                self.channel,
                self.hidden_bond,
            )

        contracted = torch.tensordot(
            input_bucket[:, :, self.length - 1, :],
            self.weights1[self.length - 1],
            dims=([1], [1]),
        ).permute(0, 1, 4, 2, 3)
        return torch.einsum("nbcr,nbcrl->nbcl", y, contracted)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(1)
    x = torch.tensor(np.random.rand(100, 1, 28, 28), dtype=torch.float32)
    layer = TTBN(
        lengthX=28,
        lengthY=28,
        kernel_size=1,
        in_bond=1,
        hidden_bond=2,
        channel=1,
        name="TT",
    ).to(device)
    print(layer(x.to(device)).shape)
