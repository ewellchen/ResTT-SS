# -*- coding: utf-8 -*-
"""Small utility functions shared by experiments."""

import os

import numpy as np
import torch
from scipy.interpolate import interp1d
from scipy.optimize import brentq
from sklearn.metrics import auc, roc_curve


def count_parameters(model):
    """Count trainable parameters in a PyTorch module."""

    return sum(parameter.numel() for parameter in model.parameters()
               if parameter.requires_grad)


def get_one_hot(targets, nb_classes):
    """Convert integer labels to one-hot vectors."""

    targets = np.asarray(targets)
    result = np.eye(nb_classes)[targets.reshape(-1)]
    return result.reshape(list(targets.shape) + [nb_classes])


def mkdir(path):
    """Create a directory if it does not already exist."""

    if not os.path.exists(path):
        os.makedirs(path)
        print("Folder have been made!")


def l1_loss(input, target, test=False):
    """L1 loss for paired real/imaginary tensors used by legacy experiments."""

    loss = torch.abs(input[0] - target[0]) + torch.abs(input[1] - target[1])
    if test:
        return torch.mean(loss, dim=1, keepdim=False)
    return torch.mean(loss)


def l2_loss_real(input, target, size_average=True):
    """Squared L2 loss for real-valued tensors."""

    loss = torch.pow(input - target, 2)
    if size_average:
        return torch.mean(loss)
    return loss


def l2_loss_complex(input, target, test=False):
    """Squared L2 loss for paired real/imaginary tensors."""

    loss = torch.pow(input[0] - target[0], 2) + torch.pow(input[1] - target[1], 2)
    if test:
        return torch.mean(loss, dim=1, keepdim=False)
    return torch.mean(loss)


def roc(labels, scores, number, saveto=None):
    """Compute ROC AUC and equal error rate, optionally saving the curve."""

    fpr, tpr, _ = roc_curve(labels, scores)
    roc_auc = auc(fpr, tpr)
    eer = brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0)

    print("AUC: %0.4f" % roc_auc)
    print("EER: %0.4f" % eer)

    if saveto:
        import matplotlib.pyplot as plt

        plt.figure()
        plt.plot(
            fpr,
            tpr,
            color="darkorange",
            lw=2,
            label="(AUC = %0.4f, EER = %0.4f)" % (roc_auc, eer),
        )
        plt.plot([eer], [1 - eer], marker="o", markersize=5, color="navy")
        plt.plot([0, 1], [1, 0], color="navy", lw=1, linestyle=":")
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.legend(loc="lower right")
        plt.savefig(os.path.join(saveto, "ROC_%d.png" % number))
        plt.close()

    return roc_auc, eer
