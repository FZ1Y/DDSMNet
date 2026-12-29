"""Shared checkpoint, loss and metric helpers."""

import torch
from torch.nn import functional as F

from main_model import ChangeDetection


def load_model(weights, device):
    model = ChangeDetection()
    checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
    state = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
    model.load_state_dict(state, strict=True)
    return model.to(device)


def bce_dice(logits, label):
    cross_entropy = F.cross_entropy(logits, label)
    probabilities = F.softmax(logits, dim=1)
    one_hot = F.one_hot(label, 2).permute(0, 3, 1, 2).to(probabilities.dtype)
    dims = (0, 2, 3)
    overlap = (probabilities * one_hot).sum(dims)
    total = (probabilities + one_hot).sum(dims)
    return cross_entropy + 1 - (2 * overlap / (total + 1e-7)).mean()


def confusion(prediction, label):
    prediction = prediction.bool()
    label = label.bool()
    return torch.tensor([
        (prediction & label).sum().item(),
        (prediction & ~label).sum().item(),
        (~prediction & label).sum().item(),
        (~prediction & ~label).sum().item(),
    ], dtype=torch.long)


def metrics(counts):
    tp, fp, fn, tn = (float(v) for v in counts)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    iou = tp / max(1, tp + fp + fn)
    background_iou = tn / max(1, tn + fp + fn)
    total = tp + fp + fn + tn
    accuracy = (tp + tn) / max(1, total)
    expected = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / max(1, total * total)
    kappa = (accuracy - expected) / max(1e-12, 1 - expected)
    return dict(precision=precision, recall=recall, f1=f1,
                miou=(iou + background_iou) / 2, accuracy=accuracy, kappa=kappa)
