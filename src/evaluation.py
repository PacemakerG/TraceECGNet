"""Shared Fold 9 calibration, frozen model loading and split scoring."""

import hashlib
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, precision_recall_curve, roc_auc_score
import torch

from src.backbones import build_backbone
from src.dataset import SUPERCLASSES


@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    targets, probabilities = [], []
    for x, y in loader:
        targets.append(y.numpy())
        probabilities.append(model(x.to(device)).sigmoid().cpu().numpy())
    return np.concatenate(targets), np.concatenate(probabilities)


def fit_f1_thresholds(targets: np.ndarray, probabilities: np.ndarray) -> list[float]:
    thresholds = []
    for y, p in zip(targets.T, probabilities.T, strict=True):
        precision, recall, candidates = precision_recall_curve(y, p)
        precision, recall = precision[:-1], recall[:-1]
        total = precision + recall
        f1 = np.divide(2 * precision * recall, total, out=np.zeros_like(total), where=total > 0)
        # Prefer the higher score threshold if the F1 maximizer is tied.
        best = np.flatnonzero(f1 == f1.max())[-1]
        thresholds.append(float(candidates[best]))
    return thresholds


def classification_metrics(targets, probabilities, thresholds):
    auc = roc_auc_score(targets, probabilities, average=None)
    f1 = f1_score(targets, probabilities >= np.asarray(thresholds), average=None, zero_division=0)
    return {
        "records": len(targets),
        "per_class": {
            name: {"auc": float(auc[i]), "f1": float(f1[i]), "support": int(targets[:, i].sum())}
            for i, name in enumerate(SUPERCLASSES)
        },
        "macro_auc": float(auc.mean()), "macro_f1": float(f1.mean()),
        "probabilities_sha256": hashlib.sha256(probabilities.tobytes()).hexdigest(),
    }


def load_frozen_checkpoint(path: Path, device: str):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["classes"] != SUPERCLASSES:
        raise ValueError(f"Unexpected class order in {path}")
    model = build_backbone(checkpoint["backbone"])
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).freeze(), checkpoint
