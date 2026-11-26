"""Counterfactual lead masking on train-standardized 100 Hz ECGs."""

import hashlib
from pathlib import Path

import numpy as np
import torch

from src.backbones import temporal_map_to_seconds
from src.dataset import CACHE_DIR, ROOT


BACKBONES = ("xresnet1d101", "inception1d")
CHECKPOINTS = ROOT / "checkpoints"
TABLES = ROOT / "results" / "tables"
LOCK = CACHE_DIR / "phase1_model_lock.json"
FINAL_RUN = CACHE_DIR / "phase1_final_run"
COUNTS = {"train": 17104, "val": 2155, "test": 2163}
FROZEN_KEYS = ("logits", "probs", "global_feat", "class_temporal_map")
LEAD_BITS = 1 << np.arange(12, dtype=np.int32)


def file_hash(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def frozen_path(name):
    return CHECKPOINTS / f"{name}_best.pt"


def cache_paths(name, split=None):
    suffix = "" if split is None else f"_{split}"
    base = CACHE_DIR if split != "test" else FINAL_RUN
    return (base / f"frozen_{name}_outputs{suffix}.npz", base / f"causal_targets_{name}{suffix}.npz")


def save_npz(path, **arrays):
    pending = path.with_suffix(".tmp.npz")
    np.savez(pending, **arrays)
    pending.replace(path)


def physical_windows(maps):
    windows = np.empty((*maps.shape[:2], 2), dtype=np.float32)
    for idx in np.ndindex(maps.shape[:2]):
        left, right = temporal_map_to_seconds(maps[idx], threshold=0.5)
        if right - left < 1.25:
            left = min(max((left + right) / 2 - 0.625, 0.0), 10.0 - 1.25)
            right = left + 1.25
        windows[idx] = (left, right)
    return windows


def sample_bounds(windows):
    # Use half-open intervals and include samples at times t in [start, end).
    return np.ceil(np.asarray(windows, dtype=np.float64) * 100).astype(np.int32).clip(0, 1000)


@torch.inference_mode()
def masked_probabilities(model, signals, requests, forward_batch, *, pad_final=True):
    """Evaluate unique (row, start, end, removed-leads bit mask) requests."""
    predictions = np.empty((len(requests), 5), dtype=np.float32)
    ticks = torch.arange(1000, device=signals.device, dtype=torch.int32)
    lead_bits = torch.as_tensor(LEAD_BITS, device=signals.device)
    for start in range(0, len(requests), forward_batch):
        block = requests[start:start + forward_batch]
        count = len(block)
        if pad_final and count < forward_batch:
            # Keep one GPU graph shape. Padded rows are discarded, and the
            # frozen classifier has no operations between batch elements.
            block = np.pad(block, ((0, forward_batch - count), (0, 0)), mode="edge")
        params = torch.as_tensor(block, device=signals.device)
        rows, left, right, bits = params.unbind(1)
        time = (ticks >= left[:, None]) & (ticks < right[:, None])
        leads = (lead_bits & bits[:, None]) != 0
        masked = signals.index_select(0, rows).masked_fill(leads[:, :, None] & time[:, None], 0)
        predictions[start:start + count] = model(masked).sigmoid()[:count].cpu().numpy()
    return predictions


def causal_drops(model, signals, probs, windows, forward_batch, *, pad_final=True):
    bounds = sample_bounds(windows)
    row, cls, lead = np.indices((*bounds.shape[:2], 12), dtype=np.int32)
    requests = np.stack((row, np.broadcast_to(bounds[:, :, :1], row.shape),
                         np.broadcast_to(bounds[:, :, 1:], row.shape), LEAD_BITS[lead]), axis=-1)
    unique, inverse = np.unique(requests.reshape(-1, 4), axis=0, return_inverse=True)
    masked = masked_probabilities(model, signals, unique, forward_batch, pad_final=pad_final)
    drops = np.maximum(probs[row, cls] - masked[inverse.reshape(row.shape), cls], 0)
    return drops, len(unique)
