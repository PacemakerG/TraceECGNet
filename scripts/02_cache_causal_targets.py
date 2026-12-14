"""Generate frozen outputs and offline causal targets for Folds 1–9."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.causal_ablation import (
    BACKBONES, COUNTS, FROZEN_KEYS, cache_paths, causal_drops, file_hash, frozen_path, physical_windows, save_npz,
)
from src.dataset import PTBXLDataset
from src.evaluation import load_frozen_checkpoint
from src.phase1_models import verify_lock


def select_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@torch.inference_mode()
def cache_split(name, split, forward_batch, record_batch, *, committed_test=False, device=None):
    if split == "test" and not committed_test:
        raise ValueError("Fold 10 can only be cached during the locked final evaluation")
    if split == "test":
        verify_lock()
    paths = cache_paths(name, split)
    sha256 = file_hash(frozen_path(name))
    dataset = PTBXLDataset(split, columns=("ecg_id",))
    ids = dataset.metadata["ecg_id"].to_numpy()
    folds = dataset.metadata["strat_fold"].to_numpy()
    if len(ids) != COUNTS[split]:
        raise ValueError(f"Wrong cohort size for {split}")
    identity = {"ecg_id": ids, "strat_fold": folds, "backbone_sha256": sha256}
    if all(path.exists() for path in paths):
        for path in paths:
            with np.load(path) as archive:
                if any(not np.array_equal(archive[key], val) for key, val in identity.items()):
                    raise ValueError(f"Cache identity mismatch: {path}")
        return
    device = device or select_device()
    model, _ = load_frozen_checkpoint(frozen_path(name), device)
    collected = {key: [] for key in (*FROZEN_KEYS, "causal_drops", "windows_sec")}
    start_time = time.perf_counter()
    forwards = 0
    for start in range(0, len(ids), record_batch):
        rows = dataset.rows[start:start + record_batch]
        signals = torch.from_numpy((dataset.signals[rows] - dataset.mean) / dataset.std).to(device)
        outputs = {key: val.cpu().numpy() for key, val in model.forward_standardized(signals).items()}
        windows = physical_windows(outputs["class_temporal_map"])
        drops, count = causal_drops(model, signals, outputs["probs"], windows, forward_batch)
        forwards += count
        for key, value in dict(outputs, windows_sec=windows, causal_drops=drops).items():
            collected[key].append(value)
        done = start + len(rows)
        if start // record_batch % 16 == 0 or done == len(ids):
            print(f"cache {name} {split}: {done}/{len(ids)} records, {forwards} unique masks, "
                  f"{time.perf_counter() - start_time:.1f}s", flush=True)
    arrays = {key: np.concatenate(parts) for key, parts in collected.items()}
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise ValueError(f"Non-finite {name} {split} cache")
    save_npz(paths[0], **identity, **{key: arrays[key] for key in FROZEN_KEYS})
    save_npz(paths[1], **identity, causal_drops=arrays["causal_drops"], windows_sec=arrays["windows_sec"],
             unique_masks=forwards, elapsed_seconds=time.perf_counter() - start_time)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", choices=BACKBONES)
    parser.add_argument("--forward-batch", type=int, default=128)
    parser.add_argument("--record-batch", type=int, default=64)
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"), default=select_device())
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable")
    if min(args.forward_batch, args.record_batch) < 1:
        parser.error("Batch sizes must be positive")
    torch.set_num_threads(2)
    for name in (args.backbone,) if args.backbone else BACKBONES:
        for split in ("train", "val"):
            cache_split(name, split, args.forward_batch, args.record_batch, device=args.device)


if __name__ == "__main__":
    main()
