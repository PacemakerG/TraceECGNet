"""Fit and select the six Phase 1 models using only Folds 1–9."""

import argparse
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.causal_ablation import COUNTS, LOCK, cache_paths, file_hash, frozen_path
from src.dataset import PTBXL_DIR, PTBXLDataset, SPLIT_FOLDS, SUPERCLASSES
from src.phase1_models import VARIANTS, build_model, model_path
from src.tracenet import MetricMLP, causal_loss, supervised_contrastive


SEED = 42
LAMBDA_CON = 0.25


def select_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class TrainingSplit:
    def __init__(self, name, split, subclasses=None, vocabulary=None, device="cuda"):
        self.device = device
        if split not in ("train", "val"):
            raise ValueError("Training only supports Folds 1–9")
        dataset = PTBXLDataset(
            split, columns=lambda c: c in {
                "ecg_id", "scp_diagnostic_codes", "strat_fold", "benchmark_eligible",
                "patient_id", "signal_index", *SUPERCLASSES,
            } or c.startswith("subclass_"),
        )
        metadata = dataset.metadata
        self.count = len(dataset)
        if self.count != COUNTS[split] or set(metadata["strat_fold"]) != set(SPLIT_FOLDS[split]):
            raise ValueError(f"Incorrect records in {split}")
        sub_columns = [c for c in metadata if c.startswith("subclass_")]
        if split == "train":
            subclasses = [col for col in sub_columns if metadata[col].any()]
        self.subclasses = subclasses
        raw_codes = [json.loads(codes) for codes in metadata["scp_diagnostic_codes"]]
        if split == "train":
            statements = pd.read_csv(PTBXL_DIR / "scp_statements.csv", index_col=0)
            parents = statements.loc[statements["diagnostic"].eq(1), "diagnostic_class"].to_dict()
            vocabulary = {code: parents[code] for code in sorted(set().union(*raw_codes))
                          if parents.get(code) in SUPERCLASSES[1:]}
        self.vocabulary = vocabulary
        self.code_parents = torch.tensor(
            [[float(parent == cls) for cls in SUPERCLASSES[1:]] for parent in vocabulary.values()],
            device=device,
        )
        signals = (dataset.signals[dataset.rows] - dataset.mean) / dataset.std
        self.tensors = {
            "signals": torch.from_numpy(signals).to(device),
            "labels": torch.from_numpy(dataset.targets).to(device),
            "subclasses": torch.tensor(metadata[subclasses].to_numpy(), dtype=torch.float32, device=device),
            "codes": torch.tensor(
                [[code in active for code in vocabulary] for active in raw_codes],
                dtype=torch.float32, device=device,
            ),
        }
        for path, keys in zip(cache_paths(name, split), (
            ("probs", "global_feat", "class_temporal_map"), ("causal_drops",),
        ), strict=True):
            with np.load(path) as archive:
                if (not np.array_equal(archive["ecg_id"], metadata["ecg_id"])
                        or not np.array_equal(archive["strat_fold"], metadata["strat_fold"])
                        or archive["backbone_sha256"].item() != file_hash(frozen_path(name))):
                    raise ValueError(f"Cache identity mismatch: {path}")
                self.tensors.update({key: torch.from_numpy(archive[key]).to(device) for key in keys})

    def batches(self, size, generator=None):
        order = torch.arange(self.count) if generator is None else torch.randperm(self.count, generator=generator)
        for indices in order.to(self.device).split(size):
            yield {key: value.index_select(0, indices) for key, value in self.tensors.items()}


def run_epoch(model, data, args, options, thresholds, generator=None, optimizer=None):
    lambda_causal, lambda_sub, hard_weight = options
    model.train(optimizer is not None)
    sums = torch.zeros(4, device=data.device)
    for batch in data.batches(args.batch_size, generator):
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        size = len(batch["labels"])
        if isinstance(model, MetricMLP):
            output = model(None, batch)
        else:
            output = model(batch["signals"], batch, auxiliary=lambda_sub > 0)
        zero = output["z"].new_zeros(())
        active = (batch["labels"] > 0) | (batch["probs"] >= thresholds)
        causal = causal_loss(output, batch["causal_drops"], active) if lambda_causal else zero
        subclass = F.binary_cross_entropy_with_logits(output["subclass_logits"], batch["subclasses"]) if lambda_sub else zero
        contrast = supervised_contrastive(output["z"], batch["codes"], batch["labels"],
                                           data.code_parents, hard_weight)
        total = lambda_causal * causal + lambda_sub * subclass + LAMBDA_CON * contrast
        if optimizer is not None:
            total.backward()
            optimizer.step()
        sums += torch.stack((total, causal, subclass, contrast)).detach() * size
    values = (sums / data.count).cpu().tolist()
    if not np.isfinite(values).all():
        raise ValueError("Non-finite epoch losses")
    return dict(zip(("total", "causal", "sub", "con"), values, strict=True))


def fit(name, args, train, val):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if args.device == "cuda":
        torch.cuda.manual_seed_all(SEED)
    elif args.device == "mps":
        torch.mps.manual_seed(SEED)
    generator = torch.Generator().manual_seed(SEED)
    backbone, *options = VARIANTS[name]
    frozen = torch.load(frozen_path(backbone), map_location="cpu", weights_only=True)
    thresholds = torch.tensor(frozen["thresholds"], device=args.device)
    global_dim = train.tensors["global_feat"].shape[1]
    model = build_model(name, global_dim, len(train.subclasses)).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=1e-5)
    path = model_path(name)
    history, best_state = [], None
    best_loss, best_epoch = float("inf"), 0
    parameters = sum(p.numel() for p in model.parameters())
    for epoch in range(1, args.epochs + 1):
        if epoch - 1 - best_epoch >= args.patience:
            break
        start = time.perf_counter()
        train_stats = run_epoch(model, train, args, options, thresholds, generator, optimizer)
        with torch.no_grad():
            val_stats = run_epoch(model, val, args, options, thresholds)
        history.append({
            "epoch": epoch, "lr": scheduler.get_last_lr()[0],
            **{f"train_{k}": v for k, v in train_stats.items()},
            **{f"val_{k}": v for k, v in val_stats.items()},
            "seconds": round(time.perf_counter() - start, 2),
        })
        print(f"{name} {json.dumps(history[-1], allow_nan=False)}", flush=True)
        scheduler.step()
        if val_stats["total"] < best_loss:
            best_loss, best_epoch = val_stats["total"], epoch
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}

    checkpoint = {
        "name": name, "backbone": backbone, "backbone_sha256": file_hash(frozen_path(backbone)),
        "model_state": best_state, "global_dim": global_dim,
        "subclasses": train.subclasses, "code_parents": train.vocabulary,
        "loss_options": options, "lambda_con": LAMBDA_CON, "temperature": 0.07,
        "fit_folds": list(range(1, 9)), "selection_fold": 9, "fit_records": train.count,
        "selection_records": val.count, "best_epoch": best_epoch, "history": history,
        "seed": SEED, "device": args.device, "parameters": parameters, "options": vars(args),
    }
    path.parent.mkdir(exist_ok=True)
    pending = path.with_suffix(".tmp.pt")
    torch.save(checkpoint, pending)
    pending.replace(path)
    print(f"saved {path.name}: {parameters} parameters, Fold 9 epoch {best_epoch}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(VARIANTS))
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"), default=select_device())
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.001)
    args = parser.parse_args()
    if LOCK.exists():
        parser.error("Phase 1 model weights have already been locked")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable")
    if min(args.batch_size, args.epochs, args.patience) < 1 or args.lr <= 0:
        parser.error("Positive training options are required")
    torch.set_num_threads(2)
    current = None
    for name in (args.model,) if args.model else VARIANTS:
        backbone = VARIANTS[name][0]
        if backbone != current:
            train = TrainingSplit(backbone, "train", device=args.device)
            val = TrainingSplit(backbone, "val", train.subclasses, train.vocabulary, device=args.device)
            current = backbone
        fit(name, args, train, val)


if __name__ == "__main__":
    main()
