"""Train and calibrate without Fold 10, then score the locked checkpoints."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import random
import sys
import time

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
from torch import nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.backbones import build_backbone
from src.dataset import CACHE_DIR, PTBXLDataset, ROOT, SUPERCLASSES
from src.evaluation import classification_metrics, fit_f1_thresholds, load_frozen_checkpoint, predict


SEED = 42
TARGETS = {"xresnet1d101": 0.925, "inception1d": 0.920}
CHECKPOINTS = ROOT / "checkpoints"
METRICS = ROOT / "results" / "phase0_backbones_metrics.json"


def save_checkpoint(path, checkpoint):
    pending = path.with_suffix(".tmp.pt")
    torch.save(checkpoint, pending)
    pending.replace(path)


def loader(split, batch_size, training=False):
    return DataLoader(PTBXLDataset(split), batch_size=batch_size, shuffle=training,
                      generator=torch.Generator().manual_seed(SEED), num_workers=0)


def augment(x, sample_indices):
    # Per-record shift (up to 100 ms) with edge padding, and amplitude jitter up to 10%.
    shift = torch.randint(-10, 11, (len(x), 1, 1))
    indices = (sample_indices - shift).clamp_(0, x.shape[-1] - 1)
    amplitude = torch.empty(len(x), 1, 1).uniform_(0.9, 1.1)
    return x.gather(2, indices.expand(-1, x.shape[1], -1)) * amplitude


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def fit(name, args):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if args.device == "cuda":
        torch.cuda.manual_seed_all(SEED)
    elif args.device == "mps":
        torch.mps.manual_seed(SEED)
    train = loader("train", args.batch_size, training=True)
    val = loader("val", args.batch_size)
    model = build_backbone(name).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=1e-5)
    criterion = nn.BCEWithLogitsLoss()
    sample_indices = torch.arange(1000)
    checkpoint_path = CHECKPOINTS / f"{name}_best.pt"
    recovery = CACHE_DIR / f"{name}_training_state.pt"
    training = {
        "seed": SEED, "device": args.device, "batch_size": args.batch_size,
        "epochs_max": args.epochs, "patience": args.patience, "lr": args.lr,
        "records": len(train.dataset), "parameters": sum(p.numel() for p in model.parameters()),
        "loss": "BCEWithLogitsLoss", "optimizer": "AdamW", "weight_decay": 0.01,
        "scheduler": "CosineAnnealingLR", "augmentation": "shift ±100 ms, amplitude ×[0.9,1.1]",
    }
    best_auc, best_epoch = -1.0, 0
    history = []
    if args.resume:
        state = torch.load(recovery, map_location="cpu", weights_only=True)
        if state["training"] != training:
            raise ValueError("Recovery checkpoint hyperparameters differ")
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["cpu_rng"])
        train.generator.set_state(state["loader_rng"])
        best_auc, best_epoch, history = state["best_auc"], state["best_epoch"], state["history"]

    for epoch in range(len(history) + 1, args.epochs + 1):
        if history and epoch - 1 - best_epoch >= args.patience:
            break
        start = time.perf_counter()
        model.train()
        total_loss = torch.zeros((), device=args.device)
        for x, y in train:
            x = augment(x, sample_indices).to(args.device)
            y = y.to(args.device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.detach() * len(y)

        y, p = predict(model, val, args.device)
        auc = float(roc_auc_score(y, p, average="macro"))
        history.append({
            "epoch": epoch, "train_loss": float(total_loss.cpu()) / len(train.dataset),
            "val_macro_auc": auc, "lr": scheduler.get_last_lr()[0],
            "seconds": round(time.perf_counter() - start, 2),
        })
        print(f"{name} {json.dumps(history[-1])}", flush=True)
        scheduler.step()
        weights = {key: value.cpu() for key, value in model.state_dict().items()}
        if auc > best_auc:
            best_auc, best_epoch = auc, epoch
            save_checkpoint(checkpoint_path, {
                "backbone": name, "classes": SUPERCLASSES, "best_epoch": epoch,
                "model_state": weights,
            })
        save_checkpoint(recovery, {
            "model_state": weights, "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "history": history, "training": training,
            "cpu_rng": torch.get_rng_state(), "loader_rng": train.generator.get_state(),
            "best_auc": best_auc, "best_epoch": best_epoch,
        })

    frozen, checkpoint = load_frozen_checkpoint(checkpoint_path, args.device)
    y, p = predict(frozen, val, args.device)
    thresholds = fit_f1_thresholds(y, p)
    metrics = classification_metrics(y, p, thresholds)
    if not np.isclose(metrics["macro_auc"], best_auc, atol=1e-6):
        raise RuntimeError("Validation AUC changed after loading the best weights")
    checkpoint.update(thresholds=thresholds, val=metrics, history=history, training=training)
    save_checkpoint(checkpoint_path, checkpoint)
    print(f"{name} calibrated on Fold 9 at epoch {best_epoch}: {json.dumps(metrics)}", flush=True)


def score(device):
    artifact = {
        "class_order": SUPERCLASSES, "threshold_fit_fold": 9,
        "threshold_policy": "per-class unweighted F1 maximization on Fold 9; ties choose highest threshold",
        "eval_device": device, "torch_version": str(torch.__version__),
        "python_version": platform.python_version(), "models": {},
    }
    # Verify both checkpoints are locked and calibrated before opening the test loader.
    models = {
        name: load_frozen_checkpoint(CHECKPOINTS / f"{name}_best.pt", device)
        for name in TARGETS
    }
    for model, checkpoint in models.values():
        if "thresholds" not in checkpoint or model.training:
            raise ValueError("Fold 9 calibration must finish before Fold 10 is scored")
    for name, (model, checkpoint) in models.items():
        test = loader("test", checkpoint["training"]["batch_size"])
        y, p = predict(model, test, device)
        test_metrics = classification_metrics(y, p, checkpoint["thresholds"])
        artifact["models"][name] = {
            "checkpoint_sha256": hashlib.sha256((CHECKPOINTS / f"{name}_best.pt").read_bytes()).hexdigest(),
            "best_epoch": checkpoint["best_epoch"], "training": checkpoint["training"],
            "history": checkpoint["history"],
            "fold9_thresholds": dict(zip(SUPERCLASSES, checkpoint["thresholds"], strict=True)),
            "fold9": checkpoint["val"], "fold10": test_metrics,
            "fold10_macro_auc_target": TARGETS[name],
            "fold10_target_met": test_metrics["macro_auc"] >= TARGETS[name],
        }
    pending = METRICS.with_suffix(".tmp.json")
    pending.write_text(json.dumps(artifact, indent=2, allow_nan=False) + "\n")
    pending.replace(METRICS)
    for name, metrics in artifact["models"].items():
        print(f"{name} Fold 10: {json.dumps(metrics['fold10'])}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "score"))
    parser.add_argument("--model", choices=tuple(TARGETS), required=False)
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"), default=default_device())
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable")
    if args.epochs < 1 or args.patience < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error("Epochs, patience, batch size and learning rate must be positive")
    torch.set_num_threads(2)
    if args.action == "score":
        score(args.device)
    else:
        CHECKPOINTS.mkdir(exist_ok=True)
        for name in (args.model,) if args.model else TARGETS:
            fit(name, args)


if __name__ == "__main__":
    main()
