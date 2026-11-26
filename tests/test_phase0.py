import hashlib
import json

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader
import wfdb

from src.backbones import FrozenClassifierAdapter, build_backbone, temporal_map_to_seconds
from src.dataset import (
    CACHE_DIR, LEAD_NAMES, PTBXL_DIR, ROOT, SPLIT_FOLDS, SUPERCLASS_NAMES, SUPERCLASSES,
    PTBXLDataset, disjoint_groups, read_500hz, read_metadata, split_mask,
)
from src.evaluation import classification_metrics, fit_f1_thresholds, load_frozen_checkpoint, predict


@pytest.fixture(scope="module")
def metadata():
    return read_metadata()


def test_official_folds_and_no_cross_split_leakage(metadata):
    source = pd.read_csv(PTBXL_DIR / "ptbxl_database.csv",
                         usecols=["ecg_id", "patient_id", "strat_fold"]).set_index("ecg_id")
    pd.testing.assert_frame_equal(
        metadata.set_index("ecg_id")[["patient_id", "strat_fold"]],
        source.loc[metadata["ecg_id"]],
        check_dtype=False,
    )
    assert disjoint_groups(metadata, "patient_id") == {"train/val": 0, "train/test": 0, "val/test": 0}
    active = metadata.loc[metadata["benchmark_eligible"]]
    assert not any(disjoint_groups(active, "sha256_100hz").values())
    assert not any(disjoint_groups(active, "sha256_500hz_dat").values())
    for split, count in {"train": 17104, "val": 2155, "test": 2163}.items():
        dataset = PTBXLDataset(split)
        assert len(dataset) == count
        assert set(dataset.metadata["strat_fold"]) == set(SPLIT_FOLDS[split])
        np.testing.assert_array_equal(dataset.rows, metadata.loc[split_mask(metadata, split), "signal_index"])


def test_real_headers_raw_cache_and_high_resolution(metadata):
    assert LEAD_NAMES == ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")
    signals = np.load(CACHE_DIR / "signals_100hz.npy", mmap_mode="r")
    assert signals.shape == (21430, 12, 1000) and signals.dtype == np.float32
    for fold in (1, 9, 10):
        row = metadata.loc[metadata["strat_fold"].eq(fold)].iloc[0]
        low = wfdb.rdrecord(str(PTBXL_DIR / row["filename_lr"]), return_res=32)
        high = wfdb.rdheader(str(PTBXL_DIR / row["filename_hr"]))
        assert tuple(low.sig_name) == tuple(high.sig_name) == LEAD_NAMES
        assert tuple(low.units) == tuple(high.units) == ("mV",) * 12
        assert (low.fs, low.sig_len, high.fs, high.sig_len) == (100, 1000, 500, 5000)
        np.testing.assert_array_equal(signals[row["signal_index"]], low.p_signal.T)
        waveform = read_500hz(row)
        assert waveform.shape == (12, 5000) and waveform.dtype == np.float32
        assert np.isfinite(waveform).all()


def test_labels_anatomy_and_train_only_scaler(metadata):
    assert SUPERCLASSES == ("NORM", "MI", "STTC", "CD", "HYP")
    assert SUPERCLASS_NAMES["HYP"] == "Hypertrophy"
    assert len(metadata.filter(like="subclass_").columns) == 23
    assert set(np.unique(metadata[list(SUPERCLASSES)])) == {0, 1}
    assert metadata[list(SUPERCLASSES)].any(axis=1).all()
    assert all(score != 0 for row in metadata["scp_diagnostic_codes"] for score in json.loads(row).values())
    test = metadata.loc[split_mask(metadata, "test")]
    assert int(test["anatomical_leads"].ne("[]").sum()) == 853
    assert all(set(json.loads(leads)) <= set(LEAD_NAMES) for leads in test["anatomical_leads"])

    training = PTBXLDataset("train")
    stats = json.loads((CACHE_DIR / "scaler_stats.json").read_text())
    assert tuple(stats["fit_folds"]) == SPLIT_FOLDS["train"]
    assert stats["fit_records"] == len(training)
    # Pool independent batch means and variances using the total variance identity.
    batch_stats = []
    for ids in np.array_split(training.rows, 100):
        batch = training.signals[ids]
        batch_stats.append((batch.mean(axis=(0, 2), dtype=np.float64),
                            batch.var(axis=(0, 2), dtype=np.float64), len(ids)))
    means, variances, counts = map(np.asarray, zip(*batch_stats, strict=True))
    mean = np.average(means, axis=0, weights=counts)
    variance = np.average(variances + (means - mean) ** 2, axis=0, weights=counts)
    np.testing.assert_allclose(stats["mean"], mean, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(stats["std"], np.sqrt(variance), rtol=1e-12, atol=1e-14)
    x, y = training[0]
    np.testing.assert_array_equal(x.numpy(), (training.signals[training.rows[0]] - training.mean) / training.std)
    assert y.shape == (5,)


@pytest.mark.parametrize(("name", "channels"), [("xresnet1d101", 256), ("inception1d", 128)])
def test_frozen_standardized_cam(name, channels):
    torch.set_num_threads(2)
    model = build_backbone(name).freeze()
    assert isinstance(model, FrozenClassifierAdapter) and not model.training
    assert not any(p.requires_grad for p in model.parameters())
    dataset = PTBXLDataset("val")
    x = torch.stack([dataset[0][0], dataset[1][0]])
    with torch.inference_mode():
        output = model.forward_standardized(x)
        assert {key: tuple(value.shape) for key, value in output.items()} == {
            "logits": (2, 5), "probs": (2, 5), "global_feat": (2, channels),
            "class_temporal_map": (2, 5, 32),
        }
        assert all(torch.isfinite(value).all() for value in output.values())
        torch.testing.assert_close(output["logits"], model(x), atol=0, rtol=0)
        torch.testing.assert_close(output["probs"], output["logits"].sigmoid(), atol=0, rtol=0)
        raw = (model.classifier.weight @ model._temporal_features(x)).relu()
        expected = raw - raw.amin(dim=-1, keepdim=True)
        span = expected.amax(dim=-1, keepdim=True)
        expected = expected / torch.where(span > 0, span, 1.0)
        torch.testing.assert_close(output["class_temporal_map"], expected, atol=0, rtol=0)
        for key in ("probs", "class_temporal_map"):
            assert ((output[key] >= 0) & (output[key] <= 1)).all()


@pytest.mark.parametrize(("cam", "expected"), [
    ([1, 0.6, 0, 0.7], (0.0, 5.0)),
    ([0, 0.1, 0.8, 1], (5.0, 10.0)),
    ([0, 0, 0, 0], (0.0, 10.0)),
    ([0, 1, 0, 1], (2.5, 5.0)),
    ([0] * 31 + [1], (9.6875, 10.0)),
])
def test_temporal_map_physical_seconds(cam, expected):
    start, end = temporal_map_to_seconds(torch.tensor(cam))
    assert 0 <= start < end <= 10
    assert (start, end) == expected


@pytest.mark.parametrize("name", ["xresnet1d101", "inception1d"])
def test_checkpoint_replays_complete_fold9_and_fold10(name):
    report = json.loads((ROOT / "results" / "phase0_backbones_metrics.json").read_text())
    assert report["class_order"] == list(SUPERCLASSES) and report["threshold_fit_fold"] == 9
    assert report["eval_device"] == "mps" and torch.backends.mps.is_available()
    recorded = report["models"][name]
    checkpoint_path = ROOT / "checkpoints" / f"{name}_best.pt"
    assert hashlib.sha256(checkpoint_path.read_bytes()).hexdigest() == recorded["checkpoint_sha256"]
    model, checkpoint = load_frozen_checkpoint(checkpoint_path, report["eval_device"])
    assert not model.training and not any(param.requires_grad for param in model.parameters())
    thresholds = checkpoint["thresholds"]
    assert dict(zip(SUPERCLASSES, thresholds, strict=True)) == recorded["fold9_thresholds"]
    for split, fold in (("val", "fold9"), ("test", "fold10")):
        loader = DataLoader(PTBXLDataset(split), batch_size=checkpoint["training"]["batch_size"])
        y, p = predict(model, loader, report["eval_device"])
        assert classification_metrics(y, p, thresholds) == recorded[fold]
        if split == "val":
            assert fit_f1_thresholds(y, p) == thresholds
