"""Local PTB-XL waveform access and patient-disjoint classification datasets."""

from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import wfdb


ROOT = Path(__file__).resolve().parents[1]
PTBXL_DIR = ROOT / "data" / "ptbxl"
CACHE_DIR = ROOT / "data" / "cache"
LEAD_NAMES = ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")
SUPERCLASSES = ("NORM", "MI", "STTC", "CD", "HYP")
SUPERCLASS_NAMES = dict(zip(SUPERCLASSES, (
    "Normal ECG", "Myocardial Infarction", "ST/T Change",
    "Conduction Disturbance", "Hypertrophy",
), strict=True))
SPLIT_FOLDS = {"train": tuple(range(1, 9)), "val": (9,), "test": (10,)}


def read_waveform(record_path: Path, sample_rate: int) -> np.ndarray:
    record = wfdb.rdrecord(str(record_path), return_res=32)
    if (tuple(record.sig_name) != LEAD_NAMES or tuple(record.units) != ("mV",) * 12
            or record.fs != sample_rate or record.sig_len != 10 * sample_rate):
        raise ValueError(f"Unexpected WFDB leads, units, sample rate or length: {record_path}")
    waveform = np.ascontiguousarray(record.p_signal.T, dtype=np.float32)
    if not np.isfinite(waveform).all():
        raise ValueError(f"Non-finite WFDB signal: {record_path}")
    return waveform


def read_500hz(metadata_row, data_dir: Path = PTBXL_DIR) -> np.ndarray:
    """Read the indexed ECG in physical mV, in official lead order."""
    return read_waveform(data_dir / metadata_row["filename_hr"], sample_rate=500)


def read_metadata(cache_dir: Path = CACHE_DIR, *, columns=None) -> pd.DataFrame:
    return pd.read_csv(cache_dir / "ptbxl_metadata.csv", keep_default_na=False,
                       na_values={"age": [""]}, usecols=columns)


def split_mask(metadata: pd.DataFrame, split: str) -> np.ndarray:
    return (metadata["strat_fold"].isin(SPLIT_FOLDS[split]) & metadata["benchmark_eligible"]).to_numpy()


def disjoint_groups(metadata: pd.DataFrame, key: str) -> dict[str, int]:
    # Use the provided records exactly. The caller chooses the raw or eligible cohort.
    groups = {
        split: set(metadata.loc[metadata["strat_fold"].isin(folds), key])
        for split, folds in SPLIT_FOLDS.items()
    }
    overlaps = {
        f"{a}/{b}": len(groups[a] & groups[b])
        for a, b in combinations(groups, 2)
    }
    if any(overlaps.values()):
        raise AssertionError(f"Cross-split {key} overlap: {overlaps}")
    return overlaps


class PTBXLDataset(Dataset):
    """Return (train-standardized ECG, five multi-hot targets) for one split.

    `metadata` follows the sample order and retains subtype targets and cache row IDs.
    """

    def __init__(self, split: str, cache_dir: Path = CACHE_DIR, *, columns=None):
        if columns is not None and not callable(columns):
            columns = {*columns, "strat_fold", "benchmark_eligible", "patient_id", "signal_index", *SUPERCLASSES}
        metadata = read_metadata(cache_dir, columns=columns)
        disjoint_groups(metadata, "patient_id")
        self.metadata = metadata.loc[split_mask(metadata, split)].reset_index(drop=True)
        self.rows = self.metadata["signal_index"].to_numpy()
        self.targets = self.metadata.loc[:, list(SUPERCLASSES)].to_numpy(dtype=np.float32, copy=True)
        self.signals = np.load(cache_dir / "signals_100hz.npy", mmap_mode="r")
        stats = json.loads((cache_dir / "scaler_stats.json").read_text())
        if (tuple(stats["lead_names"]) != LEAD_NAMES or tuple(stats["fit_folds"]) != SPLIT_FOLDS["train"]
                or stats["fit_records"] != split_mask(metadata, "train").sum()
                or self.signals.shape != (len(metadata), 12, 1000) or self.signals.dtype != np.float32):
            raise ValueError("Incompatible PTB-XL cache or scaler")
        self.mean = np.asarray(stats["mean"], dtype=np.float32)[:, None]
        self.std = np.asarray(stats["std"], dtype=np.float32)[:, None]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        signal = (self.signals[self.rows[index]] - self.mean) / self.std
        return torch.from_numpy(signal), torch.from_numpy(self.targets[index])
