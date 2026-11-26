"""Prepare the local PTB-XL v1.0.1 classification cohort and raw waveform cache."""

import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset import (
    CACHE_DIR, LEAD_NAMES, PTBXL_DIR, ROOT, SPLIT_FOLDS, SUPERCLASS_NAMES,
    SUPERCLASSES, disjoint_groups, read_waveform, split_mask,
)


def make_metadata(data_dir: Path, anatomy: dict) -> tuple[pd.DataFrame, tuple[str, ...]]:
    field_names = ["ecg_id", "patient_id", "strat_fold", "scp_codes", "report",
                   "age", "sex", "filename_lr", "filename_hr"]
    metadata = pd.read_csv(data_dir / "ptbxl_database.csv", usecols=field_names,
                           keep_default_na=False, na_values={"age": [""]})
    statements = pd.read_csv(data_dir / "scp_statements.csv", index_col=0)
    diagnostic = statements.loc[statements["diagnostic"].eq(1)]
    subclasses = tuple(sorted(diagnostic["diagnostic_subclass"].dropna().unique()))
    if (set(diagnostic["diagnostic_class"].dropna()) != set(SUPERCLASSES)
            or len(subclasses) != 23 or len(diagnostic) != 44):
        raise ValueError("Unexpected PTB-XL diagnostic taxonomy")
    if (not metadata["ecg_id"].is_unique or metadata["patient_id"].eq("").any()
            or set(metadata["strat_fold"]) != set(range(1, 11))):
        raise ValueError("Invalid ECG, patient or fold identifiers")
    disjoint_groups(metadata, "patient_id")

    anatomical_codes = {
        code: group["leads"] for group in anatomy["groups"] for code in group["codes"]
    }
    if (len(anatomical_codes) != sum(len(group["codes"]) for group in anatomy["groups"])
            or not anatomical_codes.keys() <= set(diagnostic.index)
            or any(not leads or not set(leads) <= set(LEAD_NAMES)
                   for leads in anatomical_codes.values())):
        raise ValueError("Invalid diagnostic codes or leads in the anatomical mapping")

    superclass = diagnostic["diagnostic_class"].dropna().to_dict()
    subclass = diagnostic["diagnostic_subclass"].dropna().to_dict()
    rows = []
    for record in metadata.to_dict("records"):
        diagnostic_codes = {
            code: likelihood for code, likelihood in ast.literal_eval(record.pop("scp_codes")).items()
            if code in diagnostic.index
        }
        super_labels = {superclass[code] for code in diagnostic_codes if code in superclass}
        if not super_labels:
            continue
        sub_labels = {subclass[code] for code in diagnostic_codes if code in subclass}
        anatomy_codes = sorted(
            code for code, score in diagnostic_codes.items()
            if code in anatomical_codes and score >= anatomy["likelihood_min"]
        )
        leads = {lead for code in anatomy_codes for lead in anatomical_codes[code]}
        rows.append({
            **record, "signal_index": len(rows),
            **{name: int(name in super_labels) for name in SUPERCLASSES},
            **{f"subclass_{name}": int(name in sub_labels) for name in subclasses},
            "scp_diagnostic_codes": json.dumps({
                code: score for code, score in diagnostic_codes.items() if score != 0
            }, sort_keys=True),
            "anatomical_codes": json.dumps(anatomy_codes),
            "anatomical_leads": json.dumps([lead for lead in LEAD_NAMES if lead in leads]),
        })
    return pd.DataFrame(rows), subclasses


def fit_scaler(signals: np.ndarray, train_rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    total = np.zeros(12, dtype=np.float64)
    squared = np.zeros(12, dtype=np.float64)
    for start in range(0, len(train_rows), 128):
        batch = signals[train_rows[start:start + 128]].astype(np.float64)
        total += batch.sum(axis=(0, 2))
        squared += np.square(batch).sum(axis=(0, 2))
    count = len(train_rows) * signals.shape[2]
    mean = total / count
    std = np.sqrt(squared / count - np.square(mean))
    if not np.isfinite(std).all() or (std <= 0).any():
        raise ValueError("Invalid train-only scaler statistics")
    return mean, std


def prepare(data_dir: Path = PTBXL_DIR, cache_dir: Path = CACHE_DIR) -> dict:
    anatomy = json.loads((ROOT / "configs/anatomical_leads.json").read_text())
    metadata, subclasses = make_metadata(data_dir, anatomy)
    cache_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache_dir) as staging:
        output = Path(staging)
        signals = np.lib.format.open_memmap(
            output / "signals_100hz.npy", mode="w+", dtype=np.float32,
            shape=(len(metadata), len(LEAD_NAMES), 1000),
        )
        hashes_100, hashes_500 = [], []
        for row in tqdm(metadata.itertuples(index=False), total=len(metadata), desc="WFDB"):
            signal = read_waveform(data_dir / row.filename_lr, sample_rate=100)
            signals[row.signal_index] = signal
            hashes_100.append(hashlib.sha256(signal).hexdigest())
            # The release stores uncompressed interleaved int16 waveforms in .dat files.
            hashes_500.append(hashlib.sha256((data_dir / row.filename_hr).with_suffix(".dat").read_bytes()).hexdigest())
        signals.flush()

        priority = metadata["strat_fold"].clip(lower=8)
        metadata["sha256_100hz"] = hashes_100
        metadata["sha256_500hz_dat"] = hashes_500
        metadata["benchmark_eligible"] = True
        for key in ("sha256_100hz", "sha256_500hz_dat"):
            highest = priority.groupby(metadata[key]).transform("max")
            metadata["benchmark_eligible"] &= priority.eq(highest)
        eligible = metadata.loc[metadata["benchmark_eligible"]]
        train_rows = metadata.loc[split_mask(metadata, "train"), "signal_index"].to_numpy()
        mean, std = fit_scaler(signals, train_rows)
        del signals

        stats = {
            "lead_names": LEAD_NAMES, "fit_folds": SPLIT_FOLDS["train"],
            "fit_records": len(train_rows), "samples_per_record": 1000, "unit": "mV",
            "mean": mean.tolist(), "std": std.tolist(),
        }
        (output / "scaler_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
        metadata.to_csv(output / "ptbxl_metadata.csv", index=False)
        test = eligible.loc[eligible["strat_fold"].eq(10)]
        anatomical_counts = Counter(code for codes in test["anatomical_codes"] for code in json.loads(codes))
        summary = {
            "data_version": "1.0.1", "records_cached": len(metadata), "lead_names": LEAD_NAMES,
            "superclass_order": SUPERCLASSES, "superclass_names": SUPERCLASS_NAMES,
            "subclass_order": subclasses, "raw_scp_policy": "diagnostic likelihood != 0",
            "multihot_policy": "official aggregation by presence of diagnostic SCP code, including unknown likelihood (0)",
            "duplicate_policy": "exact 100 Hz physical or 500 Hz digital cross-split duplicate, prefer test > val > train",
            "splits": {
                split: {
                    "folds": folds, "cached_records": int(metadata["strat_fold"].isin(folds).sum()),
                    "eligible_records": int(split_mask(metadata, split).sum()),
                    "eligible_patients": int(metadata.loc[split_mask(metadata, split), "patient_id"].nunique()),
                }
                for split, folds in SPLIT_FOLDS.items()
            },
            "patient_overlap": disjoint_groups(metadata, "patient_id"),
            "waveform_overlap": {
                "100hz": disjoint_groups(eligible, "sha256_100hz"),
                "500hz_dat": disjoint_groups(eligible, "sha256_500hz_dat"),
            },
            "fold10_anatomical_reference": {
                "likelihood_min": anatomy["likelihood_min"], "records": int(test["anatomical_codes"].ne("[]").sum()),
                "total": len(test), "records_by_code": dict(sorted(anatomical_counts.items())),
            },
        }
        (output / "cohort_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        for artifact in output.iterdir():
            artifact.replace(cache_dir / artifact.name)
    return summary


if __name__ == "__main__":
    print(json.dumps(prepare(), indent=2))
