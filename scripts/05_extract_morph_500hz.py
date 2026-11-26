"""Cache 500 Hz morphology and the locked XResNet1d101 evidence by cohort."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.causal_ablation import CACHE_DIR, COUNTS, FROZEN_KEYS, ROOT, file_hash, frozen_path
from src.dataset import LEAD_NAMES, PTBXLDataset, SUPERCLASSES, read_500hz, read_metadata, split_mask
from src.morph_probe import FS, measure_waveform
from src.rag_index import build_train_index, inspect_index, search


def _measure(row):
    return {"ecg_id": int(row["ecg_id"]), **measure_waveform(read_500hz(row), retain_beats=True)}


def extract_morph(fold, split, workers, write_json):
    start = perf_counter()
    path = CACHE_DIR / f"morph_500hz_fold{fold}.json"
    signature = file_hash(ROOT / "src/morph_probe.py")
    if path.exists():
        existing = json.loads(path.read_text())
        if existing["probe_sha256"] == signature and len(existing["records"]) == COUNTS[split]:
            print(f"Fold {fold} morphology already cached", flush=True)
            return
    metadata = read_metadata(columns=("ecg_id", "strat_fold", "benchmark_eligible", "filename_hr"))
    rows = metadata.loc[split_mask(metadata, split)].to_dict("records")
    if len(rows) != COUNTS[split]:
        raise ValueError(f"Unexpected Fold {fold} cohort")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(_measure, rows, chunksize=16))
    elapsed = perf_counter() - start
    write_json(path, {"query_fold": fold, "sample_rate_hz": FS, "units": "mV", "lead_order": LEAD_NAMES,
                      "elapsed_seconds": elapsed, "probe_sha256": signature, "records": records}, indent=None)
    print(f"Fold {fold} morphology {len(records)}/{len(rows)} in {elapsed:.1f}s", flush=True)


def _neighbors(train, index, queries):
    ids, similarities = search(index, queries, k=5)
    reports = train.set_index("ecg_id")["report"].to_dict()
    if not np.isin(ids, list(reports)).all():
        raise ValueError("FAISS neighbors must belong to Folds 1–8")
    return [[{"ecg_id": int(ecg_id), "similarity": float(similarity), "report": reports[ecg_id]}
             for ecg_id, similarity in zip(row, sims, strict=True)]
            for row, sims in zip(ids, similarities, strict=True)]


def extract_baselines(folds, phase1):
    from src.evaluation import load_frozen_checkpoint
    from src.phase1_models import load_model, verify_lock

    backbone = "xresnet1d101"
    model_lock = verify_lock()
    train = PTBXLDataset("train", columns=("ecg_id", "report")).metadata
    train_ids = train["ecg_id"].to_numpy()
    arrays = phase1.cache_arrays(backbone, "train")
    if not np.array_equal(train_ids, arrays["ecg_id"]):
        raise ValueError("Misaligned frozen training embeddings")
    global_index = build_train_index(arrays["global_feat"], train_ids, CACHE_DIR / "phase2_frozen_global_xresnet1d101.index")
    trace_index = CACHE_DIR / f"faiss_{backbone}.index"
    if not np.array_equal(np.sort(inspect_index(trace_index)["ids"]), np.sort(train_ids)):
        raise ValueError("TraceNet index must be train-only")
    model, checkpoint = load_frozen_checkpoint(frozen_path(backbone), "mps")
    thresholds = np.asarray(checkpoint["thresholds"])
    for fold in folds:
        split = "val" if fold == 9 else "test"
        dataset = PTBXLDataset(split, columns=("ecg_id",))
        arrays = phase1.cache_arrays(backbone, split)
        ids = dataset.metadata["ecg_id"].to_numpy()
        if not np.array_equal(arrays["ecg_id"], ids) or not (arrays["strat_fold"] == fold).all():
            raise ValueError(f"Frozen query identity mismatch on Fold {fold}")
        positives = arrays["probs"] >= thresholds
        grad = np.zeros((len(ids), len(SUPERCLASSES), len(LEAD_NAMES)), dtype=np.float32)
        # G2 consumes only predicted-disease attributions. No diagnostic labels are read.
        for start in range(0, len(ids), phase1.RECORD_BATCH):
            end = start + phase1.RECORD_BATCH
            pairs = np.argwhere(positives[start:end, 1:])
            if len(pairs):
                pairs[:, 1] += 1
                grad[start + pairs[:, 0], pairs[:, 1]] = phase1.gradient_scores(
                    model, phase1.rows_of_signals(dataset, start, end), pairs,
                    phase1.GRAD_METHODS[0], arrays["windows_sec"][start:end])
        order = phase1.ranked(grad)
        common = {"backbone": backbone, "query_fold": fold, "index_folds": list(range(1, 9)),
                  "class_order": SUPERCLASSES, "thresholds": dict(zip(SUPERCLASSES, thresholds.tolist(), strict=True))}
        records = [{"ecg_id": int(ecg_id), "classes": {
            name: {"probability": float(arrays["probs"][i, cls]), "positive": bool(positives[i, cls]),
                   "top_leads": [{"lead": LEAD_NAMES[lead], "score": float(grad[i, cls, lead])}
                                 for lead in order[i, cls, :4]] if cls and positives[i, cls] else []}
            for cls, name in enumerate(SUPERCLASSES)}, "neighbors": row}
            for i, (ecg_id, row) in enumerate(zip(ids, _neighbors(train, global_index, arrays["global_feat"]), strict=True))]
        phase1.write_json(CACHE_DIR / f"phase2_baseline_evidence_fold{fold}.json",
                          {**common, "checkpoint_sha256": file_hash(frozen_path(backbone)),
                           "attribution": phase1.GRAD_METHODS[0], "records": records}, indent=None)
        print(f"Fold {fold} baseline: {len(records)} records, {len(records) * 5} train neighbors", flush=True)

        if fold == 9:
            name = f"tracenet_{backbone}_full"
            tracer, _ = load_model(name, "mps")
            traced = phase1.predict_trace(tracer, dataset, {key: arrays[key] for key in FROZEN_KEYS})
            order = phase1.ranked(traced["lead_dist"])
            records = [{"ecg_id": int(ecg_id), "classes": {
                cls_name: {"probability": float(arrays["probs"][i, cls]), "positive": bool(positives[i, cls]),
                           "window_sec": arrays["windows_sec"][i, cls].tolist(),
                           "top_leads": [{"lead": LEAD_NAMES[lead], "score": float(traced["lead_dist"][i, cls, lead])}
                                         for lead in order[i, cls, :4]]}
                for cls, cls_name in enumerate(SUPERCLASSES)}, "neighbors": row}
                for i, (ecg_id, row) in enumerate(zip(ids, _neighbors(train, trace_index, traced["z"]), strict=True))]
            phase1.write_json(CACHE_DIR / f"phase1_evidence_{backbone}_fold9.json",
                              {**common, "signal_sample_rate_hz": 100, "record_seconds": 10.0,
                               "model_sha256": model_lock["checkpoints"][f"{name}.pt"], "records": records}, indent=None)
            print(f"Fold 9 TraceNet: {len(records)} records", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=(9, 10), action="append")
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument("--part", choices=("morph", "baseline", "all"), default="all")
    args = parser.parse_args()
    phase1 = import_module("scripts.04_eval_table1_table2")
    folds = args.fold or [9, 10]
    if args.part in ("morph", "all"):
        for fold in folds:
            extract_morph(fold, "val" if fold == 9 else "test", args.workers, phase1.write_json)
    if args.part in ("baseline", "all"):
        extract_baselines(folds, phase1)


if __name__ == "__main__":
    main()
