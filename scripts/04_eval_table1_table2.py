"""Seal Phase 1 and evaluate the complete Fold 10 cohort exactly once."""

import csv
from datetime import datetime, timezone
try:
    import fcntl
except ImportError:
    fcntl = None
from importlib import import_module
import json
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.causal_ablation import (
    BACKBONES, CACHE_DIR, COUNTS, FINAL_RUN, FROZEN_KEYS, LEAD_BITS, LOCK, ROOT, TABLES,
    cache_paths, causal_drops, file_hash, frozen_path, masked_probabilities, physical_windows,
    sample_bounds, save_npz,
)
from src.dataset import LEAD_NAMES, PTBXL_DIR, PTBXLDataset, SUPERCLASSES, disjoint_groups, read_metadata, split_mask
from src.evaluation import load_frozen_checkpoint
from src.phase1_models import VARIANTS, checkpoint_hashes, input_hashes, load_model, protocol_hashes, verify_lock
from src.rag_index import build_train_index, search


FULL = {name: f"tracenet_{name}_full" for name in BACKBONES}
GRAD_METHODS = ("1D Input×Grad (Grad-CAM proxy)", "Vanilla IG (16-step)", "Window-Gated IG (16-step)")
CAUSAL = "Pure Window Causal Ablation"
OURS = "TraceNet (Ours Full)"
TRACENET_METHODS = {
    "TraceNet w/o L_sub": "tracenet_xresnet1d101_wo_sub",
    "TraceNet w/o L_causal": "tracenet_xresnet1d101_wo_causal",
}
METRIC = "Simple Metric MLP + FAISS"
HARDNEG = "TraceNet 128-d (w/o Hard-Neg Weighting)"
FULL_RETRIEVAL = "TraceNet 128-d (Ours Full)"
BASE_RETRIEVAL = "Frozen XResNet1d101 Global Feature + FAISS"
FORWARD_BATCH, RECORD_BATCH, GRAD_BATCH = 128, 64, 64
WARMUP, REPEATS = 5, 10
SUBCLASS_COLUMNS = lambda c: c.startswith("subclass_")
MASK_ALL = int(LEAD_BITS.sum())
ATTRIBUTION_METRICS = (
    "deletion_auc", "insertion_auc", "precision_at_3", "recall_at_4", "any_hit_at_3",
    "ms_per_sample_batch_1", "ms_per_sample_batch_64",
)
RETRIEVAL_METRICS = (
    "recall_at_1_all", "recall_at_3_all", "recall_at_5_all",
    "recall_at_1_localized", "recall_at_3_localized", "recall_at_5_localized",
    "territory_match_at_3", "same_superclass_cross_territory_confusion_at_3",
)


def select_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sync_device(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def write_json(path, value, indent=2):
    pending = path.with_suffix(".tmp.json")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=indent, allow_nan=False) + "\n")
    pending.replace(path)


def cache_arrays(backbone, split):
    arrays = {}
    for path in cache_paths(backbone, split):
        with np.load(path) as archive:
            if archive["backbone_sha256"].item() != file_hash(frozen_path(backbone)):
                raise ValueError(f"Stale frozen outputs: {path}")
            if "ecg_id" in arrays and any(not np.array_equal(arrays[key], archive[key])
                                        for key in ("ecg_id", "strat_fold")):
                raise ValueError(f"Misaligned cache: {path}")
            arrays.update({key: archive[key] for key in archive if key != "backbone_sha256"})
    if len(arrays["ecg_id"]) != COUNTS[split]:
        raise ValueError(f"Unexpected cohort size for {split}")
    return arrays


def publish_full_caches(backbone, by_split):
    all_folds = [by_split[split] for split in ("train", "val", "test")]
    identity = {
        "backbone_sha256": file_hash(frozen_path(backbone)), "split_order": np.array(("train", "val", "test")),
        "split_offsets": np.concatenate(([0], np.cumsum(list(COUNTS.values())))),
        "ecg_id": np.concatenate([arr["ecg_id"] for arr in all_folds]),
        "strat_fold": np.concatenate([arr["strat_fold"] for arr in all_folds]),
    }
    first, second = cache_paths(backbone)
    save_npz(first, **identity, **{key: np.concatenate([arr[key] for arr in all_folds]) for key in FROZEN_KEYS})
    save_npz(second, **identity, **{
        key: np.concatenate([arr[key] for arr in all_folds]) for key in ("windows_sec", "causal_drops")
    }, unique_masks=np.array([arr["unique_masks"].item() for arr in all_folds]),
        elapsed_seconds=np.array([arr["elapsed_seconds"].item() for arr in all_folds]))


def rows_of_signals(dataset, start, end, device):
    indices = dataset.rows[start:end]
    return torch.from_numpy((dataset.signals[indices] - dataset.mean) / dataset.std).to(device)


@torch.inference_mode()
def predict_trace(model, dataset, arrays, device):
    result = {}
    for start in range(0, len(dataset), RECORD_BATCH):
        end = start + RECORD_BATCH
        signals = rows_of_signals(dataset, start, end, device)
        frozen = {key: torch.from_numpy(arrays[key][start:end]).to(device) for key in FROZEN_KEYS}
        for key, tensor in model(signals, frozen).items():
            result.setdefault(key, []).append(tensor.cpu().numpy())
    return {key: np.concatenate(values) for key, values in result.items()}


def gradient_scores(model, signals, pairs, mode, windows):
    """Compute absolute time-integrated logit attributions per selected record/class."""
    steps = 1 if mode == GRAD_METHODS[0] else 16
    # Midpoint quadrature for IG and a single derivative at x for Input×Grad.
    alphas = (torch.arange(steps, device=signals.device, dtype=torch.float32) + 0.5) / steps
    if steps == 1:
        alphas.fill_(1)
    rows, classes = torch.as_tensor(pairs.astype(np.int32), device=signals.device).unbind(1)
    inputs = signals.index_select(0, rows)
    delta = inputs
    if mode == GRAD_METHODS[2]:
        bounds = torch.as_tensor(sample_bounds(windows[pairs[:, 0], pairs[:, 1]]), device=signals.device)
        ticks = torch.arange(1000, device=signals.device, dtype=torch.int32)
        inside = (ticks >= bounds[:, :1]) & (ticks < bounds[:, 1:])
        delta = inputs * inside[:, None, :]
    base = inputs - delta
    gradient = torch.zeros_like(delta)
    positions = torch.arange(len(pairs) * steps, device=signals.device, dtype=torch.int32)
    for position in positions.split(GRAD_BATCH):
        pair_index, step_index = position // steps, position % steps
        x = (base[pair_index] + alphas[step_index, None, None] * delta[pair_index]).requires_grad_()
        selected = model(x).gather(1, classes[pair_index, None].long()).sum()
        grad, = torch.autograd.grad(selected, x)
        # Hooks or parameter gradients are unnecessary for these frozen models.
        gradient.index_add_(0, pair_index, grad)
    return (delta * gradient / steps).abs().sum(dim=-1).detach().cpu().numpy()


def rank_baselines(model, dataset, windows, required, device):
    result = {name: np.zeros((len(dataset), 5, 12), dtype=np.float32) for name in GRAD_METHODS}
    for start in range(0, len(dataset), RECORD_BATCH):
        end = start + RECORD_BATCH
        pairs = np.argwhere(required[start:end])
        if len(pairs):
            signals = rows_of_signals(dataset, start, end, device)
            for mode, scores in result.items():
                scores[start + pairs[:, 0], pairs[:, 1]] = gradient_scores(
                    model, signals, pairs, mode, windows[start:end],
                )
        if (start // RECORD_BATCH) % 10 == 0:
            print(f"gradient baselines: {min(end, len(dataset))}/{len(dataset)}", flush=True)
    return result


def ranked(scores):
    # Ties follow official lead order.
    return np.argsort(-scores, axis=-1, kind="stable")


def curves(model, dataset, arrays, pairs, orders, device):
    samples = sample_bounds(arrays["windows_sec"])
    probabilities = arrays["probs"]
    totals = np.zeros((len(orders), 2, 13), dtype=np.float64)
    forward_count = 0
    for start in range(0, len(dataset), RECORD_BATCH):
        end = start + RECORD_BATCH
        pair_block = pairs[(pairs[:, 0] >= start) & (pairs[:, 0] < end)]
        if not len(pair_block):
            continue
        rows, classes = pair_block.T
        lead_rankings = np.stack([order[rows, classes] for order in orders])
        zeros = np.zeros(lead_rankings.shape[:-1] + (1,), dtype=np.int32)
        deletion = np.concatenate((zeros, np.bitwise_or.accumulate(LEAD_BITS[lead_rankings], axis=-1)), axis=-1)
        masks = np.stack((deletion, MASK_ALL ^ deletion), axis=1)
        left, right = samples[rows, classes].T
        requests = np.stack((
            np.broadcast_to(rows[:, None] - start, masks.shape),
            np.broadcast_to(left[:, None], masks.shape),
            np.broadcast_to(right[:, None], masks.shape),
            masks,
        ), axis=-1).astype(np.int32)
        unique, inverse = np.unique(requests.reshape(-1, 4), axis=0, return_inverse=True)
        unchanged = unique[:, 3] == 0
        predicted = np.empty((len(unique), 5), dtype=np.float32)
        predicted[unchanged] = probabilities[unique[unchanged, 0] + start]
        predicted[~unchanged] = masked_probabilities(model, rows_of_signals(dataset, start, end, device),
                                                    unique[~unchanged], FORWARD_BATCH)
        forward_count += int((~unchanged).sum())
        totals += predicted[inverse.reshape(masks.shape), classes[:, None]].sum(axis=2, dtype=np.float64)
        if (start // RECORD_BATCH) % 10 == 0:
            print(f"intervention curves: {min(end, len(dataset))}/{len(dataset)}", flush=True)
    return totals / len(pairs), forward_count


def gold_reference(train_metadata, test_metadata):
    config = json.loads((ROOT / "configs/anatomical_leads.json").read_text())
    statements = pd.read_csv(PTBXL_DIR / "scp_statements.csv", index_col=0)
    code_parents = statements["diagnostic_class"].to_dict()
    compound = {
        "Anteroseptal": ("Anterior", "Septal"),
        "Anterolateral": ("Anterior", "Lateral"),
        "Inferolateral": ("Inferior", "Lateral"),
        "Inferoposterior": ("Inferior", "Posterior"),
        "Inferoposterolateral": ("Inferior", "Posterior", "Lateral"),
    }
    mappings = {
        code: (SUPERCLASSES.index(code_parents[code]), compound.get(group["name"], (group["name"],)),
               [LEAD_NAMES.index(s) for s in group["leads"]])
        for group in config["groups"] for code in group["codes"]
    }

    def translate(metadata):
        targets = np.zeros((len(metadata), 5, 12), dtype=bool)
        territories = []
        for row, codes in enumerate(metadata["scp_diagnostic_codes"]):
            by_class = {}
            for code, score in json.loads(codes).items():
                if code in mappings and score >= config["likelihood_min"]:
                    cls, territory, leads = mappings[code]
                    targets[row, cls, leads] = True
                    by_class.setdefault(cls, set()).update(territory)
            territories.append(by_class)
        return targets, territories

    test_leads, test_regions = translate(test_metadata)
    _, train_regions = translate(train_metadata)
    return test_leads, test_regions, train_regions


def localization_metrics(order, gold):
    rows, classes = np.nonzero(gold.any(axis=-1))
    relevant = gold[rows, classes]
    hits = np.take_along_axis(relevant, order[rows, classes], axis=-1)
    metrics = np.column_stack((
        hits[:, :3].mean(axis=1),
        hits[:, :4].sum(axis=1) / relevant.sum(axis=1),
        hits[:, :3].any(axis=1),
    ))
    unique_rows, counts = np.unique(rows, return_counts=True)
    per_record = np.column_stack([
        np.bincount(rows, weights=col, minlength=len(gold))[unique_rows] / counts for col in metrics.T
    ])
    return per_record.mean(axis=0).tolist()


def attribution_latency(label, model, tracer, dataset, selected_rows, device):
    def run(signals):
        with torch.inference_mode():
            frozen = model.forward_standardized(signals)
        if tracer is not None:
            with torch.inference_mode():
                tracer(signals, frozen, retrieval=False)["lead_dist"].cpu()
        elif label in GRAD_METHODS:
            windows = physical_windows(frozen["class_temporal_map"].cpu().numpy()) if label == GRAD_METHODS[2] else None
            pairs = np.argwhere(np.ones((len(signals), 5), dtype=bool))
            gradient_scores(model, signals, pairs, label, windows)
        else:
            windows = physical_windows(frozen["class_temporal_map"].cpu().numpy())
            causal_drops(model, signals, frozen["probs"].cpu().numpy(), windows, FORWARD_BATCH, pad_final=False)

    means = []
    for size in (1, 64):
        rows = dataset.rows[selected_rows[:size]]
        batch = torch.from_numpy((dataset.signals[rows] - dataset.mean) / dataset.std).to(device)
        for _ in range(WARMUP):
            run(batch)
        sync_device(device)
        start = time.perf_counter()
        for _ in range(REPEATS):
            run(batch)
            sync_device(device)
        means.append((time.perf_counter() - start) * 1000 / (REPEATS * size))
    return means


def attribution_results(backbone, dataset, arrays, gold, model, thresholds, models, trace_predictions, device):
    abnormal = arrays["probs"] >= np.asarray(thresholds)
    abnormal[:, 0] = False
    pairs = np.argwhere(abnormal)
    score = {}
    matching_tracers = {OURS: models[FULL[backbone]]}
    if backbone == BACKBONES[0]:
        score.update(rank_baselines(model, dataset, arrays["windows_sec"], abnormal | gold.any(axis=-1), device))
        score[CAUSAL] = arrays["causal_drops"]
        matching_tracers = {**{label: models[tag] for label, tag in TRACENET_METHODS.items()}, **matching_tracers}
        for label, tag in TRACENET_METHODS.items():
            score[label] = predict_trace(models[tag], dataset, arrays, device)["lead_dist"]
    score[OURS] = trace_predictions["lead_dist"]
    orders = {method: ranked(values) for method, values in score.items()}
    avg_curves, forwards = curves(model, dataset, arrays, pairs, list(orders.values()), device)
    outputs = []
    latency_rows = np.random.default_rng(42).choice(len(dataset), size=64, replace=False)
    for idx, (method, order) in enumerate(orders.items()):
        del_auc, ins_auc = np.trapezoid(avg_curves[idx], dx=1 / 12, axis=1).tolist()
        loc = localization_metrics(order, gold)
        times = attribution_latency(method, model, matching_tracers.get(method), dataset, latency_rows, device)
        row = {"backbone": backbone, "method": method,
               **dict(zip(ATTRIBUTION_METRICS, (del_auc, ins_auc, *loc, *times), strict=True))}
        row.update(deletion_curve=avg_curves[idx, 0].tolist(), insertion_curve=avg_curves[idx, 1].tolist())
        outputs.append(row)
        print(f"attribution {backbone}: {json.dumps(row, ensure_ascii=False)}", flush=True)
    return outputs, {
        "positive_abnormal_pairs": len(pairs), "records_with_positive_abnormal": int(abnormal.any(axis=1).sum()),
        "pairs_by_class": dict(zip(SUPERCLASSES, abnormal.sum(axis=0).tolist(), strict=True)),
        "fold9_probability_thresholds": dict(zip(SUPERCLASSES, thresholds, strict=True)),
        "unique_nonidentity_curve_interventions": forwards,
    }


def retrieval_metrics(train, test, retrieved, test_regions, train_regions):
    columns = [col for col in train if SUBCLASS_COLUMNS(col)]
    id_rows = pd.Index(train["ecg_id"]).get_indexer(retrieved.ravel()).reshape(retrieved.shape)
    if (id_rows < 0).any():
        raise ValueError("Retrieval returned an ECG outside Folds 1–8")
    query_labels = test[columns].to_numpy(dtype=bool)
    neighbor_labels = train[columns].to_numpy(dtype=bool)[id_rows]
    localized = np.array([bool(region) for region in test_regions])
    n_labels = query_labels.sum(axis=1)
    if (n_labels == 0).any():
        raise ValueError("A query is missing its fine-grained labels")
    scores = {}
    for k in (1, 3, 5):
        recall = (neighbor_labels[:, :k].any(axis=1) & query_labels).sum(axis=1) / n_labels
        scores[f"recall_at_{k}_all"] = float(recall.mean())
        scores[f"recall_at_{k}_localized"] = float(recall[localized].mean())
    matches = same_class = mismatches = unresolved = 0
    train_labels = train[list(SUPERCLASSES)].to_numpy(dtype=bool)
    for query in np.flatnonzero(localized):
        gold = test_regions[query]
        for neighbor in id_rows[query, :3]:
            other = train_regions[neighbor]
            match = any(territories & other.get(cls, set()) for cls, territories in gold.items())
            matches += match
            shared = {cls for cls in gold if train_labels[neighbor, cls]}
            if shared:
                same_class += 1
                comparable = any(cls in other for cls in shared)
                mismatches += comparable and not match
                unresolved += not comparable
    scores.update(
        territory_match_at_3=matches / (3 * int(localized.sum())),
        same_superclass_cross_territory_confusion_at_3=mismatches / same_class,
        territory_match_pairs=int(matches), same_superclass_pairs=int(same_class),
        cross_territory_pairs=int(mismatches), same_superclass_unknown_territory=int(unresolved),
        cross_territory_confusion_at_3_known_only=mismatches / (same_class - unresolved),
    )
    return scores


def build_indexes(backbone, train_dataset, arrays, models, scratch, device):
    train_ids = train_dataset.metadata["ecg_id"].to_numpy()
    if not np.array_equal(train_ids, arrays["ecg_id"]):
        raise ValueError("Training embeddings are not aligned to ECG identifiers")
    index = build_train_index(predict_trace(models[FULL[backbone]], train_dataset, arrays, device)["z"], train_ids,
                              CACHE_DIR / f"faiss_{backbone}.index")
    indexes = {FULL_RETRIEVAL: index}
    if backbone == BACKBONES[0]:
        indexes[BASE_RETRIEVAL] = build_train_index(arrays["global_feat"], train_ids, scratch / "global.index")
        for label, model_name in ((METRIC, "metric_mlp_xresnet1d101"), (HARDNEG, "tracenet_xresnet1d101_wo_hardneg")):
            indexes[label] = build_train_index(predict_trace(models[model_name], train_dataset, arrays, device)["z"],
                                               train_ids, scratch / f"{model_name}.index")
    return indexes


def evidence(backbone, train, ids, arrays, output, neighbors, similarities, thresholds):
    report_for_id = train.set_index("ecg_id")["report"].to_dict()
    order = ranked(output["lead_dist"])
    records = []
    for row, ecg_id in enumerate(ids):
        classes = {}
        for cls, name in enumerate(SUPERCLASSES):
            classes[name] = {
                "probability": float(arrays["probs"][row, cls]),
                "positive": bool(arrays["probs"][row, cls] >= thresholds[cls]),
                "window_sec": arrays["windows_sec"][row, cls].tolist(),
                "top_leads": [
                    {"lead": LEAD_NAMES[lead], "score": float(output["lead_dist"][row, cls, lead])}
                    for lead in order[row, cls, :4]
                ],
            }
        records.append({
            "ecg_id": int(ecg_id), "classes": classes,
            "neighbors": [
                {"ecg_id": int(neighbor), "similarity": float(similarity), "report": report_for_id[neighbor]}
                for neighbor, similarity in zip(neighbors[row], similarities[row], strict=True)
            ],
        })
    write_json(CACHE_DIR / f"phase1_evidence_{backbone}.json", {
        "backbone": backbone, "query_fold": 10, "index_folds": list(range(1, 9)),
        "class_order": SUPERCLASSES, "record_seconds": 10.0, "signal_sample_rate_hz": 100,
        "model_sha256": verify_lock()["checkpoints"][f"{FULL[backbone]}.pt"],
        "records": records,
    }, indent=None)


def run_retrieval(backbone, train, test, dataset, arrays, full, indexes, regions, thresholds, models, device):
    embeddings = {FULL_RETRIEVAL: full["z"]}
    if backbone == BACKBONES[0]:
        embeddings = {
            BASE_RETRIEVAL: arrays["global_feat"],
            METRIC: predict_trace(models["metric_mlp_xresnet1d101"], dataset, arrays, device)["z"],
            HARDNEG: predict_trace(models["tracenet_xresnet1d101_wo_hardneg"], dataset, arrays, device)["z"],
            **embeddings,
        }
    neighbors, full_neighbors, full_sims = {}, None, None
    if backbone == BACKBONES[0]:
        rng = np.random.default_rng(42)
        ids = train["ecg_id"].to_numpy()
        neighbors["Random Retrieval"] = np.stack([rng.choice(ids, 5, replace=False) for _ in range(len(test))])
    for method, values in embeddings.items():
        ids, sims = search(indexes[method], values, 5)
        neighbors[method] = ids
        if method == FULL_RETRIEVAL:
            full_neighbors, full_sims = ids, sims
    evidence(backbone, train, arrays["ecg_id"], arrays, full, full_neighbors, full_sims, thresholds)
    rows = []
    for method, ids in neighbors.items():
        row = {"backbone": backbone, "method": method, **retrieval_metrics(train, test, ids, *regions)}
        rows.append(row)
        print(f"retrieval {backbone}: {json.dumps(row, ensure_ascii=False)}", flush=True)
    return rows


TABLE1_HEADINGS = ("Deletion AUC", "Insertion AUC", "P@3", "R@4", "Hit@3", "ms (1)", "ms (64)")
TABLE2_HEADINGS = ("R@1", "R@3", "R@5", "Loc. R@1", "Loc. R@3", "Loc. R@5", "Territory@3", "Confusion@3")


def write_tables(stem, rows, keys, headings, metadata, caption):
    TABLES.mkdir(exist_ok=True)
    base = TABLES / stem
    write_json(base.with_suffix(".json"), {**metadata, "rows": rows})
    columns = ("backbone", "method", *keys)
    pending = base.with_suffix(".tmp.csv")
    with pending.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(base.with_suffix(".csv"))

    escape = str.maketrans({"_": r"\_", "&": r"\&", "%": r"\%", "×": r"$\times$"})
    line_break = r" \\"
    body = [" & ".join(("Backbone", "Method", *headings)) + line_break, r"\hline"]
    for row in rows:
        labels = [row[name].translate(escape) for name in ("backbone", "method")]
        values = [f"{row[name]:.4f}" for name in keys]
        body.append(" & ".join(labels + values) + line_break)
    tex = [
        r"\begin{table*}[t]", r"\centering", r"\scriptsize", f"\\caption{{{caption}}}",
        f"\\label{{tab:{stem.replace('_', '-')}}}", r"\begin{tabular}{ll" + "r" * len(keys) + "}",
        r"\hline", *body, r"\hline", r"\end{tabular}", r"\end{table*}", "",
    ]
    pending = base.with_suffix(".tmp.tex")
    pending.write_text("\n".join(tex))
    pending.replace(base.with_suffix(".tex"))


def describe_runtime(device):
    if device == "cuda":
        chip = torch.cuda.get_device_name(0)
    elif device == "mps":
        try:
            chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        except Exception:
            chip = platform.processor() or platform.machine()
    else:
        chip = platform.processor() or platform.machine()
    return {"torch": str(torch.__version__), "python": platform.python_version(),
            "chip": chip, "device": device, "dtype": "float32"}


def evaluate(scratch):
    complete = FINAL_RUN / "complete.json"
    if complete.exists():
        verify_lock()
        print("Fold 10 run already complete; metric and evidence files are unchanged.")
        return
    device = select_device()
    torch.set_num_threads(2)
    if LOCK.exists():
        verify_lock()
    models = {name: load_model(name, device)[0] for name in VARIANTS}
    train_archive = {name: cache_arrays(name, "train") for name in BACKBONES}
    val_archive = {name: cache_arrays(name, "val") for name in BACKBONES}
    runtime = describe_runtime(device)
    if not LOCK.exists():
        write_json(LOCK, {
            "locked_at": datetime.now(timezone.utc).isoformat(),
            "checkpoints": checkpoint_hashes(), "protocol": protocol_hashes(), "inputs": input_hashes(),
            "runtime": runtime,
            "fit_folds": list(range(1, 9)), "selection_fold": 9, "final_fold": 10,
        })
    lock = verify_lock()
    if lock["runtime"] != runtime:
        raise ValueError("Final-run runtime differs from the sealed runtime")
    print(f"All eight weight files locked at {lock['locked_at']} on {runtime['chip']} ({device})", flush=True)
    columns = {"ecg_id", "report", "scp_diagnostic_codes", "patient_id", "strat_fold",
               "benchmark_eligible", "signal_index", "sha256_100hz", "sha256_500hz_dat", *SUPERCLASSES}
    include = lambda col: col in columns or SUBCLASS_COLUMNS(col)
    train_dataset = PTBXLDataset("train", columns=include)
    indexes = {name: build_indexes(name, train_dataset, train_archive[name], models, scratch, device) for name in BACKBONES}
    print("Both Train-only indexes saved", flush=True)

    first_access = FINAL_RUN / "fold10_first_access.json"
    if not first_access.exists():
        write_json(first_access, {"started_at": datetime.now(timezone.utc).isoformat(),
                                  "locked_at": lock["locked_at"]})
    metadata = read_metadata(columns=include)
    overlap = {"patient_id": disjoint_groups(metadata, "patient_id")}
    cohort = metadata.loc[metadata["benchmark_eligible"]]
    overlap.update({key: disjoint_groups(cohort, key) for key in ("sha256_100hz", "sha256_500hz_dat")})
    train = train_dataset.metadata
    test_dataset = PTBXLDataset("test", columns=include)
    test = test_dataset.metadata
    ids = test["ecg_id"].to_numpy()
    if len(ids) != COUNTS["test"]:
        raise ValueError("Fold 10 cohort mismatch")
    gold, test_regions, train_regions = gold_reference(train, test)
    localized = gold.any(axis=(1, 2))
    if localized.sum() != 853:
        raise ValueError("Fold 10 anatomical subset mismatch")
    common = {
        "cohort": {**COUNTS, "test_localized": int(localized.sum())},
        "overlap": overlap, "runtime": runtime, "model_lock": lock,
    }
    attribution, retrieval, details = [], [], {}
    for backbone in BACKBONES:
        state_path = FINAL_RUN / f"{backbone}_metrics.json"
        if state_path.exists():
            state = json.loads(state_path.read_text())
        else:
            cache = import_module("scripts.02_cache_causal_targets")
            cache.cache_split(backbone, "test", FORWARD_BATCH, RECORD_BATCH, committed_test=True, device=device)
            test_arrays = cache_arrays(backbone, "test")
            if not np.array_equal(test_arrays["ecg_id"], ids) or not (test_arrays["strat_fold"] == 10).all():
                raise ValueError("Fold 10 identity mismatch")
            publish_full_caches(backbone, {
                "train": train_archive[backbone], "val": val_archive[backbone], "test": test_arrays,
            })
            model, checkpoint = load_frozen_checkpoint(frozen_path(backbone), device)
            thresholds = checkpoint["thresholds"]
            full = predict_trace(models[FULL[backbone]], test_dataset, test_arrays, device)
            retrieval_rows = run_retrieval(
                backbone, train, test, test_dataset, test_arrays, full, indexes[backbone],
                (test_regions, train_regions), thresholds, models, device,
            )
            attribution_rows, counts = attribution_results(
                backbone, test_dataset, test_arrays, gold, model, thresholds, models, full, device,
            )
            state = {"attribution": attribution_rows, "retrieval": retrieval_rows, "counts": counts}
            write_json(state_path, state)
        attribution.extend(state["attribution"])
        retrieval.extend(state["retrieval"])
        details[backbone] = state["counts"]

    write_tables("table1_lead_attribution", attribution, ATTRIBUTION_METRICS, TABLE1_HEADINGS, {
        **common, "backbones": details,
        "localization_pairs": int(gold.any(axis=-1).sum()),
        "protocol": {
            "curves": "Macro-average over locked predicted-positive abnormal pairs, raw probabilities, normalized trapezoids.",
            "localization": "Union of mapped lead sets per ground-truth superclass, average classes within each localized record.",
            "gradients": "Logit gradient with L1 time reduction and 16 IG midpoints. Window IG keeps the outside signal intact.",
            "latency": f"All five class attributions including frozen forward, standardized inputs already on {device.upper()}, CPU result.",
            "latency_warmup": WARMUP, "latency_repeats": REPEATS, "latency_seed": 42,
        },
    }, "Fold 10 lead attribution. Latency is milliseconds per ECG at batch sizes 1 and 64.")
    write_tables("table2_rag_retrieval", retrieval, RETRIEVAL_METRICS, TABLE2_HEADINGS, {
        **common, "protocol": {
            "recall": "Per-query fraction of official diagnostic subclasses covered by the union of Top-k neighbors.",
            "territory": "Fraction of Top-3 neighbors with overlap in at least one documented query territory within its superclass. Compound infarct territories are decomposed.",
            "confusion": "Documented disjoint territories among neighbors sharing a localized query superclass. Unknown territories remain in the denominator and are reported separately.",
        },
    }, "Fold 10 ECG-to-ECG retrieval from the 17,104 training ECGs.")
    verify_lock()
    write_json(complete, {
        "locked_at": lock["locked_at"], "completed_at": datetime.now(timezone.utc).isoformat(),
        "table_rows": {"attribution": len(attribution), "retrieval": len(retrieval)},
        "test_records": len(ids),
    })


def main():
    FINAL_RUN.mkdir(exist_ok=True)
    with (FINAL_RUN / "process.lock").open("a") as guard:
        if fcntl is not None:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with TemporaryDirectory(dir=FINAL_RUN, prefix="indexes-") as scratch:
            evaluate(Path(scratch))


if __name__ == "__main__":
    main()
