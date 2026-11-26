"""Phase 1 isolation, loss wiring and saved-artifact checks without replaying Fold 10."""

import csv
from datetime import datetime
from importlib import import_module
import json

import numpy as np
import pandas as pd
import pytest
import torch
from torch.nn import functional as F

from src.causal_ablation import BACKBONES, CACHE_DIR, COUNTS, FINAL_RUN, FROZEN_KEYS, TABLES, cache_paths, physical_windows
from src.dataset import LEAD_NAMES, PTBXL_DIR, SUPERCLASSES, read_metadata, split_mask
from src.phase1_models import VARIANTS, load_model, verify_lock
from src.rag_index import inspect_index
from src.tracenet import LeadStem, TraceNet, contrastive_pairs, supervised_contrastive


experiment = import_module("scripts.04_eval_table1_table2")


def test_stem_zero_cross_lead_gradients():
    torch.set_num_threads(2)
    generator = torch.Generator().manual_seed(42)
    model = LeadStem()
    assert all(m.groups == 12 for m in model if isinstance(m, torch.nn.Conv1d))
    signals = torch.randn(2, 12, 1000, generator=generator, requires_grad=True)
    for training in (True, False):
        output = model.train(training)(signals)
        assert output.shape == (2, 12, 64, 32)
        for lead in range(12):
            probe = torch.randn(output[:, lead].shape, generator=generator)
            grad, = torch.autograd.grad((output[:, lead] * probe).sum(), signals, retain_graph=lead < 11)
            assert torch.count_nonzero(grad[:, lead]) > 0
            assert torch.count_nonzero(grad[:, :lead]) == torch.count_nonzero(grad[:, lead + 1:]) == 0


def test_auxiliary_loss_passes_through_lead_distribution():
    torch.manual_seed(42)
    model = TraceNet(256, 23)
    outputs = model(torch.randn(2, 12, 1000), {
        "class_temporal_map": torch.rand(2, 5, 32),
    }, auxiliary=True, retrieval=False)
    F.binary_cross_entropy_with_logits(outputs["subclass_logits"], torch.zeros(2, 23)).backward()
    assert torch.count_nonzero(model.lead_head.weight.grad) > 0


def test_contrastive_pairs_from_diagnostic_codes():
    codes = torch.tensor([[1., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.],
                          [0., 0., 0.], [0., 0., 0.], [0., 0., 0.]])
    # AMI, AMI, IMI, CLBBB, two pure normals, and MI without a known code.
    labels = torch.eye(5)[[1, 1, 1, 3, 0, 0, 1]]
    parents = torch.eye(4)[[0, 0, 2]]
    positive, hard, ambiguous, diagonal_mask = contrastive_pairs(codes, labels, parents)
    assert positive[0, 1] and positive[4, 5] and not positive.diag().any()
    assert hard[0, 2] and not hard[0, 3] and not hard[0, 1]
    assert ambiguous[0, 6] and not diagonal_mask.diag().any()
    z = F.normalize(torch.arange(1., 50.).reshape(7, 7), dim=1)
    assert supervised_contrastive(z, codes, labels, parents, 2.) > supervised_contrastive(z, codes, labels, parents, 1.)


def test_window_extension_preserves_width_at_edges():
    maps = np.zeros((1, 5, 32), dtype=np.float32)
    maps[0, [0, 1, 2], [0, 31, 16]] = 1
    np.testing.assert_array_equal(physical_windows(maps)[0], [
        [0, 1.25], [8.75, 10], [4.53125, 5.78125], [0, 10], [0, 10],
    ])


@pytest.fixture(scope="module")
def metadata():
    return read_metadata(columns=("ecg_id", "strat_fold", "benchmark_eligible", "report"))


@pytest.mark.parametrize("backbone", BACKBONES)
def test_index_train_only_and_evidence(backbone, metadata):
    source = pd.read_csv(PTBXL_DIR / "ptbxl_database.csv",
                         usecols=["ecg_id", "strat_fold"]).set_index("ecg_id")
    index = inspect_index(CACHE_DIR / f"faiss_{backbone}.index")
    ids = index["ids"]
    assert index["ntotal"] == COUNTS["train"] and index["dim"] == 128
    train = metadata.loc[split_mask(metadata, "train")].set_index("ecg_id")
    test_ids = metadata.loc[split_mask(metadata, "test"), "ecg_id"].tolist()
    np.testing.assert_array_equal(np.sort(ids), np.sort(train.index))
    assert source.loc[ids, "strat_fold"].between(1, 8).all()
    assert not np.intersect1d(ids, source.index[source["strat_fold"].isin([9, 10])]).size
    payload = json.loads((CACHE_DIR / f"phase1_evidence_{backbone}.json").read_text())
    rows = payload["records"]
    assert [row["ecg_id"] for row in rows] == test_ids
    for row in rows:
        assert tuple(row["classes"]) == SUPERCLASSES
        for values in row["classes"].values():
            start, end = values["window_sec"]
            assert 0 <= start < end <= 10 and end - start >= 1.25
            assert 0 <= values["probability"] <= 1
            assert len(values["top_leads"]) == 4
            assert {lead["lead"] for lead in values["top_leads"]} <= set(LEAD_NAMES)
            assert all(0 <= lead["score"] <= 1 for lead in values["top_leads"])
        assert len(row["neighbors"]) == 5
        assert len({neighbor["ecg_id"] for neighbor in row["neighbors"]}) == 5
        for neighbor in row["neighbors"]:
            assert -1.000001 <= neighbor["similarity"] <= 1.000001
            assert neighbor["report"] == train.loc[neighbor["ecg_id"], "report"]


@pytest.mark.parametrize("backbone,channels", (("xresnet1d101", 256), ("inception1d", 128)))
def test_complete_frozen_and_causal_cache(backbone, channels, metadata):
    paths = cache_paths(backbone)
    with np.load(paths[0]) as frozen, np.load(paths[1]) as causal:
        total = sum(COUNTS.values())
        for obj in (frozen, causal):
            assert obj["split_offsets"].tolist() == [0, 17104, 19259, 21422]
            for split, start, stop in zip(COUNTS, obj["split_offsets"][:-1], obj["split_offsets"][1:], strict=True):
                official = metadata.loc[split_mask(metadata, split)]
                np.testing.assert_array_equal(obj["ecg_id"][start:stop], official["ecg_id"])
                np.testing.assert_array_equal(obj["strat_fold"][start:stop], official["strat_fold"])
        for key, shape in zip(FROZEN_KEYS, ((total, 5), (total, 5), (total, channels), (total, 5, 32)), strict=True):
            values = frozen[key]
            assert values.shape == shape and values.dtype == np.float32 and np.isfinite(values).all()
        np.testing.assert_allclose(physical_windows(frozen["class_temporal_map"]), causal["windows_sec"], atol=0)
        drops = causal["causal_drops"]
        assert drops.shape == (total, 5, 12) and drops.dtype == np.float32 and np.isfinite(drops).all()
        assert (drops >= 0).all() and (drops <= frozen["probs"][..., None]).all()
        assert (np.diff(causal["windows_sec"], axis=-1) >= 1.25).all()


@pytest.mark.parametrize("name", tuple(VARIANTS))
def test_checkpoints_reload(name):
    model, checkpoint = load_model(name, "cpu")
    assert checkpoint["device"] == "mps" and checkpoint["seed"] == 42
    assert checkpoint["fit_records"] == 17104 and checkpoint["selection_records"] == 2155
    assert len(checkpoint["subclasses"]) == 23
    assert checkpoint["parameters"] == sum(param.numel() for param in model.parameters())
    for metrics in checkpoint["history"]:
        assert np.isfinite(list(metrics.values())).all()
    with torch.inference_mode():
        output = model(torch.zeros(2, 12, 1000), {
            "class_temporal_map": torch.zeros(2, 5, 32), "probs": torch.full((2, 5), 0.5),
            "global_feat": torch.zeros(2, checkpoint["global_dim"]),
        })
    assert output["z"].shape == (2, 128)
    torch.testing.assert_close(output["z"].norm(dim=1), torch.ones(2))
    if name.startswith("tracenet"):
        assert 2_000_000 <= checkpoint["parameters"] <= 3_000_000
        assert output["lead_dist"].shape == (2, 5, 12)
        torch.testing.assert_close(output["lead_dist"].sum(dim=-1), torch.ones(2, 5))


@pytest.mark.parametrize(("stem", "keys", "names"), (
    ("table1_lead_attribution", experiment.ATTRIBUTION_METRICS,
     (*experiment.GRAD_METHODS, experiment.CAUSAL, *experiment.TRACENET_METHODS, experiment.OURS, experiment.OURS)),
    ("table2_rag_retrieval", experiment.RETRIEVAL_METRICS,
     ("Random Retrieval", experiment.BASE_RETRIEVAL, experiment.METRIC, experiment.HARDNEG,
      experiment.FULL_RETRIEVAL, experiment.FULL_RETRIEVAL)),
))
def test_complete_finite_table_formats(stem, keys, names):
    complete = json.loads((FINAL_RUN / "complete.json").read_text())
    assert complete["test_records"] == 2163
    lock = verify_lock()
    access = json.loads((FINAL_RUN / "fold10_first_access.json").read_text())
    assert access["locked_at"] == lock["locked_at"] == complete["locked_at"]
    assert (datetime.fromisoformat(lock["locked_at"]) < datetime.fromisoformat(access["started_at"])
            < datetime.fromisoformat(complete["completed_at"]))
    group = TABLES / stem
    payload = json.loads(group.with_suffix(".json").read_text())
    assert payload["model_lock"] == lock
    assert payload["cohort"] == {**COUNTS, "test_localized": 853}
    assert all(not any(overlaps.values()) for overlaps in payload["overlap"].values())
    rows = payload["rows"]
    assert tuple(row["method"] for row in rows) == names
    assert [row["backbone"] for row in rows] == [BACKBONES[0]] * (len(names) - 1) + [BACKBONES[1]]
    with group.with_suffix(".csv").open(newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    tex = group.with_suffix(".tex").read_text()
    tex_rows = [line for line in tex.splitlines() if " & " in line][1:]
    assert len(rows) == len(csv_rows) == len(tex_rows)
    for row, csv_row, tex_row in zip(rows, csv_rows, tex_rows, strict=True):
        for key in ("backbone", "method"):
            assert row[key] == csv_row[key]
        values = [row[k] for k in keys]
        assert np.isfinite(values).all() and min(values) >= 0
        assert values == [float(csv_row[k]) for k in keys]
        assert [f"{value:.4f}" for value in values] == [
            token.strip() for token in tex_row[:-2].split(" & ")[2:]
        ]
        if stem.startswith("table1"):
            for name in ("deletion", "insertion"):
                curve = row[f"{name}_curve"]
                assert len(curve) == 13 and np.isfinite(curve).all()
                assert np.trapezoid(curve, dx=1 / 12) == pytest.approx(row[f"{name}_auc"])
            assert row["deletion_curve"][-1] == row["insertion_curve"][0]
            assert row["insertion_curve"][-1] == row["deletion_curve"][0]
        else:
            assert max(values) <= 1
