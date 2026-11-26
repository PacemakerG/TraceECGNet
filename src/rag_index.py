"""Exact FAISS retrieval using a worker isolated from the Torch OpenMP runtime."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def _call_worker(action, index_path, *, queries=None, ids=None, k=5):
    with TemporaryDirectory(dir=index_path.parent, prefix="faiss-") as scratch:
        request, response = Path(scratch) / "request.npz", Path(scratch) / "response.npz"
        if queries is not None:
            np.savez(request, vectors=queries, ids=ids if ids is not None else np.empty(0, dtype=np.int64))
        subprocess.run([
            sys.executable, "-m", "src.rag_index", action, str(index_path), str(request), str(response), str(k),
        ], cwd=ROOT, check=True)
        if response.exists():
            with np.load(response) as result:
                return {key: result[key] for key in result}


def build_train_index(values, ecg_ids, path):
    from src.causal_ablation import COUNTS
    from src.dataset import read_metadata, split_mask

    metadata = read_metadata(columns=("ecg_id", "strat_fold", "benchmark_eligible"))
    expected = metadata.loc[split_mask(metadata, "train"), "ecg_id"].to_numpy()
    ids = np.ascontiguousarray(ecg_ids, dtype=np.int64)
    if (ids.shape != (COUNTS["train"],) or len(values) != len(ids)
            or not np.array_equal(np.sort(ids), np.sort(expected))):
        raise ValueError("The index must contain each eligible Fold 1–8 ECG exactly once")
    _call_worker("build", path, queries=values, ids=ids)
    return path


def search(path, queries, k=5):
    result = _call_worker("search", path, queries=queries, k=k)
    return result["ids"], result["similarities"]


def inspect_index(path):
    return _call_worker("inspect", path)


def _embedding_array(values):
    array = np.array(values, dtype=np.float32, order="C", copy=True)
    if array.ndim != 2 or not np.isfinite(array).all() or (np.linalg.norm(array, axis=1) == 0).any():
        raise ValueError("FAISS requires finite, nonzero embedding rows")
    return array


def _worker():
    import faiss

    action, path, request, response, k = sys.argv[1:]
    path = Path(path)
    faiss.omp_set_num_threads(4)
    if action == "inspect":
        index = faiss.read_index(str(path))
        np.savez(response, ids=faiss.vector_to_array(index.id_map), ntotal=index.ntotal, dim=index.d)
        return
    with np.load(request) as data:
        embeddings = _embedding_array(data["vectors"])
        faiss.normalize_L2(embeddings)
        if action == "build":
            index = faiss.IndexIDMap2(faiss.IndexFlatIP(embeddings.shape[1]))
            index.add_with_ids(embeddings, data["ids"])
            temporary = path.with_suffix(".tmp.index")
            faiss.write_index(index, str(temporary))
            temporary.replace(path)
        elif action == "search":
            index = faiss.read_index(str(path))
            similarities, ids = index.search(embeddings, int(k))
            if (ids < 0).any() or not np.isfinite(similarities).all():
                raise ValueError("FAISS returned incomplete results")
            np.savez(response, ids=ids, similarities=similarities)
        else:
            raise ValueError(f"Unknown FAISS action {action}")


if __name__ == "__main__":
    _worker()
