"""Frozen text retrieval probe; formal encoding/profiling/ranking require CUDA.

Real individual implicit-feedback evaluation, not a claim about pair enjoyment.
No training, no original LightGCN embeddings, and no playtime column is read.
CPU is used for I/O/tokenization/metadata vectorization, or a tiny --smoke only.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import html
import importlib.metadata
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
GENRES = ["Action", "Strategy", "RPG", "Simulation", "Sports", "Casual"]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def clean(value):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html.unescape(str(value)))).strip()


def parse_tags(value):
    try:
        result = ast.literal_eval(str(value))
    except (ValueError, SyntaxError):
        result = []
    return [clean(x).lower() for x in result] if isinstance(result, list) else []


def game_texts(games):
    return [f"Name: {clean(r.name)}. Tags: {', '.join(parse_tags(r.tags))}. Description: {clean(r.description)}"
            for r in games.itertuples(index=False)]


def select_cold(source_ids, protocol):
    keys = [hashlib.sha256(f"{protocol['protocol_id']}|{protocol['seed']}|{sid}".encode()).hexdigest()
            for sid in source_ids]
    count = int(len(keys) * protocol["cold_fraction"])
    return np.sort(np.argsort(np.asarray(keys), kind="stable")[:count]).astype(np.int64)


def load_data(data_root):
    data_root = Path(data_root)
    source = data_root / "dense_capped2000" / "interactions.npz"
    with np.load(source, allow_pickle=False) as z:
        shape = tuple(int(x) for x in z["shape"])
        ptr = z["indptr"].astype(np.int64)
        game = z["game_index"].astype(np.int64)
        split = z["positive_split"].copy()
    games = pd.read_csv(data_root / "games.csv.gz").fillna("")
    assert np.array_equal(games.game_index.to_numpy(), np.arange(shape[1]))
    assert games.source_game_id.is_unique and len(ptr) == shape[0] + 1
    assert ptr[0] == 0 and ptr[-1] == len(game) and len(game) == len(split)
    assert np.isin(split, [0, 1, 2, 3]).all() and game.min() >= 0 and game.max() < shape[1]
    row = np.repeat(np.arange(shape[0]), np.diff(ptr))
    return dict(shape=shape, ptr=ptr, game=game, split=split, row=row, games=games,
                source_hashes={"interactions.npz": sha256(source), "games.csv.gz": sha256(data_root / "games.csv.gz")})


def setup_masks(data, cold):
    cold_flag = np.zeros(data["shape"][1], dtype=bool)
    cold_flag[cold] = True
    profile = (data["split"] == 1) & ~cold_flag[data["game"]]
    candidate = ~np.isin(data["split"], [1, 2])
    test = data["split"] == 3
    data.update(cold_flag=cold_flag, profile_mask=profile, candidate_mask=candidate, test_mask=test,
                profile_counts=np.bincount(data["row"][profile], minlength=data["shape"][0]))
    assert not cold_flag[data["game"][profile]].any()
    assert (data["split"][profile] == 1).all()
    assert candidate[test].all()


def task_masks(data, task):
    truth = data["test_mask"].copy()
    allowed = data["candidate_mask"].copy()
    if task != "owned_test_all":
        truth &= data["cold_flag"][data["game"]]
    if task == "cold_only_catalog":
        allowed &= data["cold_flag"][data["game"]]
    return truth, allowed


def audit_data(data, protocol, cold):
    result = dict(users=data["shape"][0], catalog_games=data["shape"][1], ownership_edges=len(data["game"]),
                  cold_games=len(cold), warm_profile_edges=int(data["profile_mask"].sum()),
                  profile_cold_overlap=0, playtime_fields_read=False,
                  users_without_warm_profile=int((data["profile_counts"] == 0).sum()),
                  source_hashes=data["source_hashes"], tasks={})
    for task in protocol["tasks"]:
        truth, allowed = task_masks(data, task)
        counts = np.bincount(data["row"][truth & allowed], minlength=data["shape"][0])
        candidates = np.bincount(data["row"][allowed], minlength=data["shape"][0])
        eligible = (counts > 0) & (data["profile_counts"] > 0)
        result["tasks"][task] = dict(eligible_users=int(eligible.sum()), coverage=float(eligible.mean()),
            eligible_positive_edges=int(counts[eligible].sum()), users_without_eligible_positive=int((counts == 0).sum()),
            median_positives=float(np.median(counts[eligible])) if eligible.any() else None,
            median_candidates=float(np.median(candidates[eligible])) if eligible.any() else None,
            positive_outside_candidate_pool=int((truth & ~allowed).sum()))
    return result


def freeze(data, protocol, output):
    cold = select_cold(data["games"].source_game_id.astype(str).tolist(), protocol)
    setup_masks(data, cold)
    frozen = {"protocol": protocol, "source_hashes": data["source_hashes"], "cold_game_indices": cold.tolist(),
              "cold_source_game_ids": data["games"].iloc[cold].source_game_id.astype(str).tolist()}
    target = output / "frozen_split.json"
    if target.exists() and json.loads(target.read_text(encoding="utf-8")) != frozen:
        raise RuntimeError("Existing frozen split differs; use a separate output directory, never silently resample")
    if not target.exists():
        dump(target, frozen)
    audit = audit_data(data, protocol, cold)
    dump(output / "data_audit.json", audit)
    return audit


def text_dependencies(site):
    if site:
        sys.path.append(str(Path(site).resolve()))
        # This process uses text only. Old vision/audio CUDA binaries are irrelevant.
        for name in ("torchvision", "torchaudio", "librosa"):
            if name in sys.modules and sys.modules[name] is not None:
                raise RuntimeError(f"{name} was already imported before text-only isolation")
            sys.modules[name] = None


def local_model_manifest(method, protocol, args):
    spec = protocol["models"][method]
    folder = args.model_root / spec["repo"].split("/")[-1] / spec["revision"]
    manifest = folder / "download_manifest.json"
    if not manifest.exists():
        return None, None
    evidence = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if evidence["repo"] != spec["repo"] or evidence["revision"] != spec["revision"]:
        raise ValueError("Downloaded model manifest does not match the frozen protocol")
    for filename, expected in evidence["files"].items():
        if Path(filename).name != filename or sha256(folder / filename) != expected:
            raise ValueError(f"Model cache hash mismatch: {filename}")
    return folder, evidence


def text_embeddings(data, method, protocol, args, device):
    text_dependencies(args.dependency_site)
    from transformers import AutoModel, AutoTokenizer
    from transformers.utils import logging as transformers_logging
    transformers_logging.disable_progress_bar()
    spec = protocol["models"][method]
    local_folder, _ = local_model_manifest(method, protocol, args)
    if local_folder is None:
        if not args.allow_download:
            raise FileNotFoundError("Pinned local model manifest is absent; prefetch approved weights or pass --allow-download")
        from huggingface_hub import snapshot_download
        local_folder = args.model_root / spec["repo"].split("/")[-1] / spec["revision"]
        selected = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
                    "vocab.txt", "special_tokens_map.json", "sentence_bert_config.json", "README.md"]
        snapshot_download(spec["repo"], revision=spec["revision"], local_dir=str(local_folder),
                          cache_dir=str(args.hf_cache), allow_patterns=selected)
        hashes = {name: sha256(local_folder / name) for name in selected if (local_folder / name).exists()}
        if not {"config.json", "model.safetensors", "tokenizer.json"} <= hashes.keys():
            raise FileNotFoundError("Pinned model download is incomplete")
        dump(local_folder / "download_manifest.json", dict(repo=spec["repo"], revision=spec["revision"],
                                                          license=spec["license"], files=hashes))
        local_folder, _ = local_model_manifest(method, protocol, args)
    model_path = str(local_folder)
    settings = dict(local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(model_path, **settings)
    model, loading = AutoModel.from_pretrained(model_path, use_safetensors=True, output_loading_info=True, **settings)
    unexpected = set(loading.get("unexpected_keys", [])) - {"embeddings.position_ids"}
    if loading.get("missing_keys") or loading.get("mismatched_keys") or unexpected or loading.get("error_msgs"):
        raise RuntimeError(f"Unexpected pretrained weight mismatch: {loading}")
    model = model.float().to(device).eval().requires_grad_(False)
    texts = [spec["prefix"] + x for x in game_texts(data["games"])]
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(texts), protocol["encoder_batch_size"]):
            tokenized = tokenizer(texts[start:start + protocol["encoder_batch_size"]], padding=True,
                                  truncation=True, max_length=protocol["max_tokens"], return_tensors="pt")
            batch = {k: v.to(device) for k, v in tokenized.items()}
            states = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).to(states.dtype)
            pooled = (states * mask).sum(1) / mask.sum(1).clamp_min(1)
            chunks.append(F.normalize(pooled, dim=1).cpu().numpy())
            if start % (10 * protocol["encoder_batch_size"]) == 0:
                print(json.dumps({"method": method, "encoded": min(start + len(pooled), len(texts)), "total": len(texts)}), flush=True)
    del model
    return np.concatenate(chunks).astype(np.float32)


def item_embeddings(data, method, protocol, args, device):
    games = data["games"]
    if method in protocol["models"]:
        return text_embeddings(data, method, protocol, args, device)
    if method == "random":
        return np.random.default_rng(protocol["seed"]).normal(size=(len(games), protocol["random_dimension"])).astype(np.float32)
    if method == "genres":
        # Match the existing six public genre indicators and its Casual fallback.
        matrix = np.stack([games.genres.str.contains(g, regex=False).to_numpy() for g in GENRES], axis=1).astype(np.float32)
        matrix[matrix.sum(1) == 0, -1] = 1
        return matrix
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    warm = ~data["cold_flag"]
    if method == "tags":
        vectorizer = CountVectorizer(tokenizer=parse_tags, token_pattern=None, lowercase=False, binary=True, dtype=np.float32)
        texts = games.tags.to_numpy()
    elif method == "tfidf":
        vectorizer = TfidfVectorizer(max_features=protocol["tfidf_max_features"], ngram_range=(1, 1),
                                     min_df=2, sublinear_tf=True, dtype=np.float32)
        texts = np.asarray(game_texts(games))
    else:
        raise ValueError(f"Unknown method: {method}")
    vectorizer.fit(texts[warm])
    return vectorizer.transform(texts).toarray().astype(np.float32)


def profiles(data, vectors, device):
    mask = data["profile_mask"]
    indices = torch.tensor(np.stack([data["row"][mask], data["game"][mask]]), dtype=torch.long, device=device)
    weights = torch.ones(int(mask.sum()), dtype=torch.float32, device=device)
    history = torch.sparse_coo_tensor(indices, weights, data["shape"], device=device, check_invariants=True).coalesce()
    return F.normalize(torch.sparse.mm(history, vectors), dim=1)


def evaluate(data, embeddings, protocol, method, device):
    vectors = F.normalize(torch.as_tensor(embeddings, dtype=torch.float32, device=device), dim=1)
    user_vectors = profiles(data, vectors, device)
    rows = []
    metrics = {}
    for task in protocol["tasks"]:
        truth, allowed = task_masks(data, task)
        pool = sparse.csr_matrix((np.ones(int(allowed.sum()), dtype=bool),
                                 (data["row"][allowed], data["game"][allowed])), shape=data["shape"])
        truth_csr = sparse.csr_matrix((np.ones(int(truth.sum()), dtype=bool),
                                      (data["row"][truth], data["game"][truth])), shape=data["shape"])
        users = np.flatnonzero((np.diff(truth_csr.indptr) > 0) & (data["profile_counts"] > 0))
        current = []
        with torch.inference_mode():
            for start in range(0, len(users), protocol["ranking_batch_size"]):
                us = users[start:start + protocol["ranking_batch_size"]]
                scores = user_vectors[torch.as_tensor(us, device=device)] @ vectors.T
                valid = torch.as_tensor(pool[us].toarray(), device=device)
                scores.masked_fill_(~valid, -torch.inf)
                # Stable ties use ascending game_index, identical for all methods.
                top = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :max(protocol["k"])]
                finite = torch.isfinite(scores.gather(1, top)).cpu().numpy()
                top = top.cpu().numpy()
                for j, u in enumerate(us):
                    positive = truth_csr.indices[truth_csr.indptr[u]:truth_csr.indptr[u + 1]]
                    hit = np.isin(top[j], positive) & finite[j]
                    row = dict(method=method, task=task, user=int(u), positives=len(positive),
                               candidates=int(pool.indptr[u + 1] - pool.indptr[u]), profile_items=int(data["profile_counts"][u]))
                    for k in protocol["k"]:
                        discount = 1 / np.log2(np.arange(2, min(k, len(hit)) + 2))
                        ideal = (1 / np.log2(np.arange(2, min(k, len(positive)) + 2))).sum()
                        row[f"recall{k}"] = float(hit[:k].sum() / len(positive))
                        row[f"ndcg{k}"] = float(np.dot(hit[:k], discount) / ideal)
                    current.append(row)
        keys = [f"{m}{k}" for k in protocol["k"] for m in ("recall", "ndcg")]
        metrics[task] = {"users": len(current), **{k: float(np.mean([r[k] for r in current])) if current else None for k in keys}}
        rows.extend(current)
    return metrics, rows


def smoke(protocol):
    # Synthetic inputs only; no model downloads and no CUDA calls.
    data = dict(shape=(2, 5), game=np.array([0, 1, 2, 3, 4, 0, 2, 3]),
                split=np.array([1, 1, 3, 0, 2, 1, 3, 0]), row=np.array([0, 0, 0, 0, 0, 1, 1, 1]))
    setup_masks(data, np.array([1, 2]))
    assert data["profile_counts"].tolist() == [1, 1]
    embedding = np.array([[1, 0], [0, 1], [1, 0], [0, 1], [1, 0]], np.float32)
    metrics, rows = evaluate(data, embedding, protocol, "synthetic", "cpu")
    assert metrics["cold_positive_mixed_catalog"]["users"] == 2
    assert metrics["cold_positive_mixed_catalog"]["ndcg10"] == 1.0
    assert all(r["profile_items"] == 1 for r in rows)
    print(json.dumps({"CPU_smoke": "passed", "train_only_profile": True, "cold_profile_exclusion": True,
                      "candidate_mask_and_metrics": True, "GPU_executed": False}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT.parent / ".togetherplay_work/baseline/data")
    parser.add_argument("--protocol", type=Path, default=ROOT / "semantic_protocol.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results/semantic_coldstart")
    parser.add_argument("--hf-cache", type=Path, default=ROOT / "cache/huggingface")
    parser.add_argument("--model-root", type=Path, default=ROOT / "cache/models")
    parser.add_argument("--dependency-site", default="D:/local-qwen-project/.venv/Lib/site-packages")
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--allow-download", action="store_true", help="Explicitly allow fetching the pinned public model revision")
    parser.add_argument("--prepare-only", action="store_true", help="Read data and freeze/audit splits; do not encode or rank")
    parser.add_argument("--smoke", action="store_true", help="Tiny synthetic CPU structural check only")
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    if args.seed != 17 or protocol["seed"] != 17:
        raise ValueError("The user fixed every experiment to seed 17")
    torch.manual_seed(17)
    if args.smoke:
        smoke(protocol)
        return
    data = load_data(args.data_root)
    args.output.mkdir(parents=True, exist_ok=True)
    audit = freeze(data, protocol, args.output)
    print(json.dumps({"phase": "prepared", "audit": audit}, ensure_ascii=False), flush=True)
    if args.prepare_only:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Formal semantic experiments require CUDA. CPU is supported only with --smoke or --prepare-only")
    device = torch.device("cuda")
    torch.cuda.manual_seed_all(17)
    torch.backends.cuda.matmul.allow_tf32 = False
    methods = args.methods or protocol["methods"]
    allowed_methods = set(protocol["methods"]) | {protocol["optional_method"]}
    if not set(methods) <= allowed_methods:
        raise ValueError("Unknown method in --methods")
    for method in methods:
        start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        cache_key = hashlib.sha256(json.dumps({"protocol": protocol, "method": method,
            "sources": data["source_hashes"], "code": sha256(__file__)}, sort_keys=True).encode()).hexdigest()[:20]
        cached = args.output / f"embeddings_{method}_{cache_key}.npy"
        reused = cached.exists()
        if reused:
            embedding = np.load(cached, allow_pickle=False)
        else:
            embedding = item_embeddings(data, method, protocol, args, device)
            np.save(cached, embedding, allow_pickle=False)
        assert embedding.ndim == 2 and len(embedding) == data["shape"][1] and np.isfinite(embedding).all()
        metrics, rows = evaluate(data, embedding, protocol, method, device)
        torch.cuda.synchronize()
        result = dict(method=method, seed=17, device=str(device), gpu=torch.cuda.get_device_name(),
                      torch_runtime_version=torch.__version__, torch_module=torch.__file__,
                      dimensions=embedding.shape[1], cached=reused, embedding_sha256=sha256(cached),
                      embedding_file=str(cached.resolve()), embedding_row_order="row i corresponds to game_index i",
                      elapsed_seconds=time.perf_counter() - start, peak_gpu_mib=torch.cuda.max_memory_allocated() / 2**20,
                      protocol_sha256=sha256(args.protocol), code_sha256=sha256(__file__), source_hashes=data["source_hashes"],
                      metrics=metrics, versions={x: importlib.metadata.version(x) for x in ["torch", "numpy", "scipy", "scikit-learn"]})
        if method in protocol["models"]:
            result["text_dependencies"] = {x: importlib.metadata.version(x) for x in ["transformers", "tokenizers", "huggingface-hub", "safetensors"]}
            result["model"] = protocol["models"][method]
            _, result["downloaded_files"] = local_model_manifest(method, protocol, args)
        dump(args.output / f"{method}_result.json", result)
        if rows:
            with (args.output / f"{method}_per_user.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        del embedding


if __name__ == "__main__":
    main()
