#!/usr/bin/env python3
"""Independently audit the recovered Steam dense cohort against source CSVs.

This script does not import the historical constructor or verifier. It checks
all selected ownership/playtime rows and all selected friendship candidates.
Only the selected dense_capped2000 cohort is source-reconciled; the release
manifest is checked for every file, including the two other cohort views.
"""
from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import json
import platform
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components


EXPECTED = {
    "users": 4372,
    "eligible_friend_pairs": 59199,
    "user_game_ownerships": 2932131,
    "friend_game_candidates": 4795762,
    "catalog_games": 34088,
}
MP_TAGS = {"Multiplayer", "Co-op", "Online Co-Op", "Online PvP"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def locate(sorted_ids: np.ndarray, ids: np.ndarray):
    positions = np.searchsorted(sorted_ids, ids)
    valid = positions < len(sorted_ids)
    valid[valid] &= sorted_ids[positions[valid]] == ids[valid]
    return positions, valid


def bitset(indices: np.ndarray, length: int) -> int:
    mask = np.zeros(length, dtype=np.uint8)
    mask[indices] = 1
    return int.from_bytes(np.packbits(mask, bitorder="little").tobytes(), "little")


def main():
    project = Path(__file__).resolve().parents[1]
    workspace = project.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=workspace / "recovered/nested/dense/dense_friends_dataset")
    parser.add_argument("--raw-root", type=Path, default=workspace / "recovered/nested/raw/hf")
    parser.add_argument("--source-archive", type=Path, default=workspace / "recovered/TogetherPlay_Delivery_2026-11-03/01_原始数据与来源/Steam好友行为数据.zip")
    parser.add_argument("--out", type=Path, default=project / "audit/data_restore.json")
    parser.add_argument("--inventory", type=Path, default=project / "audit/data_files.csv")
    args = parser.parse_args()
    start = time.perf_counter()
    checks = []

    def require(name, condition, count=1):
        passed = bool(condition)
        checks.append({"check": name, "status": "PASS" if passed else "FAIL", "items_checked": int(count)})
        if not passed:
            raise AssertionError(name)

    root, raw = args.dataset_root.resolve(), args.raw_root.resolve()
    data = root / "data/dense_capped2000"
    summary = json.loads((root / "audit/dataset_summary.json").read_text())
    cfg = json.loads((root / "configs/build.json").read_text())
    manifest = json.loads((root / "MANIFEST_SHA256.json").read_text())
    inventory = []
    for record in manifest:
        path = root / record["path"]
        actual = sha256(path)
        require(f"manifest:{record['path']}", actual == record["sha256"] and path.stat().st_size == record["bytes"])
    for kind, folder in [("dense_release", root), ("raw_source", raw)]:
        for path in sorted(folder.rglob("*")):
            if path.is_file() and not any(part.startswith(".") for part in path.relative_to(folder).parts):
                inventory.append({"group": kind, "path": str(path.relative_to(folder)), "bytes": path.stat().st_size, "sha256": sha256(path)})
    raw_archive_hash = sha256(args.source_archive)
    require("original_source_archive_sha256", raw_archive_hash == summary["source_sha256"])
    print("Release manifest and source archive verified", flush=True)

    users = pd.read_csv(data / "users.csv")
    friends = pd.read_csv(data / "friendships.csv.gz")
    games = pd.read_csv(root / "data/games.csv.gz", keep_default_na=False)
    mapping = pd.read_csv(root / "data/game_mapping.csv")
    master = pd.read_csv(root / "data/dense_full/users.csv")
    with np.load(data / "interactions.npz", allow_pickle=False) as z:
        arrays = {key: z[key] for key in z.files}
    with np.load(data / "pair_games.npz", allow_pickle=False) as z:
        pair_arrays = {key: z[key] for key in z.files}
    ptr, gi = arrays["indptr"], arrays["game_index"]
    forever, recent = arrays["playtime_forever"], arrays["playtime_2weeks"]
    labels, recent_valid = arrays["positive_split"], arrays["recent_playtime_valid"]
    ep, eg = pair_arrays["indptr"], pair_arrays["game_index"]
    n, m = len(users), len(games)
    counts = dict(users=n, eligible_friend_pairs=len(friends), user_game_ownerships=len(gi), friend_game_candidates=len(eg), catalog_games=m)
    for key, value in EXPECTED.items():
        require(f"historical_size:{key}", counts[key] == value, value)
    require("consecutive_user_indices", np.array_equal(users.user_index, np.arange(n)), n)
    require("unique_sorted_source_users", np.all(np.diff(users.source_user_id) > 0), n)
    require("source_to_master_mapping", np.array_equal(master.source_user_id.to_numpy()[users.master_user_index], users.source_user_id), n)
    require("consecutive_game_indices", np.array_equal(mapping.game_index, np.arange(m)), m)
    require("unique_sorted_source_games", np.all(np.diff(mapping.source_game_id) > 0), m)
    require("game_metadata_mapping", np.array_equal(mapping.source_game_id, games.source_game_id) and np.array_equal(games.game_index, mapping.game_index), m)
    require("interaction_shape", np.array_equal(arrays["shape"], [n, m]))
    require("interaction_pointer", len(ptr) == n + 1 and ptr[0] == 0 and ptr[-1] == len(gi) and np.all(np.diff(ptr) > 0), n + 1)
    require("interaction_index_bounds", (gi.min() >= 0) and (gi.max() < m), len(gi))
    require("aligned_interaction_arrays", all(len(arrays[k]) == len(gi) for k in ["playtime_forever", "playtime_2weeks", "positive_split", "recent_playtime_valid"]), len(gi))
    require("valid_positive_split_labels", np.isin(labels, [0, 1, 2, 3]).all(), len(gi))
    require("zero_playtime_exactly_split0", np.array_equal(labels == 0, forever == 0), len(gi))
    require("anomaly_flag_exact", np.array_equal(recent_valid, recent <= forever), len(gi))
    require("complete_libraries_under_cap", np.array_equal(np.diff(ptr), users.owned_games) and np.max(np.diff(ptr)) <= 2000, n)
    counts["unique_owned_games"] = int(np.unique(gi).size)
    counts["positive_split_counts"] = {str(k): int((labels == k).sum()) for k in range(4)}
    counts["recent_playtime_anomalies"] = int((~recent_valid).sum())
    visible_train_positive_counts = np.zeros(n, np.int32)
    mp = games.tags.map(lambda value: bool(set(ast.literal_eval(value)) & MP_TAGS)).to_numpy()
    require("multiplayer_proxy_matches_source_tags", np.array_equal(mp, games.multiplayer_tag_proxy.to_numpy()), m)
    mp_bits = bitset(np.flatnonzero(mp), m)
    ownership_bits = []
    recomputed_split = np.zeros(len(gi), np.uint8)
    for u in range(n):
        lo, hi = ptr[u:u + 2]
        idx = gi[lo:hi]
        require(f"unique_sorted_ownership:{u}", np.all(np.diff(idx) > 0), len(idx))
        ownership_bits.append(bitset(idx, m))
        pos = np.flatnonzero(forever[lo:hi] > 0) + lo
        require(f"positive_history:{u}", len(pos) == int(users.iloc[u].positive_games_audit_only) and len(pos) >= 10)
        rng = np.random.default_rng(np.random.SeedSequence([cfg["seed"], int(users.iloc[u].source_user_id)]))
        rng.shuffle(pos)
        nv = max(1, int(len(pos) * cfg["positive_history_split"][1]))
        nt = max(1, int(len(pos) * cfg["positive_history_split"][2]))
        recomputed_split[pos] = 1
        recomputed_split[pos[:nv]] = 2
        recomputed_split[pos[nv:nv + nt]] = 3
        visible_train_positive_counts[u] = int((labels[lo:hi] == 1).sum())
        require(f"every_user_has_each_positive_split:{u}", all(np.any(labels[lo:hi] == k) for k in (1, 2, 3)))
    require("deterministically_reconstructed_personal_splits", np.array_equal(recomputed_split, labels), len(gi))
    rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(ptr))
    ownership_keys = rows * m + gi
    training_keys = ownership_keys[labels == 1]
    withheld_keys = ownership_keys[(labels == 2) | (labels == 3)]
    require("no_personal_train_holdout_pair_overlap", np.intersect1d(training_keys, withheld_keys, assume_unique=True).size == 0, len(training_keys) + len(withheld_keys))
    require("no_zero_time_edges_in_training_graph", np.all(forever[labels == 1] > 0), len(training_keys))
    training_graph = sparse.csr_matrix((np.ones(len(training_keys), np.float32), (rows[labels == 1], gi[labels == 1])), shape=(n, m))
    require("train_graph_exactly_split1", training_graph.nnz == len(training_keys) and np.array_equal(np.diff(training_graph.indptr), visible_train_positive_counts), len(training_keys))

    u, v = friends.user_u.to_numpy(), friends.user_v.to_numpy()
    require("consecutive_friend_edge_indices", np.array_equal(friends.edge_index, np.arange(len(friends))), len(friends))
    require("friend_indices_canonical_without_self_loops", (u >= 0).all() and (v < n).all() and (u < v).all(), len(friends))
    edge_keys = u * n + v
    require("unique_friend_edges", len(np.unique(edge_keys)) == len(edge_keys), len(edge_keys))
    require("synthetic_flag_false", not friends.is_synthetic.any(), len(friends))
    require("valid_friend_split_labels", friends.pair_split.isin(["train", "validation", "test"]).all(), len(friends))
    require("pair_game_pointer", len(ep) == len(friends) + 1 and ep[0] == 0 and ep[-1] == len(eg), len(ep))
    require("pair_game_counts", np.array_equal(np.diff(ep), friends.shared_multiplayer_tag_games) and np.diff(ep).min() >= 5, len(friends))
    require("pair_game_indices", eg.min() >= 0 and eg.max() < m and mp[eg].all(), len(eg))
    incident = [[] for _ in range(n)]
    for e, (x, y) in enumerate(zip(u, v)):
        idx = eg[ep[e]:ep[e + 1]]
        require(f"candidate_set:{e}", np.all(np.diff(idx) > 0) and bitset(idx, m) == (ownership_bits[x] & ownership_bits[y] & mp_bits), len(idx))
        incident[x].append(e)
        incident[y].append(e)
    degree = np.bincount(np.r_[u, v], minlength=n)
    require("internal_degree_counts", np.array_equal(degree, users.eligible_friend_degree) and degree.min() >= 10, n)
    split_stats = {}
    for name, minimum in [("train", 4), ("validation", 2), ("test", 2)]:
        keep = friends.pair_split == name
        deg = np.bincount(np.r_[u[keep], v[keep]], minlength=n)
        require(f"friend_split_degree:{name}", np.array_equal(deg, users[f"{name}_friend_degree"]) and deg.min() >= minimum, n)
        split_stats[name] = {"pairs": int(keep.sum()), "minimum_degree": int(deg.min()), "mean_degree": float(deg.mean())}
    games_two = np.zeros(n, np.int32)
    max_partners = np.zeros(n, np.int32)
    for x in range(n):
        per_game = np.zeros(m, np.int32)
        for e in incident[x]:
            per_game[eg[ep[e]:ep[e + 1]]] += 1
        games_two[x] = int((per_game >= 2).sum())
        max_partners[x] = int(per_game.max())
    require("same_game_multiple_partner_counts", np.array_equal(games_two, users.games_with_2plus_friends) and np.array_equal(max_partners, users.max_friends_for_one_game), n)
    adjacency = sparse.csr_matrix((np.ones(2 * len(u), bool), (np.r_[u, v], np.r_[v, u])), shape=(n, n))
    components, component_labels = connected_components(adjacency, directed=False)
    counts.update(min_eligible_friends=int(degree.min()), mean_eligible_friends=float(degree.mean()), min_games_with_two_plus_friends=int(games_two.min()), connected_components=int(components), largest_component_users=int(np.bincount(component_labels).max()))
    print("Dense cohort structure, split reconstruction, and all candidate sets verified", flush=True)

    # Raw identities and catalog must use exactly the same namespace.
    raw_users = pd.concat([pd.read_csv(path) for path in sorted(raw.glob("*/users.csv"))], ignore_index=True)
    raw_uid = np.unique(raw_users.id.to_numpy(np.int64))
    raw_games = pd.concat([pd.read_csv(path, keep_default_na=False) for path in sorted(raw.glob("*/games.csv"))], ignore_index=True).sort_values("id").reset_index(drop=True)
    require("raw_user_namespace", np.isin(users.source_user_id, raw_uid).all(), n)
    require("raw_game_catalog_exact", raw_games.id.is_unique and np.array_equal(raw_games.id, mapping.source_game_id), m)
    raw_metadata = raw_games.rename(columns={"id": "source_game_id"})
    metadata_equal = all(raw_metadata[col].astype(str).equals(games[col].astype(str)) for col in raw_metadata.columns)
    require("raw_game_metadata_exact", metadata_equal, m)
    uid = users.source_user_id.to_numpy(np.int64)
    gid = mapping.source_game_id.to_numpy(np.int64)
    raw_forever = np.zeros(len(gi), np.int64)
    raw_recent = np.zeros(len(gi), np.int64)
    seen = np.zeros(len(gi), np.int32)
    raw_selected_rows = 0
    raw_interaction_rows = 0
    for path in sorted(raw.glob("*/users_games.csv")):
        for chunk in pd.read_csv(path, chunksize=250000, dtype=np.int64):
            raw_interaction_rows += len(chunk)
            local_u, valid_u = locate(uid, chunk.user_id.to_numpy())
            if not valid_u.any():
                continue
            local_g, valid_g = locate(gid, chunk.game_id.to_numpy()[valid_u])
            require(f"raw_games_known:{path.parent.name}:{raw_interaction_rows}", valid_g.all(), int(valid_u.sum()))
            keys = local_u[valid_u] * m + local_g
            positions, known = locate(ownership_keys, keys)
            require(f"raw_selected_ownership_present:{path.parent.name}:{raw_interaction_rows}", known.all(), len(keys))
            fv = chunk.playtime_forever.to_numpy()[valid_u]
            rv = chunk.playtime_2weeks.to_numpy()[valid_u]
            require(f"raw_playtime_nonnegative:{path.parent.name}:{raw_interaction_rows}", (fv >= 0).all() and (rv >= 0).all(), len(fv))
            np.maximum.at(raw_forever, positions, fv)
            np.maximum.at(raw_recent, positions, rv)
            np.add.at(seen, positions, 1)
            raw_selected_rows += len(positions)
        print(f"Source playtime reconciled: {path.parent.name}", flush=True)
    require("all_selected_ownerships_exist_in_raw_source", (seen > 0).all(), len(gi))
    require("all_selected_cumulative_playtimes_match_raw_max", np.array_equal(raw_forever, forever), len(gi))
    require("all_selected_recent_playtimes_match_raw_max", np.array_equal(raw_recent, recent), len(gi))

    directions = []
    raw_friend_rows = 0
    for path in sorted(raw.glob("*/friends.csv")):
        for chunk in pd.read_csv(path, chunksize=300000, dtype=np.int64):
            raw_friend_rows += len(chunk)
            x, valid_x = locate(uid, chunk.user1.to_numpy())
            y, valid_y = locate(uid, chunk.user2.to_numpy())
            take = valid_x & valid_y & (x != y)
            directions.append(x[take] * n + y[take])
    raw_directed = np.unique(np.concatenate(directions))
    raw_x, raw_y = raw_directed // n, raw_directed % n
    raw_undirected = np.unique(np.minimum(raw_x, raw_y) * n + np.maximum(raw_x, raw_y))
    require("all_friendships_have_raw_source_lineage", np.isin(edge_keys, raw_undirected).all(), len(edge_keys))
    both = np.isin(u * n + v, raw_directed) & np.isin(v * n + u, raw_directed)
    require("mutual_observation_flag_exact", np.array_equal(both, friends.observed_both_directions), len(friends))
    eligible_raw_edges = np.array([k for k in raw_undirected if (ownership_bits[k // n] & ownership_bits[k % n] & mp_bits).bit_count() >= 5], dtype=np.int64)
    require("all_eligible_raw_internal_friendships_retained", np.array_equal(np.sort(edge_keys), eligible_raw_edges), len(raw_undirected))
    print("All selected ownership/time values and friendship provenance verified", flush=True)

    all_adj = [set() for _ in range(n)]
    test_adj = [set() for _ in range(n)]
    for x, y, part in zip(u, v, friends.pair_split):
        all_adj[x].add(int(y)); all_adj[y].add(int(x))
        if part == "test":
            test_adj[x].add(int(y)); test_adj[y].add(int(x))
    markets = pd.read_csv(data / "constructed_markets.csv.gz")
    market_rows = []
    for mid, group in markets.groupby("market_id", sort=False):
        members = set(group.user_index)
        require(f"market_roster:{mid}", group.user_index.is_unique and int(group.is_focal_user.sum()) == 1 and group.user_index.between(0, n - 1).all(), len(group))
        active = test_adj if mid.startswith("neighborhood_test") else all_adj
        actual = np.array([len(active[x] & members) for x in group.user_index], np.int64)
        require(f"market_degrees:{mid}", np.array_equal(actual, group.eligible_partners_in_roster), len(group))
        scheme = mid.rsplit("_", 2)[0]
        market_rows.append({"scheme": scheme, "market_id": mid, "users": len(group), "two_plus": int((actual >= 2).sum()), "zero": int((actual == 0).sum())})
    market_frame = pd.DataFrame(market_rows)
    market_summary = []
    for scheme, group in market_frame.groupby("scheme", sort=False):
        market_summary.append({"scheme": scheme, "markets": len(group), "user_opportunities": int(group.users.sum()), "fraction_two_plus": float(group.two_plus.sum() / group.users.sum()), "fraction_zero": float(group.zero.sum() / group.users.sum())})

    out = {
        "status": "PASS",
        "audit_generated_utc": datetime.now(timezone.utc).isoformat(),
        "audit_scope": "Independent re-execution; all dense_capped2000 ownership/playtime rows, all friendship edges and all candidate sets reconciled against attached original Steam CSVs; all 49 dense release manifest entries checked.",
        "dataset_root": str(root), "raw_root": str(raw),
        "source_archive_sha256": raw_archive_hash,
        "dense_release_manifest_entries_verified": len(manifest),
        "counts": counts,
        "historical_expected_counts": EXPECTED,
        "friend_split_statistics": split_stats,
        "source_reconciliation": {
            "raw_unique_users": int(len(raw_uid)), "raw_user_rows": int(len(raw_users)),
            "raw_catalog_games": int(len(raw_games)), "raw_interaction_rows_scanned": raw_interaction_rows,
            "raw_friend_rows_scanned": raw_friend_rows,
            "selected_raw_interaction_rows": raw_selected_rows,
            "selected_duplicate_interaction_rows": int(raw_selected_rows - len(gi)),
            "selected_unique_ownership_rows_checked": len(gi),
            "playtime_reconciliation_is_full_cohort_not_sample": True,
            "selected_raw_internal_friendships": int(len(raw_undirected)),
            "eligible_friend_edges_checked": len(friends),
            "observed_both_directions": int(both.sum()),
            "observed_one_direction_only": int((~both).sum()),
            "time_aggregation": "maximum independently for cumulative and recent fields; never sum"
        },
        "training_graph": {"shape": [n, m], "edges": int(training_graph.nnz), "uses_positive_split": 1, "withheld_pair_overlap": 0, "zero_playtime_edges": 0, "split_seed": cfg["seed"], "is_temporal_split": False},
        "constructed_markets": market_summary,
        "schemas": {
            "users": list(users.columns), "friendships": list(friends.columns), "games": list(games.columns),
            "interactions": {k: {"shape": list(value.shape), "dtype": str(value.dtype)} for k, value in arrays.items()},
            "pair_games": {k: {"shape": list(value.shape), "dtype": str(value.dtype)} for k, value in pair_arrays.items()}
        },
        "boundaries": [
            "This is a social-dense conditional cohort, not a random representative sample of Steam.",
            "Friendship and ownership are real source records; co-ownership and multiplayer tags do not prove real joint play.",
            "Pair split, positive split, and market rosters are constructed; no genuine activity timestamp, invitation, joint participation, or satisfaction labels exist here.",
            "All ownerships may establish candidate eligibility, but only positive_split=1 may feed the LightGCN training graph or training-time preference summaries.",
            "The users.csv full-history positive_games_audit_only column is audit-only and must not be used as a training feature.",
            "The 31 recent-playtime anomalies preserve original values; recent_playtime_valid=False must be masked to missing for feature use.",
            "The source cohort-selection/core-building procedure was inspected, not rerun on the complete 79,314-user source in this audit.",
            "Other cohort views pass saved-manifest hash verification, but this script's new full raw-source reconciliation covers dense_capped2000 only."
        ],
        "check_groups_executed": len(checks),
        "check_groups_failed": 0,
        "check_details_file": "data_restore_checks.jsonl.gz",
        "elapsed_seconds": time.perf_counter() - start,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "environment": {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__, "pandas": pd.__version__}
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.inventory.parent.mkdir(parents=True, exist_ok=True)
    details_path = args.out.parent / "data_restore_checks.jsonl.gz"
    with details_path.open("wb") as stream:
        with gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as compressed:
            for check in checks:
                compressed.write((json.dumps(check, ensure_ascii=False) + "\n").encode("utf-8"))
    out["check_details_sha256"] = sha256(details_path)
    out["inventoried_files"] = {
        group: {"files": sum(item["group"] == group for item in inventory), "bytes": sum(item["bytes"] for item in inventory if item["group"] == group)}
        for group in ["dense_release", "raw_source"]
    }
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(inventory).to_csv(args.inventory, index=False)
    print(json.dumps({k: out[k] for k in ["status", "counts", "source_reconciliation", "check_groups_executed", "elapsed_seconds", "peak_rss_mib"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

# 核对实验数据
