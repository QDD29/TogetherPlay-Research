"""Read-only legacy data adapter and frozen, pre-action feature contract."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys

from .environment import ACTIONS, legal_actions

GENRES = ("Action", "Strategy", "RPG", "Simulation", "Sports", "Casual")
DATA_VERSION = "planb-context-v1"


def stable_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_contexts(path):
    path = Path(path)
    if path.is_dir():
        path = path / "contexts.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def pre_features(context, action):
    """Strict allowlist: no flattening, trace, acceptance, state, or label input."""
    if action not in ACTIONS:
        raise ValueError("unknown action")
    x = {}
    for role in ("u", "v"):
        p, m = context["personas"][role], context["pre_memory"][role]
        for key in ("interest", "fatigue", "trust", "coordination_tolerance"):
            x[f"{role}_{key}"] = float(p[key])
        for name in ("lead", "support", "flexible"):
            x[f"{role}_role_{name}"] = float(p["role_preference"] == name)
        for name in ("cautious", "balanced", "adventurous"):
            x[f"{role}_style_{name}"] = float(p["play_style"] == name)
        x[f"{role}_prefers_easy"] = float(p["preferred_difficulty"] == "easy")
        for slot in (0, 1, 2):
            x[f"{role}_available_{slot}"] = float(slot in p["availability"])
            x[f"{role}_occupied_{slot}"] = float(slot in context["rules"].get("occupied_slots", {}).get(role, []))
        x[f"{role}_memory_successes"] = float(m["successes"])
        x[f"{role}_memory_conflicts"] = float(m["conflicts"])
        for i, genre in enumerate(GENRES):
            x[f"{role}_train_genre_{genre}"] = float(context["train_profile"][role][i])
    for role in ("u", "v", "g"):
        emb = context["embeddings"][role]
        if len(emb) != 32:
            raise ValueError("frozen LightGCN contract requires 32 dimensions")
        for i, value in enumerate(emb):
            x[f"{role}_lightgcn_{i:02d}"] = float(value)
    tags = context["game"]["tags"].lower()
    for genre in GENRES:
        x[f"game_genre_{genre}"] = float(genre in context["game"]["genres"])
    for name, fragment in (("coop", "co-op"), ("pvp", "pvp"), ("difficult", "difficult"), ("casual", "casual")):
        x[f"game_tag_{name}"] = float(fragment in tags)
    for key in ("solo_allowed", "min_joint_players", "max_joint_players", "requires_complementary_roles"):
        x[f"rule_{key}"] = float(context["rules"][key])
    x["availability_overlap"] = float(len(set(context["personas"]["u"]["availability"]) & set(context["personas"]["v"]["availability"])))
    for name in ACTIONS:
        x[f"action_{name}"] = float(name == action)
    if not all(math.isfinite(v) for v in x.values()):
        raise ValueError("non-finite pre-action feature")
    return x


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def audit_contexts(contexts, markets):
    """Fail closed on split, completeness, or simultaneous-background violations."""
    by_id = {c["context_id"]: c for c in contexts}
    if len(by_id) != len(contexts):
        raise ValueError("duplicate context_id")
    pairsets = {s: {c["source_pair_index"] for c in contexts if c["split"] == s}
                for s in ("train", "validation", "test_A", "test_B")}
    if not pairsets["test_A"].issubset(pairsets["train"]):
        raise ValueError("test_A contains unseen training pairs")
    if (pairsets["train"] & pairsets["validation"] or pairsets["train"] & pairsets["test_B"]
            or pairsets["validation"] & pairsets["test_B"]):
        raise ValueError("held-out friendship leakage")
    covered = []
    for market in markets:
        user_state, pair_memory, roster = {}, {}, set()
        for cid in market["context_ids"]:
            c = by_id[cid]
            covered.append(cid)
            if c["market_id"] != market["market_id"] or c["split"] != market["split"]:
                raise ValueError("market/context split mismatch")
            for role in ("u", "v"):
                user = c[role]
                roster.add(user)
                state = {k: v for k, v in c["personas"][role].items() if k != "interest"}
                if user in user_state and user_state[user] != state:
                    raise ValueError("same market user has inconsistent persona/time state")
                user_state[user] = state
                key = (c["source_pair_index"], user)
                if key in pair_memory and pair_memory[key] != c["pre_memory"][role]:
                    raise ValueError("same market friendship has inconsistent pre-memory")
                pair_memory[key] = c["pre_memory"][role]
            if c["legal_actions"] != legal_actions(c):
                raise ValueError("incomplete legal action list")
            pre_features(c, "none")
        if sorted(roster) != market["roster"] or len(roster) != market["actual_n_users"]:
            raise ValueError("incorrect actual market denominator")
    if sorted(covered) != sorted(by_id):
        raise ValueError("market context coverage is not exactly once")
    return {"contexts": len(contexts), "markets": len(markets), "pair_counts": {s: len(v) for s, v in pairsets.items()},
            "users": len({c[r] for c in contexts for r in ("u", "v")}), "games": len({c["g"] for c in contexts}),
            "feature_count": len(pre_features(contexts[0], "none")), "passed": True}


def build_dataset(output_dir=None, source_root=None, seed=17, n_users=40, n_games=12):
    """Prepare 200 contexts without any training or teacher calls.

    Reads the legacy Dataset adapter; does not import its simulator or copy traits.
    Existing output files must match exactly, preventing silent cache invalidation.
    """
    import numpy as np
    project = Path(__file__).resolve().parents[1]
    source_root = Path(source_root or project.parent / ".togetherplay_work" / "baseline").resolve()
    output_dir = Path(output_dir or project / "data").resolve()
    if source_root == output_dir or source_root in output_dir.parents:
        raise ValueError("legacy source is read-only")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(source_root / "src"))
    try:
        Dataset = importlib.import_module("togetherplay.data").Dataset
        d = Dataset(source_root / "data")
    finally:
        sys.path.pop(0)
    rng = np.random.default_rng(seed)
    emb_path = source_root / "checkpoints" / "backbone" / "embeddings.npz"
    feature_path = source_root / "data" / "train_features.npz"
    embeddings = np.load(emb_path)
    frozen_features = np.load(feature_path)
    # Recompute train-only profiles and compare to frozen source before use.
    content = frozen_features["content"]
    profile = np.asarray(d.train @ content) / np.maximum(np.asarray(d.train.sum(axis=1)), 1)
    if not np.allclose(profile, frozen_features["profile"], atol=1e-6):
        raise ValueError("source genre profile violates train-only lineage")
    pairs = d.pairs.astype(int)
    adjacency = [set() for _ in range(d.n_users)]
    for u, v in pairs:
        adjacency[u].add(v)
        adjacency[v].add(u)
    # Connected greedy dense sample: deterministic tie order, seeded starting hub.
    hubs = sorted(range(d.n_users), key=lambda u: (-len(adjacency[u]), u))[:25]
    chosen = {int(hubs[int(rng.integers(len(hubs)))])}
    while len(chosen) < n_users:
        frontier = set().union(*(adjacency[u] for u in chosen)) - chosen
        if not frontier:
            raise ValueError("cannot construct requested connected subgraph")
        chosen.add(min(frontier, key=lambda u: (-len(adjacency[u] & chosen), -len(adjacency[u]), u)))
    users = sorted(map(int, chosen))
    pair_indices = [i for i, (u, v) in enumerate(pairs) if u in chosen and v in chosen]
    multiplayer = d.games.multiplayer_tag_proxy.fillna(False).to_numpy(dtype=bool)
    counts = np.zeros(d.n_games, dtype=int)
    for i in pair_indices:
        games = d.shared_games(i)
        counts[games[multiplayer[games]]] += 1
    games_selected = sorted(np.flatnonzero(counts).tolist(), key=lambda g: (-counts[g], g))[:n_games]
    selected_set = set(games_selected)
    pair_games = {i: sorted(set(map(int, d.shared_games(i))) & selected_set) for i in pair_indices}
    pools = {split: [i for i in pair_indices if d.pair_split[i] == split and pair_games[i]] for split in ("train", "validation", "test")}
    if any(len(pools[s]) < 4 for s in pools) or len(games_selected) != n_games:
        raise ValueError("insufficient real qualified pairs or multiplayer games")
    # Stratified traits are synthetic assumptions, independent of old simulator.
    trait_columns = {}
    for name in ("coordination_tolerance", "trust", "base_fatigue"):
        values = (np.arange(n_users) + .5) / n_users
        rng.shuffle(values)
        trait_columns[name] = dict(zip(users, values.tolist()))
    persona_cards = {}
    for index, user in enumerate(users):
        persona_cards[user] = {"anonymous_id": f"steam_anon_{user}",
            "favorite_genres": [GENRES[i] for i in np.argsort(-profile[user], kind="stable")[:2]],
            "play_style": ("cautious", "balanced", "adventurous")[index % 3],
            "role_preference": ("lead", "support", "flexible")[(index // 3) % 3],
            "coordination_tolerance": trait_columns["coordination_tolerance"][user],
            "trust": trait_columns["trust"][user],
            "preferred_difficulty": "easy" if index % 3 == 0 else "normal",
            "synthetic_fields": ["play_style", "role_preference", "coordination_tolerance", "trust", "preferred_difficulty", "fatigue", "availability"]}
    contexts, markets = [], []
    training_used = []
    for split, n_contexts in (("train", 120), ("validation", 24), ("test_A", 28), ("test_B", 28)):
        source_split = "train" if split in ("train", "test_A") else "validation" if split == "validation" else "test"
        pool = sorted(set(training_used)) if split == "test_A" else pools[source_split]
        order = rng.permutation(pool).tolist()
        for market_number in range(n_contexts // 4):
            market_id = f"{split}_market_{market_number:03d}"
            anchor_pair = order[market_number % len(order)]
            anchor = int(pairs[anchor_pair][market_number % 2])
            neighbor_pool = [i for i in pool if anchor in pairs[i]]
            picks = [anchor_pair] + [neighbor_pool[(market_number * 3 + k) % len(neighbor_pool)] for k in range(3)]
            market_contexts, roster = [], set()
            # Simultaneous alternatives share the same person-time snapshot.
            # Relationship memories may differ by friend, but never by game/action.
            market_personas, market_memories = {}, {}
            for user in sorted({int(user) for i in picks for user in pairs[i]}):
                p = dict(persona_cards[user])
                p["fatigue"] = float(np.clip(trait_columns["base_fatigue"][user] + rng.uniform(-.2, .2), 0, 1))
                p["availability"] = sorted(rng.choice(3, size=int(rng.integers(1, 4)), replace=False).tolist())
                market_personas[user] = p
            for pair_index in sorted(set(picks)):
                for user in map(int, pairs[pair_index]):
                    successes, conflicts = int(rng.integers(0, 5)), int(rng.integers(0, 4))
                    market_memories[(pair_index, user)] = {"successes": successes, "conflicts": conflicts,
                        "summary": f"Frozen synthetic history: {successes} successful sessions and {conflicts} conflicts with this friend.", "source": "synthetic_pre_action_not_real_steam_coplay"}
            for k, pair_index in enumerate(picks):
                u, v = map(int, pairs[pair_index])
                # Cover all selected games cyclically where eligible.
                options = pair_games[pair_index]
                g = options[(market_number * 4 + k) % len(options)]
                game = d.games.iloc[g]
                personas, memories = {}, {}
                for role, user in (("u", u), ("v", v)):
                    p = dict(market_personas[user])
                    raw_interest = float(np.dot(embeddings["users"][user], embeddings["games"][g]))
                    p["interest"] = 1 / (1 + math.exp(-max(-40, min(40, raw_interest))))
                    personas[role] = p
                    memories[role] = dict(market_memories[(pair_index, user)])
                c = {"version": DATA_VERSION, "split": split, "market_id": market_id, "u": u, "v": v, "g": g,
                     "source_pair_index": int(pair_index), "pair_split": source_split,
                     "snapshot_index": market_number * 4 + k, "seed": seed,
                     "game": {"game_index": g, "source_game_id": str(game.source_game_id), "name": str(game["name"]),
                              "genres": str(game.genres), "tags": str(game.tags), "multiplayer_evidence": True},
                     "rules": {"slots": [0, 1, 2], "slot_labels": ["20:00", "20:30", "21:00"],
                         "difficulties": ["easy", "normal"], "roles": ["support", "lead", "flexible"],
                         "ownership": {"u": True, "v": True}, "friendship": True, "multiplayer_evidence": True,
                         "solo_allowed": True, "min_joint_players": 2, "max_joint_players": 2,
                         "requires_complementary_roles": bool((market_number + k) % 2), "occupied_slots": {"u": [], "v": []},
                         "provenance": "Synthetic two-person session rules, not verified game server capacity; solo means individual matchmaking/practice activity."},
                     "personas": personas, "pre_memory": memories, "memory_version": "synthetic-frozen-v1",
                     "train_profile": {"u": profile[u].tolist(), "v": profile[v].tolist()},
                     "embeddings": {"u": embeddings["users"][u].tolist(), "v": embeddings["users"][v].tolist(), "g": embeddings["games"][g].tolist()}}
                c["persona_snapshot_id"] = stable_hash({"personas": personas, "pre_memory": memories})[:24]
                c["context_id"] = "ctx_" + stable_hash(c)[:24]
                c["legal_actions"] = legal_actions(c)
                contexts.append(c)
                market_contexts.append(c["context_id"])
                roster.update((u, v))
                if split == "train":
                    training_used.append(pair_index)
            markets.append({"market_id": market_id, "split": split, "roster": sorted(roster), "actual_n_users": len(roster),
                            "context_ids": market_contexts, "budget": max(2, len(roster) // 2),
                            "legal_actions_by_context": {c["context_id"]: c["legal_actions"] for c in contexts[-4:]}})
    # Freeze all files atomically at the content level; reruns cannot drift silently.
    audit_contexts(contexts, markets)
    for c in contexts:
        if not d.owned[c["u"], c["g"]] or not d.owned[c["v"], c["g"]]:
            raise ValueError("candidate contradicts real ownership")
    features = [{"context_id": c["context_id"], "action": a, "split": c["split"], "features": pre_features(c, a)} for c in contexts for a in c["legal_actions"]]
    source_paths = [source_root / "src" / "togetherplay" / "data.py", emb_path, feature_path,
                    source_root / "data" / "dense_capped2000" / "interactions.npz",
                    source_root / "data" / "dense_capped2000" / "friendships.csv.gz",
                    source_root / "data" / "dense_capped2000" / "pair_games.npz", source_root / "data" / "games.csv.gz"]
    metadata = {"version": DATA_VERSION, "seed": seed, "users": users, "n_users": len(users), "games": games_selected,
        "n_games": len(games_selected), "contexts": len(contexts), "action_rows": len(features), "markets": len(markets),
        "split_counts": {s: sum(c["split"] == s for c in contexts) for s in ("train", "validation", "test_A", "test_B")},
        "induced_pair_counts": {s: len(pools[s]) for s in pools}, "connected": True,
        "used_users": sorted({c[r] for c in contexts for r in ("u", "v")}),
        "used_games": sorted({c["g"] for c in contexts}), "feature_names": list(features[0]["features"]),
        "sources_sha256": {str(p): file_hash(p) for p in source_paths},
        "profile_lineage": "Recomputed from positive_split=1 only, matched frozen train_features profile within 1e-6",
        "embedding_lineage": "Unmodified original LightGCN 32D export; source backbone uses positive_split=1 graph and validation model selection",
        "synthetic_assumptions": ["Persona social attributes", "session availability/fatigue", "frozen memory", "two-person session rules", "experience scoring"],
        "exclusions": ["old simulator latent traits", "post-action traces", "acceptance", "state", "experience", "reward"],
        "interpretation": "Ownership + friendship is eligibility, not observed co-play; labels are single frozen synthetic outcomes."}
    payloads = {"contexts.jsonl": "".join(json.dumps(c, ensure_ascii=False, allow_nan=False) + "\n" for c in contexts),
                "features.jsonl": "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in features),
                "markets.json": json.dumps(markets, ensure_ascii=False, indent=2),
                "metadata.json": json.dumps(metadata, ensure_ascii=False, indent=2),
                "personas.json": json.dumps(persona_cards, ensure_ascii=False, indent=2)}
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, payload in payloads.items():
        destination = output_dir / name
        if destination.exists() and destination.read_text(encoding="utf-8") != payload:
            raise FileExistsError(f"frozen output changed: {destination}; choose a fresh output directory")
        destination.write_text(payload, encoding="utf-8")
    manifest = {name: file_hash(output_dir / name) for name in payloads}
    _write_json(output_dir / "manifest.json", manifest)
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir")
    parser.add_argument("--source-root")
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    print(json.dumps(build_dataset(args.output_dir, args.source_root, args.seed), ensure_ascii=False, indent=2))
