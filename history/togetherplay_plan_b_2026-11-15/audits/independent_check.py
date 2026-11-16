"""Read-only independent arithmetic/provenance audit, no inference or model loading.

Run after generation, cache replay and training: python -B audits/independent_check.py
Only this audit's JSON report is written. An incomplete pipeline exits 2, failure 1.
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from planb.data import pre_features
from planb.teacher import decision_schema

ACTION_COST = {"none": 0., "personal": .025, "invite_u": .033, "invite_v": .033,
               "independent": .050, "linked": .062}
EXPOSURE = {"none": 0, "personal": 1, "invite_u": 1, "invite_v": 1, "independent": 2, "linked": 2}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def lines(path):
    return [json.loads(s) for s in Path(path).read_text(encoding="utf-8-sig").splitlines() if s.strip()]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def close(actual, expected, message):
    check(math.isfinite(float(actual)) and math.isclose(float(actual), float(expected), rel_tol=1e-7, abs_tol=1e-8),
          f"{message}: {actual!r} != {expected!r}")


def independent_settlement(context, action, decisions):
    """Separate code path: explicit state, participant components and net arithmetic."""
    by_role = {d["role"]: d for d in decisions}
    check(len(by_role) == len(decisions), "duplicate decision roles")
    rules = context["rules"]
    contacted = () if action == "none" else ("u",) if action == "personal" else ("u", "v")
    participating = set()
    for role in contacted:
        decision = by_role.get(role)
        if (decision and decision["decision"] == "accept" and rules["ownership"][role]
                and decision["slot"] in context["personas"][role]["availability"]
                and decision["slot"] not in rules.get("occupied_slots", {}).get(role, [])):
            participating.add(role)
    if action.startswith("invite_"):
        inviter = action[-1]
        if inviter not in participating:
            participating.clear()
    joint = False
    if participating == {"u", "v"} and action in {"linked", "invite_u", "invite_v"}:
        u, v = by_role["u"], by_role["v"]
        joint = (rules["min_joint_players"] <= 2 <= rules["max_joint_players"]
                 and u["slot"] == v["slot"] and u["difficulty"] == v["difficulty"])
        if rules.get("requires_complementary_roles"):
            roles = {u["role_choice"], v["role_choice"]}
            joint = joint and ("flexible" in roles or roles == {"lead", "support"})
    if not joint and not rules["solo_allowed"]:
        participating.clear()
    state = 4 if joint else 3 if len(participating) == 2 else 1 if "u" in participating else 2 if "v" in participating else 0
    components, experiences = {}, {}
    for role in ("u", "v"):
        if role not in participating:
            components[role] = experiences[role] = None
            continue
        p, d = context["personas"][role], by_role[role]
        rolefit = 1.0 if (p["role_preference"] == d["role_choice"] or "flexible" in (p["role_preference"], d["role_choice"])) else .4
        challenge = 1.0 if p["preferred_difficulty"] == d["difficulty"] else .6
        components[role] = {"G": .5 * p["interest"] + .25 * rolefit + .25 * challenge,
                            "A": d["preference_satisfaction"],
                            "C": 1.0 if joint else .5 if action in {"linked", "invite_u", "invite_v"} else .8}
        c = components[role]
        experiences[role] = .5 * c["G"] + .3 * c["A"] + .2 * c["C"]
    net = sum(experiences[r] - .35 for r in participating) - ACTION_COST[action]
    return state, components, experiences, participating, net


def fit_hash(rows, names):
    stable = [{"context_id": r["context_id"], "action": r["action"], "y": r["y"],
               "X_pre": {n: float(r["X_pre"][n]) for n in names}} for r in rows]
    # Student hashes default ASCII serialization, unlike canonical teacher hashing.
    return hashlib.sha256(json.dumps(stable, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def exhaustive_oracle(market, labels):
    """Independent enumeration of the four-context market (at most 6**4 choices)."""
    groups = [[r for (cid, _), r in labels.items() if cid == context]
              for context in market["context_ids"]]
    best = 0.0

    def visit(index, occupied, used, utility):
        nonlocal best
        if index == len(groups):
            best = max(best, utility)
            return
        for r in groups[index]:
            action = r["action"]
            reserve = set() if action == "none" else {r["u"]} if action == "personal" else {r["u"], r["v"]}
            cost = EXPOSURE[action]
            if not reserve & occupied and used + cost <= market["budget"]:
                visit(index + 1, occupied | reserve, used + cost, utility + r["y"])

    visit(0, set(), 0, 0.)
    return best


def audit(root):
    contexts = lines(root / "data/contexts.jsonl")
    labels = lines(root / "labels/actions.jsonl")
    markets = read(root / "data/markets.json")
    context_by_id = {c["context_id"]: c for c in contexts}
    label_by_key = {(r["context_id"], r["action"]): r for r in labels}
    check(len(contexts) == 200 and len(context_by_id) == 200, "expected 200 unique contexts")
    check(len(labels) == 1200 and len(label_by_key) == 1200, "expected 1200 unique action rows")
    groups, pairs = defaultdict(set), defaultdict(set)
    for context in contexts:
        cid, split = context["context_id"], context["split"]
        groups[split].add(cid)
        pairs[split].add(tuple(sorted((context["u"], context["v"]))))
        expected = {(cid, a) for a in context["legal_actions"]}
        actual = {key for key in label_by_key if key[0] == cid}
        check(expected == actual, f"incomplete action group {cid}")
    for s, ids in groups.items():
        for t, other in groups.items():
            if s != t:
                check(not ids & other, "context split leakage")
    check(pairs["test_A"] <= pairs["train"], "test_A must use seen train pairs")
    for s, t in (("train", "validation"), ("train", "test_B"), ("validation", "test_B")):
        check(not pairs[s] & pairs[t], f"held-out pair leak {s}/{t}")
    generation = read(root / "audits/generation.json")
    replay = read(root / "audits/cache_replay.json")
    for report in (generation, replay):
        check(report["status"] == "PASS" and report["seed"] == 17, "generation/replay incomplete")
        check(report["context_file_sha256"] == file_hash(root / "data/contexts.jsonl"), "frozen context checksum drift")
        check(report["labels_sha256"] == file_hash(root / "labels/actions.jsonl"), "frozen labels checksum drift")
    check(replay["teacher_metrics"]["calls"] == 0, "cache replay issued new teacher calls")

    cache_path = root / "cache/teacher/teacher.sqlite3"
    cache = {}
    # URI mode=ro forbids all writes; no FrozenCache constructor or provider call.
    with sqlite3.connect(cache_path.as_uri() + "?mode=ro", uri=True) as db:
        for kind, key, status, payload, checksum in db.execute("SELECT kind,key,status,payload,checksum FROM entries"):
            if payload is not None:
                check(hashlib.sha256(payload.encode()).hexdigest() == checksum, f"cache checksum mismatch {kind}/{key}")
                cache[(kind, key)] = (status, json.loads(payload))
    used_calls = set()
    for r in labels:
        c = context_by_id[r["context_id"]]
        for key in ("split", "market_id", "u", "v", "g"):
            check(r[key] == c[key], f"row/context metadata mismatch {key}")
        check(r["X_pre"] == pre_features(c, r["action"]), "X_pre recomputation differs")
        check(r["snapshot_hash"] == digest(c), "action snapshot hash differs")
        trace = read(root / "labels/traces" / (r["trace_key"] + ".json"))
        check(trace["status"] == "valid", "invalid trace used as label")
        check(trace["context_id"] == r["context_id"] and trace["action"] == r["action"], "trace key/action mismatch")
        check(trace["snapshot_hash"] == digest(c), "trace snapshot differs")
        check(trace["fingerprint"]["seed"] == 17, "teacher seed is not 17")
        check(trace["teacher_fingerprint"] == digest(trace["fingerprint"]) == generation["teacher_fingerprint"], "teacher fingerprint drift")
        key = digest({"snapshot": c, "action": r["action"], "fingerprint": trace["fingerprint"], "schema": decision_schema(c)})
        check(key == trace["cache_key"] == r["trace_key"], "action cache key mismatch")
        check(cache[("action", key)] == ("complete", trace), "cached trace differs from recorded trace")
        final = {}
        for round_ in trace["rounds"]:
            check(round_["round"] in (1, 2), "more than two negotiation rounds")
            for attempt in round_["attempts"]:
                call_key = attempt["call_key"]
                used_calls.add(call_key)
                status, cached = cache[("call", call_key)]
                check(status == "complete" and digest(cached["request"]) == call_key, "cached call key mismatch")
                for k, value in cached["response"].items():
                    check(attempt[k] == value, "trace response differs from frozen call")
            decision = round_["decision"]
            check(decision is not None, "invalid decision in valid trace")
            raw = json.loads(round_["attempts"][-1]["raw"])
            check(decision == {"role": round_["role"], **raw}, "parsed final decision differs from raw teacher response")
            final[round_["role"]] = decision
        check(list(final.values()) == trace["final_decisions"], "final decisions do not match last round")
        state, components, experience, participating, net = independent_settlement(c, r["action"], trace["final_decisions"])
        check(state == r["state"], "independent final state differs")
        check(r["exposure_units"] == EXPOSURE[r["action"]], "exposure units differ")
        close(r["cost"], ACTION_COST[r["action"]], "action cost")
        for role in ("u", "v"):
            check(r["feedback_mask"][role] == (role in participating), "participant feedback mask differs")
            if role not in participating:
                check(r["experiences"][role] is None and r["components"][role] is None, "nonparticipant assigned experience")
            else:
                for component in ("G", "A", "C"):
                    close(r["components"][role][component], components[role][component], "experience component")
                close(r["experiences"][role], experience[role], "experience arithmetic")
        close(r["y"], net, "net y: outside option charged only for participants")
        if r["action"] == "none":
            check(net == 0 and not participating, "none must be exactly zero")

    market_by_id = {m["market_id"]: m for m in markets}
    for m in markets:
        check(len(set(m["roster"])) == m["actual_n_users"], "market denominator differs from roster")
        users, frozen_persona, memories = set(), {}, {}
        for cid in m["context_ids"]:
            c = context_by_id[cid]
            check(c["market_id"] == m["market_id"] and c["split"] == m["split"], "market membership differs")
            check(m["legal_actions_by_context"][cid] == c["legal_actions"], "declared legal action table differs")
            for role in ("u", "v"):
                u = c[role]
                users.add(u)
                # Interest varies with candidate game; all other persona state is shared.
                p = {k: v for k, v in c["personas"][role].items() if k != "interest"}
                check(frozen_persona.setdefault(u, p) == p, "market user persona state inconsistent")
                memory_key = (tuple(sorted((c["u"], c["v"]))), u)
                check(memories.setdefault(memory_key, c["pre_memory"][role]) == c["pre_memory"][role], "market pair memory inconsistent")
        check(users == set(m["roster"]), "market actual roster is not context union")

    experiments = read(root / "configs/experiments.json")
    protocol = read(root / "results/training_protocol.json")
    check(protocol["experiments"] == experiments and protocol["seed"] == 17, "experiment protocol drift")
    check(protocol["labels_sha256"] == file_hash(root / "labels/actions.jsonl"), "fit label provenance mismatch")
    for filename, expected in protocol["code_sha256"].items():
        check(file_hash(root / "planb" / filename) == expected, "core code changed after protocol freeze")
    check(len(experiments["variants"]) == 7, "expected exactly seven predeclared GPU variants")
    train_rows = [r for r in labels if r["split"] == "train"]
    validation_rows = [r for r in labels if r["split"] == "validation"]
    test_keys = {k for k, r in label_by_key.items() if r["split"] in ("test_A", "test_B")}
    variants, allocation_counts = {}, Counter()
    for name in experiments["variants"]:
        dest = root / "results" / name
        p, complete = read(dest / "provenance.json"), read(dest / "complete.json")
        check(p["seed"] == 17 and p["config"]["seed"] == 17, "student seed mismatch")
        for key, value in {**experiments["common"], **experiments["variants"][name]}.items():
            check(p["config"][key] == value, "variant configuration differs from predeclared protocol")
        check(p["device"].startswith("cuda") and p["config"]["device"].startswith("cuda"), "formal training was not CUDA")
        check(p["cpu_smoke_only"] is False and p["test_labels_used_in_fit"] is False, "formal fit/test provenance invalid")
        check(p["gpu"] and p["peak_cuda_memory_bytes"] > 0, "missing GPU training evidence")
        check(p["train_hash"] == fit_hash(train_rows, p["features"]), "training input hash mismatch")
        check(p["validation_hash"] == fit_hash(validation_rows, p["features"]), "validation input hash mismatch")
        log = read(dest / "training_log.json")
        best = log[0]
        for epoch in log[1:]:
            if epoch["validation_mse"] < best["validation_mse"] - 1e-10:
                best = epoch
        close(p["best_validation_mse"], best["validation_mse"], "validation-only best checkpoint")
        check(p["best_epoch"] == best["epoch"], "best epoch mismatch")
        check((dest / "best.pt").stat().st_size > 0, "checkpoint missing/empty")
        check(complete["inference"]["device"].startswith("cuda") and complete["inference"]["timer"] == "CUDA events", "formal inference GPU timer missing")
        predrows = lines(dest / "predictions.jsonl")
        check({(r["context_id"], r["action"]) for r in predrows} == test_keys and len(predrows) == len(test_keys), "test predictions incomplete/duplicate")
        for r in predrows:
            check(r["split"] == label_by_key[(r["context_id"], r["action"])]["split"], "prediction split mismatch")
            close(r["y"], label_by_key[(r["context_id"], r["action"])]["y"], "prediction truth mismatch")
            check(math.isfinite(r["prediction"]), "nonfinite prediction")
            if r["action"] == "none":
                check(r["prediction"] == 0, "none prediction not zero")
        variants[name] = {"device": p["device"], "gpu": p["gpu"], "seed": 17, "features": len(p["features"]),
                          "scorer_parameters": p["scorer_parameters_excludes_lightgcn"], "best_epoch": p["best_epoch"],
                          "checkpoint_sha256": file_hash(dest / "best.pt")}

    # Verify every saved allocation, including scalar mean baselines and rule policy.
    oracle_totals = {m["market_id"]: exhaustive_oracle(m, label_by_key) for m in markets
                     if m["split"] in ("test_A", "test_B")}
    for path in sorted((root / "results").glob("*/decision_metrics.json")):
        report = read(path)
        expected_markets = {m["market_id"] for m in markets if m["split"] in ("test_A", "test_B")}
        check({m["market_id"] for m in report["markets"]} == expected_markets, "allocation silently omitted a test market")
        for entry in report["markets"]:
            market = market_by_id[entry["market_id"]]
            check(entry["oracle"] is not None, "full labels should provide full oracle")
            close(entry["oracle"]["actual_total"], oracle_totals[entry["market_id"]], "independently enumerated oracle optimum")
            selections = dict(entry["methods"], oracle=entry["oracle"])
            for method, selection in selections.items():
                user_counts, context_counts, total, budget = Counter(), Counter(), 0., 0
                for chosen in selection["selected"]:
                    key = (chosen["context_id"], chosen["action"])
                    check(key in label_by_key and key[0] in market["context_ids"], "selected undeclared candidate")
                    r = label_by_key[key]
                    close(chosen["y"], r["y"], "selected frozen y differs")
                    check(r["action"] != "none", "explicit none should not occupy a decision variable")
                    users = (r["u"],) if r["action"] == "personal" else (r["u"], r["v"])
                    user_counts.update(users)
                    context_counts.update([r["context_id"]])
                    total += r["y"]
                    budget += EXPOSURE[r["action"]]
                check(all(v <= 1 for v in user_counts.values()) and all(v <= 1 for v in context_counts.values()), "selected user/context conflict")
                check(budget <= market["budget"] and budget == selection["exposure_used"], "selected exposure budget violation")
                close(selection["actual_total"], total, "selected actual utility sum")
                close(selection["actual_net_utility_per_market_user"], total / market["actual_n_users"], "actual roster normalization")
                if method != "oracle":
                    check(entry["oracle"]["actual_total"] >= total - 1e-7, "selection exceeds frozen teacher oracle")
                    close(selection["oracle_gap_total"], entry["oracle"]["actual_total"] - total, "oracle gap arithmetic")
                allocation_counts[path.parent.name] += 1
    check(set(variants) <= set(allocation_counts), "missing variant decision reports")
    return {"contexts": len(contexts), "action_rows": len(labels), "markets": len(markets),
            "split_context_counts": {s: len(v) for s, v in groups.items()},
            "split_pair_counts": {s: len(v) for s, v in pairs.items()},
            "verified_referenced_cache_calls": len(used_calls), "verified_cache_entries": len(cache),
            "context_sha256": file_hash(root / "data/contexts.jsonl"), "labels_sha256": file_hash(root / "labels/actions.jsonl"),
            "variants": variants, "allocation_checks": dict(allocation_counts),
            "independently_enumerated_test_market_oracles": len(oracle_totals),
            "checkpoint_verification_scope": "JSON provenance, existence and SHA256; binary weights not loaded",
            "claims": "consistency and pipeline execution only; no claim of model-quality improvement or human calibration"}


def main():
    required = ["labels/actions.jsonl", "audits/generation.json", "audits/cache_replay.json", "results/summary.json",
                "results/training_protocol.json"]
    config = read(ROOT / "configs/experiments.json")
    required += [f"results/{name}/complete.json" for name in config["variants"]]
    missing = [p for p in required if not (ROOT / p).exists()]
    report = {"auditor": "independent arithmetic and metadata cross-check", "seed": 17,
              "generated_at_utc": datetime.now(timezone.utc).isoformat(),
              "script_sha256": file_hash(Path(__file__))}
    if missing:
        report.update(status="NOT_READY", missing=missing)
        code = 2
    else:
        try:
            report.update(audit(ROOT), status="PASS")
            code = 0
        except Exception as error:
            report.update(status="FAIL", error=f"{type(error).__name__}: {error}")
            code = 1
    output = ROOT / "audits/independent_report.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
