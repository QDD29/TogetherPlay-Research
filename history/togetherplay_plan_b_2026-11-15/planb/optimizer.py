"""Deterministic ex-ante allocation. Scores and teacher y are ALREADY net utility."""
from __future__ import annotations

import math
from collections import Counter
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

EXPOSURE_UNITS = {"none": 0, "personal": 1, "invite_u": 1, "invite_v": 1,
                  "independent": 2, "linked": 2}


def reserved_users(row: dict) -> tuple:
    """Reserve recipients before observing responses, including rejected invitations."""
    if row["action"] == "none":
        return ()
    return (row["u"],) if row["action"] == "personal" else (row["u"], row["v"])


def exposures(row: dict) -> int:
    return EXPOSURE_UNITS[row["action"]]


def validate_candidates(rows: list[dict]) -> None:
    keys = [(r["context_id"], r["action"]) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate context-action candidates")
    for r in rows:
        if r["action"] not in EXPOSURE_UNITS:
            raise ValueError("Unknown action")
        if r["action"] == "none" and "y" in r and abs(float(r["y"])) > 1e-12:
            raise ValueError("none label must equal zero")
        if len(set(reserved_users(r))) != len(reserved_users(r)):
            raise ValueError("An activity cannot duplicate a player")


def check_feasible(selected: list[dict], budget: float) -> bool:
    if budget < 0 or not math.isfinite(budget):
        return False
    users = Counter(u for r in selected for u in reserved_users(r))
    contexts = Counter(r["context_id"] for r in selected if r["action"] != "none")
    return (all(v <= 1 for v in users.values()) and all(v <= 1 for v in contexts.values())
            and sum(exposures(r) for r in selected) <= budget + 1e-9)


def _result(selected: list[dict], budget: float, score_key: str, method: str,
            status: str = "optimal") -> dict[str, Any]:
    if not check_feasible(selected, budget):
        raise RuntimeError("Optimizer produced an infeasible assignment")
    return {"method": method, "status": status, "selected": selected,
            "predicted_total": sum(float(r[score_key]) for r in selected),
            "actual_total": sum(float(r["y"]) for r in selected) if all("y" in r for r in selected) else None,
            "exposure_used": sum(exposures(r) for r in selected), "budget": budget}


def optimize(rows: list[dict], budget: float, method: str = "milp", score_key: str = "prediction",
             alpha: float = 1.0, time_limit: float = 60.0) -> dict:
    """Solve one declared simultaneous market. Empty choice represents all-none.

    CPU HiGHS performs deterministic discrete optimization; it is not model fitting.
    Incomplete/time-limited solves are never reported as an optimal oracle.
    """
    validate_candidates(rows)
    if budget < 0 or not math.isfinite(budget):
        raise ValueError("budget must be finite and nonnegative")
    if method not in {"milp", "greedy"}:
        raise ValueError("method must be milp or greedy")
    for r in rows:
        if not math.isfinite(float(r[score_key])):
            raise ValueError("Nonfinite objective")
    candidates = [r for r in rows if r["action"] != "none" and float(r[score_key]) > 0]
    if budget == 0 or not candidates:
        return _result([], budget, score_key, method)
    candidates.sort(key=lambda r: (str(r["context_id"]), r["action"]))
    if method == "greedy":
        ordered = sorted(candidates, key=lambda r: (-float(r[score_key]) / exposures(r) ** alpha,
                                                    str(r["context_id"]), r["action"]))
        chosen = []
        for r in ordered:
            if check_feasible(chosen + [r], budget):
                chosen.append(r)
        return _result(chosen, budget, score_key, method, "heuristic")
    users = sorted({u for r in candidates for u in reserved_users(r)}, key=str)
    contexts = sorted({r["context_id"] for r in candidates}, key=str)
    constraints = [[float(u in reserved_users(r)) for r in candidates] for u in users]
    constraints += [[float(c == r["context_id"]) for r in candidates] for c in contexts]
    constraints += [[exposures(r) for r in candidates]]
    upper = np.array([1.0] * (len(users) + len(contexts)) + [budget])
    solution = milp(c=-np.array([float(r[score_key]) for r in candidates]),
                    integrality=np.ones(len(candidates)), bounds=Bounds(0, 1),
                    constraints=LinearConstraint(np.array(constraints), 0, upper),
                    options={"time_limit": time_limit, "mip_rel_gap": 0.0})
    if not solution.success or solution.status != 0:
        raise RuntimeError(f"MILP not certified optimal: {solution.message}")
    chosen = [r for r, x in zip(candidates, solution.x) if x > 0.5]
    return _result(chosen, budget, score_key, method)


def full_teacher_oracle(rows: list[dict], market: dict) -> dict:
    """Only complete declared legal-action tables qualify for fixed-world oracle."""
    expected = set(market["context_ids"])
    if {r["context_id"] for r in rows} != expected:
        raise ValueError("Oracle requires every declared market context, no extras")
    legal = market.get("legal_actions_by_context", {})
    for context_id in expected:
        subset = [r for r in rows if r["context_id"] == context_id]
        required = set(legal.get(context_id, EXPOSURE_UNITS))
        if {r["action"] for r in subset} != required or any("y" not in r for r in subset):
            raise ValueError("Full teacher oracle requires all legal frozen action labels")
    result = optimize(rows, market["budget"], score_key="y")
    result["method"] = "full_frozen_teacher_oracle"
    return result
