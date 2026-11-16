"""Structural conditioning probes only; no labels, teacher calls, or training."""
from __future__ import annotations

import copy
import math

import torch

from .student import predict_student, require_device


def _feature_rows(rows):
    if not rows:
        raise ValueError("Diagnostics require nonempty candidate rows")
    # Outcome columns are discarded even when the caller supplies evaluation rows.
    return [{k: copy.deepcopy(r[k]) for k in ("context_id", "action", "X_pre", "Z_pre")} for r in rows]


def _condition_swap(rows, roles):
    """Replace complete Z dictionaries by existing, different donor conditions.

    This is a representation intervention, not a physically valid new user/game
    observation. Values remain in the supplied empirical support. No labels move.
    """
    result = copy.deepcopy(rows)
    changed = []
    for i, row in enumerate(rows):
        modified = False
        for role in roles:
            for step in range(1, len(rows)):
                donor = rows[(i + step) % len(rows)]["Z_pre"][role]
                if donor != row["Z_pre"][role]:
                    result[i]["Z_pre"][role] = copy.deepcopy(donor)
                    modified = True
                    break
        changed.append(modified)
    return result, changed


def model_conditions_report(model, rows):
    """Audit a trained model on its device (CUDA formal, CPU smoke only).

    Returns JSON-safe diagnostics: nonsocial counterpart invariance, social
    own/counterpart sensitivity, no-persona invariance and none utility zero.
    Sensitivity has no required sign or minimum and is never human-effect proof.
    """
    device = require_device(str(next(model.parameters()).device), model.config.smoke)
    rows = _feature_rows(rows)
    baseline, timing = predict_student(model, rows, repeats=1)
    swapped, changed, predictions = {}, {}, {}
    for role in ("u", "v"):
        swapped[role], changed[role] = _condition_swap(rows, (role,))
        predictions[role], _ = predict_student(model, swapped[role], repeats=1)
    tolerance = 1e-7
    failures = []

    def probability_delta(other, indices, focal, changed_flags):
        tested = [i for i in indices if changed_flags[i]]
        if not tested:
            return {"rows": len(indices), "changed_rows": 0, "status": "not_tested_no_condition_variation",
                    "max_probability_delta": None, "mean_probability_l1": None}
        a = torch.tensor([baseline[i]["behavior_probabilities"][focal] for i in tested], device=device)
        b = torch.tensor([other[i]["behavior_probabilities"][focal] for i in tested], device=device)
        delta = (a - b).abs()
        return {"rows": len(indices), "changed_rows": len(tested), "status": "measured",
                "max_probability_delta": float(delta.max()), "mean_probability_l1": float(delta.sum(-1).mean())}

    nonsocial = {}
    for action, roles in (("personal", ("u",)), ("independent", ("u", "v"))):
        ids = [i for i, row in enumerate(rows) if row["action"] == action]
        for focal in roles:
            other = "v" if focal == "u" else "u"
            value = probability_delta(predictions[other], ids, focal, changed[other])
            value["invariant"] = None if value["changed_rows"] == 0 else value["max_probability_delta"] <= tolerance
            nonsocial[action + "_" + focal] = value
            if value["invariant"] is False:
                failures.append("nonsocial counterpart leakage: " + action + "_" + focal)

    social = {}
    for action in ("linked", "invite_u", "invite_v"):
        ids = [i for i, row in enumerate(rows) if row["action"] == action]
        for focal in ("u", "v"):
            other = "v" if focal == "u" else "u"
            social[action + "_" + focal] = {
                "own_condition": probability_delta(predictions[focal], ids, focal, changed[focal]),
                "counterpart_condition": probability_delta(predictions[other], ids, focal, changed[other])}

    no_persona = {"applicable": model.config.kind == "ptabm_no_persona"}
    if no_persona["applicable"]:
        both_rows, both_changed = _condition_swap(rows, ("u", "v"))
        both_pred, _ = predict_student(model, both_rows, repeats=1)
        ids = list(range(len(rows)))
        per_role = {role: probability_delta(both_pred, ids, role, both_changed) for role in ("u", "v")}
        tested = [i for i in ids if both_changed[i]]
        if tested:
            utility_delta = max(abs(baseline[i]["prediction"] - both_pred[i]["prediction"]) for i in tested)
            member_delta = max(abs(a - b) for i in tested for a, b in zip(baseline[i]["member_predictions"], both_pred[i]["member_predictions"]))
            invariant = utility_delta <= tolerance and member_delta <= tolerance and all(per_role[r]["max_probability_delta"] <= tolerance for r in ("u", "v"))
            no_persona.update(invariant=invariant, max_utility_delta=utility_delta, max_member_utility_delta=member_delta)
            if not invariant:
                failures.append("no_persona changed with Z")
        else:
            no_persona.update(invariant=None, status="not_tested_no_condition_variation")
        no_persona["behavior"] = per_role

    none_rows = copy.deepcopy(rows)
    for row in none_rows:
        row["action"] = "none"
        for key in row["X_pre"]:
            if key.startswith("action_"):
                row["X_pre"][key] = float(key == "action_none")
    none_pred, _ = predict_student(model, none_rows, repeats=1)
    none_max = max(abs(value) for p in none_pred for value in [p["prediction"], *p["member_predictions"]])
    if none_max != 0.:
        failures.append("none utility is not exactly zero")
    finite = all(math.isfinite(value) for p in baseline for value in [p["prediction"], *p["member_predictions"],
                 *p["behavior_probabilities"]["u"], *p["behavior_probabilities"]["v"]])
    if not finite:
        failures.append("nonfinite prediction")
    covered = all(v["invariant"] is not None for v in nonsocial.values()) and (not no_persona["applicable"] or no_persona.get("invariant") is not None)
    return {"kind": model.config.kind, "device": str(device), "cpu_smoke_only": model.config.smoke,
            "seed": model.config.seed, "rows": len(rows), "tolerance": tolerance,
            "intervention": "Deterministic cyclic donor search; swap whole Z from a different existing role condition; X and focal identity fixed",
            "interpretation": "Structural sensitivity/invariance only; intervened tuples need not be plausible observations. No human or teacher counterfactual claim.",
            "behavior_target": "Pre-action marginal first response; recipient prediction does not observe actual inviter response",
            "behavior_head_trained": timing["behavior_head_trained"],
            "uncontacted_roles": "personal-v and none behavior not evaluated; social probabilities are structural probes, not realized exposure claims",
            "nonsocial_counterpart_invariance": nonsocial, "social_structural_sensitivity": social,
            "no_persona_all_z_invariance": no_persona,
            "none_utility": {"rows": len(none_rows), "max_abs_mean_or_member": none_max, "exactly_zero": none_max == 0.},
            "all_predictions_finite": finite, "failures": failures,
            "status": "FAIL" if failures else "PASS" if covered else "PARTIAL_NO_VARIATION_OR_ACTION_COVERAGE",
            "teacher_calls": 0, "training_performed": False}
