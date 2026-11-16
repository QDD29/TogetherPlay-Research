"""Deterministic synthetic settlement, not an estimate of real human welfare.

E = .5 G + .3 A + .2 C and outside option .35 are uncalibrated protocol
constants. Everyone is available; only ownership and game rules constrain play.
Evidence provenance is validated by the teacher against its complete payload;
this module validates the decision schema, never interprets generated reasons.
"""
from __future__ import annotations

import math

ACTIONS = ("none", "personal", "invite_u", "invite_v", "independent", "linked")
ACTION_COSTS = dict(zip(ACTIONS, (0., .025, .033, .033, .050, .062)))
EXPOSURE_UNITS = dict(zip(ACTIONS, (0, 1, 1, 1, 2, 2)))
ENV_VERSION = "activeb-env-v1-no-time"
OUTSIDE_OPTION = .35
STATE_NAMES = ("none", "u_only", "v_only", "separate", "joint")
_FIELDS = {"role", "decision", "difficulty", "role_choice", "preference_satisfaction", "reason", "evidence"}


def _unit(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be finite in [0,1]")
    return float(value)


def _contacted(action):
    if action not in ACTIONS:
        raise ValueError("unknown action")
    return () if action == "none" else ("u",) if action == "personal" else ("u", "v")


def occupied_users(context, action):
    """Return ex-ante occupied users, independent of accepted outcomes."""
    return [context[r] for r in _contacted(action)]


def legal_actions(context):
    """Static eligibility only; never trusts a cached context legal_actions list."""
    r = context["rules"]
    result = ["none"]
    if r["ownership"].get("u") and r.get("solo_allowed", False):
        result.append("personal")
    if (r["ownership"].get("u") and r["ownership"].get("v")
            and r.get("friendship", False) and r.get("multiplayer_evidence", False)):
        result.extend(ACTIONS[2:])
    return result


def _validate_decision(d, rules):
    if not isinstance(d, dict) or set(d) != _FIELDS:
        raise ValueError("decision must have exactly the no-time decision schema")
    if d["role"] not in ("u", "v") or d["decision"] not in ("accept", "reject", "counteroffer"):
        raise ValueError("invalid role or response")
    if d["difficulty"] not in rules["difficulties"] or d["role_choice"] not in rules["roles"]:
        raise ValueError("invalid difficulty or role choice")
    _unit(d["preference_satisfaction"], "preference_satisfaction")
    if not isinstance(d["reason"], str):
        raise ValueError("reason must be text")
    if not isinstance(d["evidence"], list) or any(not isinstance(x, str) for x in d["evidence"]):
        raise ValueError("evidence must be a list of string IDs")


def settle(context, action, decisions):
    """Settle at most one final decision per contacted actor without mutation.

    Accepts a decision list, a valid teacher trace with final_decisions, or a
    legacy decisions wrapper. Missing responses/counteroffers do not participate;
    missing is never relabeled as a behavioral rejection. Invalid traces fail.
    """
    if action not in legal_actions(context):
        raise ValueError("action violates static eligibility")
    if isinstance(decisions, dict):
        if decisions.get("status", "valid") != "valid":
            raise ValueError("cannot settle invalid teacher trace")
        if "final_decisions" in decisions:
            decisions = decisions["final_decisions"]
        elif "decisions" in decisions:
            decisions = decisions["decisions"]
        else:
            raise ValueError("missing final decisions")
    if not isinstance(decisions, (list, tuple)):
        raise ValueError("decisions must be a sequence")
    rules, contacted, by_role = context["rules"], _contacted(action), {}
    for d in decisions:
        _validate_decision(d, rules)
        role = d["role"]
        if role not in contacted:
            raise ValueError("decision from uncontacted actor")
        if role in by_role:
            raise ValueError("duplicate final role decision")
        by_role[role] = d
    minimum, maximum = rules.get("min_joint_players", 2), rules.get("max_joint_players", 2)
    if type(minimum) is not int or type(maximum) is not int or not 1 <= minimum <= maximum:
        raise ValueError("invalid game player limits")
    accepted, failures = {}, {}
    for role in ("u", "v"):
        d = by_role.get(role)
        accepted[role] = bool(role in contacted and d and d["decision"] == "accept" and rules["ownership"].get(role))
        failures[role] = (None if accepted[role] else "not_contacted" if role not in contacted
                          else "missing_response" if d is None else "unresolved_counteroffer"
                          if d["decision"] == "counteroffer" else "rejected_or_ineligible")
    if action in ("invite_u", "invite_v"):
        inviter = "u" if action == "invite_u" else "v"
        target = "v" if inviter == "u" else "u"
        if not accepted[inviter]:
            accepted[target] = False
            failures[target] = "inviter_did_not_participate"
    joint = bool(all(accepted.values()) and action in ("invite_u", "invite_v", "linked")
                 and minimum <= 2 <= maximum
                 and by_role["u"]["difficulty"] == by_role["v"]["difficulty"])
    # Caller may enable this only from documented game evidence, not randomness.
    if joint and rules.get("requires_complementary_roles", False):
        choices = {by_role[r]["role_choice"] for r in ("u", "v")}
        joint = "flexible" in choices or choices == {"lead", "support"}
    if not joint and not rules.get("solo_allowed", False):
        for role in ("u", "v"):
            if accepted[role]:
                failures[role] = "session_requires_joint_group"
            accepted[role] = False
    state = 4 if joint else 3 if all(accepted.values()) else 1 if accepted["u"] else 2 if accepted["v"] else 0
    experiences, components = {}, {}
    for role in ("u", "v"):
        if not accepted[role]:
            experiences[role] = components[role] = None
            continue
        p, d = context["personas"][role], by_role[role]
        interest = _unit(p["interest"], "interest")
        role_fit = 1. if p["role_preference"] in (d["role_choice"], "flexible") or d["role_choice"] == "flexible" else .4
        challenge_fit = 1. if d["difficulty"] == p.get("preferred_difficulty", "normal") else .6
        g = .5 * interest + .25 * role_fit + .25 * challenge_fit
        a = float(d["preference_satisfaction"])
        c = 1. if joint else .5 if action in ("linked", "invite_u", "invite_v") else .8
        components[role] = {"G": g, "A": a, "C": c}
        experiences[role] = .5 * g + .3 * a + .2 * c
    y = sum(experiences[r] - OUTSIDE_OPTION for r in ("u", "v") if accepted[r]) - ACTION_COSTS[action]
    return {"environment_version": ENV_VERSION, "context_id": context["context_id"], "action": action,
            "S": state, "state": state, "state_name": STATE_NAMES[state], "experiences": experiences,
            "components": components, "feedback_mask": accepted,
            "participants": [context[r] for r in ("u", "v") if accepted[r]],
            "failure_reasons": failures, "cost": ACTION_COSTS[action],
            "exposure_units": EXPOSURE_UNITS[action], "y": y}


def rule_decisions(context, action):
    """Transparent reference/fixture ONLY; never a failed-cloud fallback.

    Score=.75 interest+.25 social preference for social actions; nonsocial
    score=.75 interest+.25*.6. The arbitrary .5 threshold is synthetic.
    """
    if action not in legal_actions(context):
        raise ValueError("action violates static eligibility")
    rules, decisions = context["rules"], []
    for role in _contacted(action):
        p = context["personas"][role]
        social = action in ("invite_u", "invite_v", "linked")
        score = .75 * _unit(p["interest"], "interest") + .25 * (_unit(p["social_preference"], "social_preference") if social else .6)
        difficulty = p.get("preferred_difficulty", "normal")
        choice = p.get("role_preference", "flexible")
        if not rules["difficulties"] or not rules["roles"]:
            raise ValueError("game must define allowed difficulty and role")
        decisions.append({"role": role, "decision": "accept" if score >= .5 else "reject",
                          "difficulty": difficulty if difficulty in rules["difficulties"] else rules["difficulties"][0],
                          "role_choice": choice if choice in rules["roles"] else rules["roles"][0],
                          "preference_satisfaction": score,
                          "reason": "Synthetic transparent reference rule; not a cloud response.", "evidence": []})
    return decisions
