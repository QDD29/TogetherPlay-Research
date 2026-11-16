"""Versioned, deterministic synthetic environment; never delegates settlement to an LLM."""
from __future__ import annotations

import math

ACTIONS = ("none", "personal", "invite_u", "invite_v", "independent", "linked")
ACTION_COSTS = dict(zip(ACTIONS, (0., .025, .033, .033, .050, .062)))
EXPOSURE_UNITS = dict(zip(ACTIONS, (0, 1, 1, 1, 2, 2)))
ENV_VERSION = "planb-env-v1"
OUTSIDE_OPTION = .35
STATE_NAMES = ("none", "u_only", "v_only", "separate", "joint")


def occupied_users(context, action):
    if action not in ACTIONS:
        raise ValueError("unknown action")
    return [] if action == "none" else [context["u"]] if action == "personal" else [context["u"], context["v"]]


def legal_actions(context):
    r = context["rules"]
    result = ["none"]
    if r["ownership"].get("u") and r.get("solo_allowed", False):
        result.append("personal")
    if (r["ownership"].get("u") and r["ownership"].get("v")
            and r.get("friendship", False) and r.get("multiplayer_evidence", False)):
        result.extend(ACTIONS[2:])
    return result


def _validate_decision(d, rules):
    required = {"role", "decision", "slot", "difficulty", "role_choice", "preference_satisfaction", "reason"}
    if not required.issubset(d):
        raise ValueError("decision misses required fields")
    if d["role"] not in ("u", "v") or d["decision"] not in ("accept", "reject", "counteroffer"):
        raise ValueError("invalid role or response")
    if type(d["slot"]) is not int or d["slot"] not in rules["slots"]:
        raise ValueError("invalid slot")
    if d["difficulty"] not in rules["difficulties"] or d["role_choice"] not in rules["roles"]:
        raise ValueError("invalid difficulty or role choice")
    a = d["preference_satisfaction"]
    if isinstance(a, bool) or not isinstance(a, (int, float)) or not math.isfinite(a) or not 0 <= a <= 1:
        raise ValueError("preference feedback must be finite in [0,1]")
    if not isinstance(d["reason"], str):
        raise ValueError("reason must be text")


def settle(context, action, decisions):
    """Settle final accepted proposals. Unresolved counteroffers do not participate.

    Missing contacts are rejected. Caller must resolve at most two dialogue rounds;
    this function receives at most one final decision per role and never mutates input.
    """
    if action not in legal_actions(context):
        raise ValueError("action violates static eligibility")
    if isinstance(decisions, dict):
        decisions = decisions.get("decisions", [])
    by_role = {}
    for decision in decisions:
        _validate_decision(decision, context["rules"])
        if decision["role"] in by_role:
            raise ValueError("duplicate final role decision")
        by_role[decision["role"]] = decision
    rules = context["rules"]
    contacted = set() if action == "none" else {"u"} if action == "personal" else {"u", "v"}
    accepted, failures = {}, {}
    for role in ("u", "v"):
        d = by_role.get(role)
        p = context["personas"][role]
        ok = bool(role in contacted and d and d["decision"] == "accept"
                  and rules["ownership"].get(role)
                  and d["slot"] in p["availability"]
                  and d["slot"] not in rules.get("occupied_slots", {}).get(role, []))
        accepted[role] = ok
        failures[role] = None if ok else "not_contacted_rejected_unresolved_or_unavailable"
    if action in ("invite_u", "invite_v"):
        inviter = "u" if action == "invite_u" else "v"
        target = "v" if inviter == "u" else "u"
        if not accepted[inviter]:
            accepted[target] = False
            failures[target] = "inviter_did_not_participate"
    both = accepted["u"] and accepted["v"]
    joint = bool(both and action in ("invite_u", "invite_v", "linked")
                 and rules.get("min_joint_players", 2) <= 2 <= rules.get("max_joint_players", 2)
                 and by_role["u"]["slot"] == by_role["v"]["slot"]
                 and by_role["u"]["difficulty"] == by_role["v"]["difficulty"])
    # A frozen session may require complementary roles. Flexible can fill either.
    if joint and rules.get("requires_complementary_roles", False):
        choices = {by_role[r]["role_choice"] for r in ("u", "v")}
        joint = "flexible" in choices or choices == {"lead", "support"}
    if not joint and not rules.get("solo_allowed", False):
        accepted = {"u": False, "v": False}
        failures = {r: "session_requires_joint_group" for r in ("u", "v")}
    state = 4 if joint else 3 if all(accepted.values()) else 1 if accepted["u"] else 2 if accepted["v"] else 0
    experiences, components = {}, {}
    for role in ("u", "v"):
        if not accepted[role]:
            experiences[role] = None
            components[role] = None
            continue
        p, d = context["personas"][role], by_role[role]
        role_fit = 1. if p["role_preference"] in (d["role_choice"], "flexible") or d["role_choice"] == "flexible" else .4
        challenge_fit = 1. if d["difficulty"] == p.get("preferred_difficulty", "normal") else .6
        g = .5 * float(p["interest"]) + .25 * role_fit + .25 * challenge_fit
        a = float(d["preference_satisfaction"])
        c = 1. if joint else .5 if action in ("linked", "invite_u", "invite_v") else .8
        components[role] = {"G": g, "A": a, "C": c}
        experiences[role] = .5 * g + .3 * a + .2 * c
    y = sum(experiences[r] - OUTSIDE_OPTION for r in ("u", "v") if accepted[r]) - ACTION_COSTS[action]
    return {"environment_version": ENV_VERSION, "context_id": context["context_id"], "action": action,
            "S": state, "state": state, "state_name": STATE_NAMES[state], "experiences": experiences,
            "components": components, "feedback_mask": accepted, "participants": [context[r] for r in ("u", "v") if accepted[r]],
            "failure_reasons": failures, "cost": ACTION_COSTS[action], "exposure_units": EXPOSURE_UNITS[action], "y": y}


def rule_decisions(context, action):
    """Transparent pre-feature baseline; same settlement and costs as LLM teacher."""
    decisions = []
    common = sorted(set(context["personas"]["u"]["availability"]) & set(context["personas"]["v"]["availability"]))
    for role in (() if action == "none" else ("u",) if action == "personal" else ("u", "v")):
        p = context["personas"][role]
        slot = (common or p["availability"] or context["rules"]["slots"])[0]
        social = action in ("invite_u", "invite_v", "linked")
        score = .55*p["interest"] + .2*(1-p["fatigue"]) + .25*(p["trust"] if social else .6)
        decisions.append({"role": role, "decision": "accept" if score >= .5 else "reject", "slot": slot,
                          "difficulty": p["preferred_difficulty"], "role_choice": p["role_preference"],
                          "preference_satisfaction": score, "reason": "Frozen transparent pre-feature rule baseline."})
    return decisions
