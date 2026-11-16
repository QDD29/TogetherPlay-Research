"""Isolated CPU smoke tests for protocol boundaries, not formal model evidence."""
import copy
import itertools
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from activeb.acquisition import acquisition_scores
from activeb.common import digest, file_hash, write_json, write_jsonl
from activeb.environment import ACTIONS, EXPOSURE_UNITS
from activeb.optimizer import optimize, full_teacher_oracle
from activeb.pipeline import label_context, load_dataset


def player_decision(role, value):
    return {"role": role, "decision": value, "difficulty": "normal",
            "role_choice": "flexible", "preference_satisfaction": .7,
            "reason": "unit fixture", "evidence": ["game.tags"]}


def small_context(action):
    persona = {"interest": .8, "coordination_tolerance": .7, "social_preference": .6,
               "preferred_difficulty": "normal", "role_preference": "flexible", "play_style": "balanced"}
    return {"context_id": "c1", "block_id": "b1", "market_id": "m1", "split": "train",
            "u": 1, "v": 2, "g": 3, "game": {"tags": "Co-op", "genres": "Action"},
            "rules": {"ownership": {"u": True, "v": True}, "friendship": True,
                      "multiplayer_evidence": True, "solo_allowed": True,
                      "requires_complementary_roles": False,
                      "difficulties": ["easy", "normal"], "roles": ["lead", "support", "flexible"]},
            "personas": {"u": dict(persona), "v": dict(persona)},
            "train_profile": {"u": [0.] * 6, "v": [0.] * 6},
            "embeddings": {k: [0.] * 32 for k in ("u", "v", "g")}, "legal_actions": [action]}


class TraceTeacher:
    label_source = "unit_fixture"

    def __init__(self, first, final, status="valid"):
        self.first, self.final, self.status = first, final, status
        self.actions = []

    def simulate(self, context, action):
        self.actions.append(action)
        return {"status": self.status, "context_id": context["context_id"], "action": action,
                "first_decisions": copy.deepcopy(self.first), "final_decisions": copy.deepcopy(self.final),
                "teacher_fingerprint": "fixture", "cache_key": action,
                "calls": 0, "tokens": 0, "label_source": self.label_source}


def allocation_rows():
    # Same-context alternatives and overlapping people both matter. Context D
    # deliberately gives disjoint user IDs to ensure context exclusivity is tested
    # independently from user incidence (the optimizer accepts generic rows).
    spec = [("A", "linked", 1, 2, 8.), ("A", "personal", 1, 2, 5.),
            ("B", "personal", 2, 3, 6.), ("C", "personal", 3, 4, -2.),
            ("D", "personal", 4, 5, 3.), ("D", "invite_u", 5, 6, 4.)]
    return [{"context_id": cid, "action": action, "u": u, "v": v,
             "prediction": score, "y": score / 2} for cid, action, u, v, score in spec]


def independent_oracle(rows, budget, field="prediction"):
    """Exhaust subsets using explicit constraints, without production helpers."""
    best = 0.
    for bits in itertools.product((0, 1), repeat=len(rows)):
        chosen = [r for r, bit in zip(rows, bits) if bit]
        contexts = [r["context_id"] for r in chosen]
        people = []
        for r in chosen:
            people.extend([r["u"]] if r["action"] == "personal" else [r["u"], r["v"]])
        if len(set(contexts)) != len(contexts) or len(set(people)) != len(people):
            continue
        if sum(EXPOSURE_UNITS[r["action"]] for r in chosen) > budget:
            continue
        best = max(best, sum(r[field] for r in chosen))
    return best


class PipelineTests(unittest.TestCase):
    def test_formal_cpu_rejected_at_both_decision_boundaries(self):
        with self.assertRaises(RuntimeError):
            optimize(allocation_rows(), 3, device="cpu")
        with self.assertRaises(RuntimeError):
            acquisition_scores([], [], [], [], set(), device="cpu")

    def test_exact_allocation_matches_independent_subsets(self):
        rows = allocation_rows()
        before = copy.deepcopy(rows)
        for budget in (0, 1, 2, 3, 4, 8):
            with self.subTest(budget=budget):
                result = optimize(rows, budget, device="cpu", smoke=True)
                self.assertEqual(result["status"], "optimal")
                self.assertAlmostEqual(result["predicted_total"], independent_oracle(rows, budget))
                self.assertAlmostEqual(result["actual_total"], sum(r["y"] for r in result["selected"]))
                self.assertLessEqual(result["exposure_used"], budget)
        self.assertEqual(rows, before)
        with self.assertRaises(ValueError):
            optimize(rows, 3, device="cpu", smoke=True, max_combinations=1)

    def test_oracle_requires_every_legal_action(self):
        rows = [{"context_id": "x", "u": 1, "v": 2, "action": a, "y": 0. if a == "none" else .2}
                for a in ACTIONS]
        market = {"context_ids": ["x"], "legal_actions_by_context": {"x": list(ACTIONS)}, "budget": 2}
        self.assertAlmostEqual(full_teacher_oracle(rows, market, device="cpu", smoke=True)["actual_total"], .2)
        with self.assertRaises(ValueError):
            full_teacher_oracle(rows[:-1], market, device="cpu", smoke=True)
        with self.assertRaises(ValueError):
            optimize([dict(rows[0], prediction=1.)], 2, device="cpu", smoke=True)

    def test_acquisition_rejects_test_or_validation_in_either_input(self):
        for split in ("test", "validation"):
            with self.subTest(split=split):
                with self.assertRaises(ValueError):
                    acquisition_scores([{"split": split}], [], [], [], set(), device="cpu", smoke=True)
                with self.assertRaises(ValueError):
                    acquisition_scores([], [{"split": split}], [], [], set(), device="cpu", smoke=True)

    def test_behavior_is_first_exposure_not_final_participation(self):
        c = small_context("linked")
        teacher = TraceTeacher({"u": player_decision("u", "counteroffer"),
                                "v": player_decision("v", "reject")},
                               [player_decision("u", "accept"), player_decision("v", "reject")])
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
            row = label_context(c, teacher, Path(tmp))[0]
        self.assertEqual(row["behavior"], {"u": 2, "v": 1})
        self.assertEqual(row["behavior_mask"], {"u": True, "v": True})
        self.assertEqual(row["settlement"]["feedback_mask"], {"u": True, "v": False})
        self.assertNotEqual(row["behavior_mask"], row["settlement"]["feedback_mask"])

    def test_inviter_rejection_does_not_fabricate_recipient_behavior(self):
        teacher = TraceTeacher({"u": player_decision("u", "reject")}, [player_decision("u", "reject")])
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
            row = label_context(small_context("invite_u"), teacher, Path(tmp))[0]
        self.assertEqual(row["behavior"], {"u": 1, "v": -1})
        self.assertEqual(row["behavior_mask"], {"u": True, "v": False})
        self.assertEqual(row["settlement"]["participants"], [])

    def test_invalid_trace_saved_only_for_audit_not_as_label(self):
        teacher = TraceTeacher({}, [], status="invalid")
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
            output = Path(tmp)
            with self.assertRaises(RuntimeError):
                label_context(small_context("linked"), teacher, output)
            self.assertTrue((output / "invalid/c1_linked.json").exists())
            self.assertFalse((output / "contexts/c1.json").exists())

    def test_label_context_visits_all_declared_actions(self):
        c = small_context("none")
        c["legal_actions"] = list(ACTIONS)
        teacher = TraceTeacher({}, [])
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
            rows = label_context(c, teacher, Path(tmp))
        self.assertEqual(teacher.actions, list(ACTIONS))
        self.assertEqual([r["action"] for r in rows], list(ACTIONS))
        self.assertEqual(rows[0]["y"], 0.)
        self.assertTrue(all(r["behavior"] == {"u": -1, "v": -1} for r in rows))

    def test_frozen_dataset_checks_hash_pool_and_complete_action_set(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
            project = Path(tmp)
            run = project / "runs" / "unit_fixture"
            write_json(project / "data/manifest.json", {"unit": "pool"})
            contexts = [{"context_id": s, "block_id": s + "_b", "split": s,
                         "legal_actions": ["none", "personal"]} for s in ("train", "validation", "test")]
            blocks = [{"block_id": c["block_id"], "split": c["split"]} for c in contexts]
            ds = {c["split"]: [{"context_id": c["context_id"], "split": c["split"], "action": a, "y": 0.}
                               for a in c["legal_actions"]] for c in contexts}
            manifest = {"dataset_hashes": {s: digest(rs) for s, rs in ds.items()},
                        "pool_manifest_hash": file_hash(project / "data/manifest.json"),
                        "selected_train_blocks": ["train_b"]}

            def save():
                for split, rows in ds.items():
                    write_jsonl(run / "dataset" / (split + ".jsonl"), rows)
                write_json(run / "dataset/frozen_manifest.json", manifest)

            save()
            with patch("activeb.pipeline.load_pool", return_value=(contexts, blocks, [])):
                self.assertEqual(load_dataset(run)[0], ds)
                ds["test"][0]["y"] = .99
                save()
                with self.assertRaisesRegex(RuntimeError, "corrupted"):
                    load_dataset(run)
                # Rehashing an incomplete dataset must not bypass coverage checks.
                ds["test"].pop()
                manifest["dataset_hashes"]["test"] = digest(ds["test"])
                save()
                with self.assertRaisesRegex(RuntimeError, "coverage"):
                    load_dataset(run)
                ds["test"] = [{"context_id": "test", "split": "test", "action": a, "y": 0.}
                              for a in ("none", "personal")]
                manifest["dataset_hashes"]["test"] = digest(ds["test"])
                manifest["selected_train_blocks"] = ["test_b"]
                save()
                with self.assertRaisesRegex(RuntimeError, "training blocks"):
                    load_dataset(run)
                manifest["selected_train_blocks"] = ["train_b"]
                save()
                write_json(project / "data/manifest.json", {"unit": "changed"})
                with self.assertRaisesRegex(RuntimeError, "pool changed"):
                    load_dataset(run)


if __name__ == "__main__":
    unittest.main()
