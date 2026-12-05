import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from shard_recovery import build_recovery_plan


ROOT = Path(__file__).resolve().parents[1]


def permuted_optimizer_shard(index):
    # Coprime with 64, so this is a real permutation rather than an identity
    # mapping between parameter-shard ids and optimizer-shard ids.
    return (37 * index) % 64


def make_64_to_80_request(
    rank="all",
    missing=None,
    overlap_conflict=False,
    bad_optimizer_version=False,
    events=None,
):
    parameter_count = 1280  # 64 * 20 == 80 * 16
    parameters = [
        {"name": "model.weight", "shape": [parameter_count], "dtype": "float32"},
        {"name": "model.bias", "shape": [16], "dtype": "float32"},
    ]

    old_assignments = []
    for index in range(64):
        start = 20 * index
        old_assignments.append(
            {
                "parameter": "model.weight",
                "shard": index,
                "param_range": [start, start + 20],
                "shard_range": [0, 20],
                "checksum": "old-param-%02d" % index,
            }
        )
    old_assignments.append(
        {
            "parameter": "model.bias",
            "shard": 63,
            "param_range": [0, 16],
            "shard_range": [0, 16],
            "checksum": "old-bias",
        }
    )

    new_assignments = []
    for index in range(80):
        start = 16 * index
        new_assignments.append(
            {
                "parameter": "model.weight",
                "shard": index,
                "param_range": [start, start + 16],
                "shard_range": [0, 16],
                "checksum": "new-param-%02d" % index,
            }
        )
    new_assignments.append(
        {
            "parameter": "model.bias",
            "shard": 79,
            "param_range": [0, 16],
            "shard_range": [0, 16],
            "checksum": "new-bias",
        }
    )

    optimizer_state = []
    optimizer_version = "optimizer-99" if bad_optimizer_version else "optimizer-64"
    for state_key in ("exp_avg", "exp_avg_sq"):
        for index in range(64):
            start = 20 * index
            optimizer_state.append(
                {
                    "parameter": "model.weight",
                    "state_key": state_key,
                    "shard": permuted_optimizer_shard(index),
                    "param_range": [start, start + 20],
                    # Non-zero physical offset represents optimizer-buffer
                    # headers/padding and a different coordinate layout.
                    "shard_range": [128, 148],
                    "checksum": "opt-%s-%02d" % (state_key, index),
                    "version": optimizer_version,
                }
            )

    request = {
        "rank": rank,
        "parameters": parameters,
        "old_mapping": {
            "version": "parameter-64",
            "shard_count": 64,
            "coordinate_system": "flat-parameter-v1",
            "assignments": old_assignments,
        },
        "new_mapping": {
            "version": "parameter-80",
            "shard_count": 80,
            "coordinate_system": "flat-parameter-v2",
            "assignments": new_assignments,
        },
        "optimizer_state": optimizer_state,
        "optimizer_shard_count": 64,
        "optimizer_version": "optimizer-64",
        "recovery_events": events or [],
    }

    if bad_optimizer_version:
        request["expected_versions"] = {"optimizer_state": "optimizer-64"}

    if missing is not None:
        artifact, shard = missing
        request["missing_shards"] = [{"artifact": artifact, "shard": shard}]

    if overlap_conflict:
        old_assignments.append(
            {
                "parameter": "model.weight",
                "shard": 1,
                "param_range": [10, 30],
                "shard_range": [0, 20],
                "checksum": "conflicting-overlap",
            }
        )

    return request


def make_overlap_request(conflicting=True):
    return {
        "rank": "all",
        "parameters": [{"name": "w", "shape": [8]}],
        "old_mapping": {
            "shard_count": 4,
            "version": "old-overlap",
            "assignments": [
                {
                    "parameter": "w",
                    "shard": 0,
                    "param_range": [0, 4],
                    "shard_range": [0, 4],
                    "checksum": "different-0" if conflicting else "same-checksum",
                },
                {
                    "parameter": "w",
                    "shard": 1,
                    "param_range": [2, 6],
                    "shard_range": [0, 4],
                    "checksum": "different-1" if conflicting else "same-checksum",
                },
                {
                    "parameter": "w",
                    "shard": 2,
                    "param_range": [6, 8],
                    "shard_range": [0, 2],
                    "checksum": "different-2" if conflicting else "same-checksum",
                },
            ],
        },
        "new_mapping": {
            "shard_count": 2,
            "version": "new-overlap",
            "assignments": [
                {"parameter": "w", "shard": 0, "param_range": [0, 4], "shard_range": [0, 4]},
                {"parameter": "w", "shard": 1, "param_range": [4, 8], "shard_range": [0, 4]},
            ],
        },
        "optimizer_state": [],
    }


def make_rollback_request(completed=True):
    events = [
        {"seq": 1, "type": "checkpoint_saved", "rank": 0, "checkpoint": "safe-step-100", "step": 100},
        {"seq": 2, "type": "load_started", "rank": 0},
        {
            "seq": 3,
            "type": "shard_loaded",
            "rank": 0,
            "artifact": "new_parameter",
            "shard": 0,
            "version": "parameter-80",
        },
        {"seq": 4, "type": "training_started", "rank": 0, "step": 100},
        {
            "seq": 5,
            "type": "gradient_written",
            "rank": 0,
            "step": 101,
            "parameter": "w",
            "shard": 0,
            "shard_offset": 4,
            "length": 2,
        },
        {
            "seq": 6,
            "type": "gradient_written",
            "rank": 0,
            "step": 102,
            "parameter": "w",
            "param_range": [9, 10],
        },
        {
            "seq": 7,
            "type": "rollback_requested",
            "rank": 0,
            "target_checkpoint": "safe-step-100",
            "reason": "coordinate-system-mismatch",
        },
    ]
    if completed:
        events.append(
            {
                "seq": 8,
                "type": "rollback_completed",
                "rank": 0,
                "checkpoint": "safe-step-100",
            }
        )
    return {
        "rank": 0,
        "parameters": [{"name": "w", "shape": [8]}, {"name": "other", "shape": [4]}],
        "old_mapping": {
            "shard_count": 64,
            "version": "parameter-64",
            "assignments": [
                {"parameter": "w", "shard": 0, "param_range": [0, 4], "shard_range": [0, 4]},
                {"parameter": "w", "shard": 1, "param_range": [4, 8], "shard_range": [0, 4]},
                {"parameter": "other", "shard": 0, "param_range": [0, 4], "shard_range": [4, 8]},
            ],
        },
        "new_mapping": {
            "shard_count": 80,
            "version": "parameter-80",
            "assignments": [
                {"parameter": "w", "shard": 0, "param_range": [0, 4], "shard_range": [0, 4]},
                {"parameter": "w", "shard": 1, "param_range": [4, 8], "shard_range": [0, 4]},
                {"parameter": "other", "shard": 0, "param_range": [0, 4], "shard_range": [4, 8]},
            ],
        },
        "optimizer_state": [],
        "recovery_events": events,
    }


class Migration64To80Tests(unittest.TestCase):
    def test_global_plan_reshapes_all_coordinates_and_translates_coordinates(self):
        request = make_64_to_80_request(rank="all")
        plan = build_recovery_plan(request)

        self.assertEqual(plan["status"], "ready")
        self.assertTrue(plan["safe_to_start_training"])
        self.assertEqual(plan["summary"]["issue_counts"], {})
        self.assertEqual(
            plan["mapping_validation"]["old_parameter"]["mapping"]["shard_count"], 64
        )
        self.assertEqual(
            plan["mapping_validation"]["new_parameter"]["mapping"]["shard_count"], 80
        )

        weight = next(parameter for parameter in plan["parameters"] if parameter["parameter"] == "model.weight")
        self.assertEqual(weight["status"], "migration_plan_ready")

        parameter_actions = weight["parameter_load"]["actions"]
        self.assertTrue(parameter_actions)
        self.assertTrue(all(action["status"] == "planned" for action in parameter_actions))
        self.assertEqual(sum(action["elements"] for action in parameter_actions), 1280)
        self.assertEqual(
            {action["target"]["shard"] for action in parameter_actions}, set(range(80))
        )

        optimizer = next(
            state for state in weight["optimizer_states"] if state["state_key"] == "exp_avg"
        )
        optimizer_actions = optimizer["actions"]
        self.assertEqual(sum(action["elements"] for action in optimizer_actions), 1280)
        self.assertEqual(
            {action["target"]["shard"] for action in optimizer_actions}, set(range(80))
        )
        self.assertTrue(
            any(action["source"]["shard"] != action["target"]["shard"] for action in optimizer_actions)
        )

        target_shard_one = [
            action for action in optimizer_actions if action["target"]["shard"] == 1
        ]
        by_segment = {tuple(action["segment_range"]): action for action in target_shard_one}
        self.assertEqual(set(by_segment), {(16, 20), (20, 32)})

        first = by_segment[(16, 20)]
        self.assertEqual(first["source"]["shard"], permuted_optimizer_shard(0))
        self.assertEqual(first["source"]["shard_range"], [144, 148])
        self.assertEqual(first["target"]["shard_range"], [0, 4])

        second = by_segment[(20, 32)]
        self.assertEqual(second["source"]["shard"], permuted_optimizer_shard(1))
        self.assertEqual(second["source"]["shard_range"], [128, 140])
        self.assertEqual(second["target"]["shard_range"], [4, 16])

        json.dumps(plan)

    def test_rank_zero_plan_only_owns_new_shard_zero(self):
        request = make_64_to_80_request(rank=0)
        plan = build_recovery_plan(request)

        self.assertEqual(plan["rank"], 0)
        weight = next(parameter for parameter in plan["parameters"] if parameter["parameter"] == "model.weight")
        bias = next(parameter for parameter in plan["parameters"] if parameter["parameter"] == "model.bias")

        self.assertEqual(weight["owned_new_shards"], [0])
        self.assertEqual(len(weight["parameter_load"]["actions"]), 1)
        parameter_action = weight["parameter_load"]["actions"][0]
        self.assertEqual(parameter_action["target"]["canonical_range"], [0, 16])
        self.assertEqual(parameter_action["source"]["shard"], 0)

        optimizer = next(
            state for state in weight["optimizer_states"] if state["state_key"] == "exp_avg"
        )
        self.assertEqual(len(optimizer["actions"]), 1)
        migration = optimizer["actions"][0]
        self.assertEqual(migration["segment_range"], [0, 16])
        self.assertEqual(migration["source"]["shard"], permuted_optimizer_shard(0))
        self.assertEqual(migration["source"]["shard_range"], [128, 144])
        self.assertEqual(migration["target"]["shard_range"], [0, 16])

        self.assertEqual(bias["status"], "not_owned_by_rank")
        self.assertIsNone(bias["legal_load"])


class MissingShardTests(unittest.TestCase):
    def test_missing_optimizer_shard_produces_recompute_scope(self):
        request = make_64_to_80_request(rank=0, missing=("old_optimizer", 0))
        plan = build_recovery_plan(request)

        self.assertFalse(plan["safe_to_start_training"])
        weight = next(parameter for parameter in plan["parameters"] if parameter["parameter"] == "model.weight")
        optimizer = next(
            state for state in weight["optimizer_states"] if state["state_key"] == "exp_avg"
        )
        self.assertTrue(
            any(action["status"] == "source_unavailable" for action in optimizer["actions"])
        )
        self.assertEqual(
            weight["recompute"]["optimizer_states"],
            [
                {
                    "parameter": "model.weight",
                    "state_key": "exp_avg",
                    "range": [0, 16],
                    "reason": "source_unavailable",
                },
                {
                    "parameter": "model.weight",
                    "state_key": "exp_avg_sq",
                    "range": [0, 16],
                    "reason": "source_unavailable",
                }
            ],
        )
        self.assertIn("model.weight", [entry["parameter"] for entry in plan["unmigratable_parameters"]])
        self.assertTrue(
            any(
                entry["parameter"] == "model.weight"
                and entry["range"] == [0, 16]
                for entry in plan["recompute_scope"]["optimizer_states"]
            )
        )
        self.assertTrue(plan["summary"]["missing_shards"])

    def test_missing_parameter_shard_blocks_parameter_load(self):
        request = make_64_to_80_request(rank=0, missing=("old_parameter", 0))
        plan = build_recovery_plan(request)

        weight = next(parameter for parameter in plan["parameters"] if parameter["parameter"] == "model.weight")
        self.assertFalse(weight["legal_load"])
        self.assertEqual(weight["status"], "blocked_parameter_load")
        self.assertTrue(
            any(
                action["status"] == "source_unavailable"
                for action in weight["parameter_load"]["actions"]
            )
        )
        unmigratable = next(
            entry for entry in plan["unmigratable_parameters"] if entry["parameter"] == "model.weight"
        )
        self.assertEqual(
            unmigratable["recovery_strategy"],
            "RESTORE_PARAMETER_SHARD_OR_AUTHORITATIVE_CHECKPOINT",
        )

    def test_missing_shard_recovery_event_updates_plan(self):
        events = [
            {
                "seq": 1,
                "type": "shard_missing",
                "rank": 0,
                "artifact": "old_optimizer",
                "shard": 0,
                "reason": "file_not_found",
            }
        ]
        request = make_64_to_80_request(rank=0, events=events)
        plan = build_recovery_plan(request)
        weight = next(parameter for parameter in plan["parameters"] if parameter["parameter"] == "model.weight")
        optimizer = next(
            state for state in weight["optimizer_states"] if state["state_key"] == "exp_avg"
        )
        self.assertTrue(
            any(recompute["reason"] == "source_unavailable" for recompute in optimizer["recompute_ranges"])
        )
        self.assertTrue(plan["recovery"]["missing_shard_events"])


class OverlapAndVersionTests(unittest.TestCase):
    def test_conflicting_overlap_is_blocked_and_reported(self):
        plan = build_recovery_plan(make_overlap_request(conflicting=True))
        parameter = next(item for item in plan["parameters"] if item["parameter"] == "w")

        self.assertEqual(parameter["status"], "blocked_parameter_load")
        self.assertIn([2, 4], parameter["parameter_load"]["problem_ranges"])
        self.assertIn("SHARD_OVERLAP_CONFLICT", {issue["code"] for issue in plan["issues"]})
        self.assertFalse(plan["safe_to_start_training"])
        unmigratable = next(entry for entry in plan["unmigratable_parameters"] if entry["parameter"] == "w")
        self.assertIn("SHARD_OVERLAP_CONFLICT", unmigratable["reasons"])

    def test_verified_duplicate_overlap_uses_deterministic_source(self):
        plan = build_recovery_plan(make_overlap_request(conflicting=False))
        parameter = next(item for item in plan["parameters"] if item["parameter"] == "w")

        self.assertEqual(parameter["status"], "migration_plan_ready")
        self.assertTrue(parameter["legal_load"])
        self.assertIn("SHARD_OVERLAP_DUPLICATE", {issue["code"] for issue in plan["issues"]})
        duplicated = [
            action
            for action in parameter["parameter_load"]["actions"]
            if action["status"] == "duplicate_selected"
        ]
        self.assertTrue(duplicated)
        self.assertEqual(duplicated[0]["source"]["shard"], 0)
        self.assertEqual(duplicated[0]["candidate_source_shards"], [0, 1])
        self.assertTrue(plan["safe_to_start_training"])

    def test_version_mismatch_blocks_optimizer_slice(self):
        request = make_64_to_80_request(rank=0, bad_optimizer_version=True)
        plan = build_recovery_plan(request)

        self.assertIn("VERSION_MISMATCH", {issue["code"] for issue in plan["issues"]})
        weight = next(parameter for parameter in plan["parameters"] if parameter["parameter"] == "model.weight")
        optimizer = next(
            state for state in weight["optimizer_states"] if state["state_key"] == "exp_avg"
        )
        self.assertTrue(
            any(action["status"] == "blocked_version" for action in optimizer["actions"])
        )
        self.assertTrue(
            any(entry["reason"] == "blocked_version" for entry in weight["recompute"]["optimizer_states"])
        )
        self.assertFalse(plan["safe_to_start_training"])


class RollbackTests(unittest.TestCase):
    def test_completed_rollback_routes_bad_gradient_and_computes_replay(self):
        plan = build_recovery_plan(make_rollback_request(completed=True))
        recovery = plan["recovery"]

        self.assertTrue(recovery["rollback_requested"])
        self.assertEqual(recovery["affected_steps"], [101, 102])
        self.assertEqual(len(recovery["unsafe_gradient_writes"]), 2)
        codes = {issue["code"] for issue in plan["issues"]}
        self.assertIn("GRADIENT_ROUTING_MISMATCH", codes)
        self.assertIn("GRADIENT_RANGE_INVALID", codes)

        rollback = plan["rollback"]
        self.assertTrue(rollback["required"])
        self.assertTrue(rollback["completed"])
        self.assertFalse(rollback["incomplete"])
        self.assertEqual(rollback["target"]["checkpoint"], "safe-step-100")
        action_names = [action["action"] for action in rollback["actions"]]
        self.assertIn("RESTORE_PARAMETER_SHARDS", action_names)
        self.assertIn("DISCARD_CONTAMINATED_STEPS", action_names)
        self.assertIn("RECOMPUTE_AFFECTED_RANGE", action_names)

        self.assertEqual(plan["recompute_scope"]["training_steps"], [101, 102])
        self.assertEqual(len(plan["recompute_scope"]["gradient_events"]), 2)
        self.assertFalse(plan["safe_to_start_training"])
        self.assertEqual(plan["status"], "recovery_with_recompute")

    def test_requested_but_incomplete_rollback_blocks_resume(self):
        plan = build_recovery_plan(make_rollback_request(completed=False))
        rollback = plan["rollback"]

        self.assertTrue(rollback["required"])
        self.assertTrue(rollback["incomplete"])
        self.assertEqual(plan["status"], "rollback_required")
        self.assertFalse(plan["safe_to_start_training"])
        self.assertTrue(
            any(action["action"] == "COMPLETE_ROLLBACK" for action in plan["next_actions"])
        )


class CliTests(unittest.TestCase):
    def test_cli_writes_plan_json(self):
        request = make_64_to_80_request(rank=0)
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "request.json"
            output_path = Path(directory) / "plan.json"
            input_path.write_text(json.dumps(request), encoding="utf-8")
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "shard_recovery.cli",
                    "--input",
                    str(input_path),
                    "--output",
                    str(output_path),
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            plan = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(plan["rank"], 0)
            self.assertIn("parameters", plan)

    def test_cli_fail_on_blocking_returns_nonzero(self):
        request = make_64_to_80_request(rank=0, missing=("old_optimizer", 0))
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "request.json"
            output_path = Path(directory) / "plan.json"
            input_path.write_text(json.dumps(request), encoding="utf-8")
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "shard_recovery.cli",
                    "--input",
                    str(input_path),
                    "--output",
                    str(output_path),
                    "--fail-on-blocking",
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            plan = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertTrue(plan["blocking_issues"])


if __name__ == "__main__":
    unittest.main()
