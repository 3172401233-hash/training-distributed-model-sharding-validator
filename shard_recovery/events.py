"""Recovery event processing, gradient routing checks, and rollback planning."""

from typing import Any, Dict, List, Optional, Sequence

from .mapping import as_integer, route_physical_write
from .model import ActionStatus, Issue, IssueCode, Severity


_TYPE_ALIASES = {
    "plan_validated": "PLAN_VALIDATED",
    "load_started": "LOAD_STARTED",
    "load_begin": "LOAD_STARTED",
    "shard_loaded": "SHARD_LOADED",
    "shard_load_succeeded": "SHARD_LOADED",
    "load_succeeded": "LOAD_SUCCEEDED",
    "load_completed": "LOAD_SUCCEEDED",
    "shard_missing": "SHARD_MISSING",
    "shard_unavailable": "SHARD_MISSING",
    "load_failed": "LOAD_FAILED",
    "training_started": "TRAINING_STARTED",
    "train_started": "TRAINING_STARTED",
    "training_stopped": "TRAINING_STOPPED",
    "stop_training": "TRAINING_STOPPED",
    "gradient_written": "GRADIENT_WRITTEN",
    "gradient_applied": "GRADIENT_WRITTEN",
    "grad_written": "GRADIENT_WRITTEN",
    "optimizer_step": "OPTIMIZER_STEP",
    "optimizer_update": "OPTIMIZER_STEP",
    "checkpoint_saved": "CHECKPOINT_SAVED",
    "checkpoint_created": "CHECKPOINT_SAVED",
    "save_checkpoint": "CHECKPOINT_SAVED",
    "rollback_requested": "ROLLBACK_REQUESTED",
    "rollback_started": "ROLLBACK_REQUESTED",
    "rollback_completed": "ROLLBACK_COMPLETED",
    "rollback_finished": "ROLLBACK_COMPLETED",
    "recompute_completed": "RECOMPUTE_COMPLETED",
}

_ARTIFACT_ALIASES = {
    "old": "old_parameter",
    "old_param": "old_parameter",
    "old_parameter": "old_parameter",
    "old_parameter_mapping": "old_parameter",
    "old_mapping": "old_parameter",
    "new": "new_parameter",
    "new_param": "new_parameter",
    "new_parameter": "new_parameter",
    "new_parameter_mapping": "new_parameter",
    "new_mapping": "new_parameter",
    "optimizer": "old_optimizer",
    "old_optimizer": "old_optimizer",
    "optimizer_state": "old_optimizer",
    "old_optimizer_mapping": "old_optimizer",
}


def normalize_event_type(value: Any) -> str:
    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    return _TYPE_ALIASES.get(text, text.upper())


def normalize_events(raw_events: Optional[Sequence[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []
    for index, raw_event in enumerate(raw_events or []):
        if not isinstance(raw_event, dict):
            raise ValueError("recovery_events[%d] must be an object" % index)
        event = dict(raw_event)
        event["type"] = normalize_event_type(raw_event.get("type", "UNKNOWN"))
        event["_order"] = index
        event["seq"] = as_integer(
            raw_event.get("seq", raw_event.get("sequence", index)), "event seq", index
        )
        normalized.append(event)
    return sorted(normalized, key=lambda event: (int(event["seq"]), int(event["_order"])))


def normalize_artifact(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    return _ARTIFACT_ALIASES.get(text, text)


def _event_rank(event: Dict[str, Any]) -> Optional[int]:
    return as_integer(event.get("rank"), "event rank")


def apply_events_to_availability(
    events: Sequence[Dict[str, Any]],
    availability: Dict[str, Optional[set]],
) -> List[Dict[str, Any]]:
    """Update source availability from explicit load/missing events."""

    changes: List[Dict[str, Any]] = []
    for event in events:
        event_type = event["type"]
        if event_type not in {"SHARD_LOADED", "LOAD_SUCCEEDED", "SHARD_MISSING", "LOAD_FAILED"}:
            continue
        artifact = normalize_artifact(event.get("artifact", event.get("mapping", event.get("source"))))
        if artifact is None:
            continue
        shard_value = event.get("shard", event.get("shard_id"))
        shards = shard_value if isinstance(shard_value, (list, tuple)) else [shard_value]
        for raw_shard in shards:
            shard = as_integer(raw_shard, "event shard")
            if shard is None:
                continue
            if availability.get(artifact) is None:
                availability[artifact] = set()
            available_set = availability[artifact]
            assert available_set is not None
            if event_type in {"SHARD_LOADED", "LOAD_SUCCEEDED"} and event.get("ok", True) is not False:
                available_set.add(shard)
                action = "available"
            else:
                available_set.discard(shard)
                action = "missing"
            changes.append({"seq": event["seq"], "artifact": artifact, "shard": shard, "change": action})
    return changes


def _checkpoint_summary(event: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "seq": event["seq"],
        "rank": _event_rank(event),
        "step": as_integer(event.get("step", event.get("global_step")), "checkpoint step"),
        "checkpoint": event.get("checkpoint")
        or event.get("checkpoint_name")
        or event.get("name")
        or event.get("path"),
    }


def analyze_recovery_events(
    events: Sequence[Dict[str, Any]],
    shape_by_name: Optional[Dict[str, int]] = None,
    new_mapping: Optional[Any] = None,
    rank: Optional[int] = None,
) -> Dict[str, Any]:
    shape_by_name = dict(shape_by_name or {})
    analysis: Dict[str, Any] = {
        "event_count": len(events),
        "rank": rank,
        "rank_filtered_events": 0,
        "training_started": False,
        "training_start_seq": None,
        "training_start_step": None,
        "training_stopped": False,
        "last_step": None,
        "checkpoints": [],
        "loaded_shards": [],
        "missing_shard_events": [],
        "gradient_writes": [],
        "unsafe_gradient_writes": [],
        "optimizer_steps": [],
        "rollback_requested": False,
        "rollback_completed": False,
        "rollback_request_event": None,
        "rollback_complete_event": None,
        "rollback_target": None,
        "affected_steps": [],
        "issues": [],
    }
    issues: List[Issue] = analysis["issues"]

    for event in events:
        event_rank = _event_rank(event)
        if rank is not None and event_rank is not None and event_rank != rank:
            analysis["rank_filtered_events"] += 1
            continue

        event_type = event["type"]
        step = as_integer(event.get("step", event.get("global_step")), "event step")
        if step is not None:
            analysis["last_step"] = step

        if event_type == "CHECKPOINT_SAVED":
            analysis["checkpoints"].append(_checkpoint_summary(event))

        elif event_type == "TRAINING_STARTED":
            analysis["training_started"] = True
            analysis["training_start_seq"] = event["seq"]
            analysis["training_start_step"] = step

        elif event_type == "TRAINING_STOPPED":
            analysis["training_stopped"] = True

        elif event_type == "OPTIMIZER_STEP" and step is not None:
            analysis["optimizer_steps"].append(step)

        elif event_type in {"SHARD_LOADED", "LOAD_SUCCEEDED"}:
            analysis["loaded_shards"].append(
                {
                    "seq": event["seq"],
                    "rank": event_rank,
                    "artifact": normalize_artifact(
                        event.get("artifact", event.get("mapping", event.get("source")))
                    ),
                    "shard": as_integer(event.get("shard", event.get("shard_id")), "shard"),
                    "version": event.get("mapping_version", event.get("version")),
                    "ok": event.get("ok", True),
                }
            )

        elif event_type in {"SHARD_MISSING", "LOAD_FAILED"}:
            analysis["missing_shard_events"].append(
                {
                    "seq": event["seq"],
                    "rank": event_rank,
                    "artifact": normalize_artifact(
                        event.get("artifact", event.get("mapping", event.get("source")))
                    ),
                    "shard": as_integer(event.get("shard", event.get("shard_id")), "shard"),
                    "reason": event.get("reason"),
                }
            )

        elif event_type == "GRADIENT_WRITTEN":
            write = _analyze_gradient_write(event, shape_by_name, new_mapping, issues)
            analysis["gradient_writes"].append(write["summary"])
            if write["unsafe"]:
                analysis["unsafe_gradient_writes"].append(write["summary"])

        elif event_type == "ROLLBACK_REQUESTED":
            analysis["rollback_requested"] = True
            analysis["rollback_request_event"] = {
                "seq": event["seq"],
                "rank": event_rank,
                "target_checkpoint": event.get("target_checkpoint")
                or event.get("checkpoint")
                or event.get("target"),
                "target_seq": as_integer(event.get("to_seq", event.get("target_seq")), "target seq"),
                "reason": event.get("reason"),
            }

        elif event_type == "ROLLBACK_COMPLETED":
            analysis["rollback_completed"] = True
            analysis["rollback_complete_event"] = {
                "seq": event["seq"],
                "rank": event_rank,
                "checkpoint": event.get("checkpoint")
                or event.get("target_checkpoint")
                or event.get("target"),
            }

    analysis["rollback_target"] = _resolve_rollback_target(analysis)
    safe_step = None
    target = analysis["rollback_target"]
    if target is not None:
        safe_step = target.get("step")
    if safe_step is None and analysis["training_start_step"] is not None:
        safe_step = analysis["training_start_step"]

    step_candidates = set(analysis["optimizer_steps"])
    for write in analysis["gradient_writes"]:
        if write.get("step") is not None:
            step_candidates.add(int(write["step"]))
    if safe_step is not None:
        affected = [step for step in step_candidates if step > safe_step]
    else:
        affected = list(step_candidates)
    analysis["affected_steps"] = sorted(set(affected))
    return analysis


def _analyze_gradient_write(
    event: Dict[str, Any],
    shape_by_name: Dict[str, int],
    new_mapping: Optional[Any],
    issues: List[Issue],
) -> Dict[str, Any]:
    parameter = event.get("parameter") or event.get("parameter_name") or event.get("name")
    parameter = str(parameter) if parameter is not None else None
    step = as_integer(event.get("step", event.get("global_step")), "gradient step")
    unsafe_reasons: List[str] = []
    routes: List[Dict[str, Any]] = []

    canonical_range = None
    raw_range = event.get("param_range", event.get("range", event.get("coordinate_range")))
    if isinstance(raw_range, (list, tuple)) and len(raw_range) == 2:
        canonical_range = [int(raw_range[0]), int(raw_range[1])]
    else:
        offset = as_integer(event.get("param_offset", event.get("offset")), "param offset")
        length = as_integer(event.get("length", event.get("num_elements", event.get("size"))), "length")
        if offset is not None and length is not None:
            canonical_range = [offset, offset + length]

    numel = shape_by_name.get(parameter) if parameter else None
    if parameter is None:
        unsafe_reasons.append(IssueCode.GRADIENT_PARAMETER_MISMATCH)
        issues.append(
            Issue(
                IssueCode.GRADIENT_PARAMETER_MISMATCH,
                Severity.ERROR,
                "Gradient write event has no parameter name",
            )
        )
    elif parameter not in shape_by_name:
        unsafe_reasons.append(IssueCode.GRADIENT_PARAMETER_MISMATCH)
        issues.append(
            Issue(
                IssueCode.GRADIENT_PARAMETER_MISMATCH,
                Severity.ERROR,
                "Gradient write targets unknown parameter %s" % parameter,
                parameter=parameter,
                details={"seq": event["seq"], "step": step},
            )
        )

    if canonical_range is not None and numel is not None:
        if canonical_range[0] < 0 or canonical_range[1] > numel or canonical_range[0] >= canonical_range[1]:
            unsafe_reasons.append(IssueCode.GRADIENT_RANGE_INVALID)
            issues.append(
                Issue(
                    IssueCode.GRADIENT_RANGE_INVALID,
                    Severity.ERROR,
                    "Gradient range %s is outside %s numel=%s"
                    % (canonical_range, parameter, numel),
                    parameter=parameter,
                    range=canonical_range,
                    details={"seq": event["seq"], "step": step},
                )
            )

    expected_parameter = event.get("expected_parameter") or event.get("intended_parameter")
    if expected_parameter is not None and str(expected_parameter) != parameter:
        unsafe_reasons.append(IssueCode.GRADIENT_PARAMETER_MISMATCH)
        issues.append(
            Issue(
                IssueCode.GRADIENT_PARAMETER_MISMATCH,
                Severity.ERROR,
                "Gradient intended for %s but event names %s" % (expected_parameter, parameter),
                parameter=parameter,
                details={"expected_parameter": expected_parameter, "seq": event["seq"], "step": step},
            )
        )

    shard = as_integer(event.get("shard", event.get("shard_id")), "gradient shard")
    length = as_integer(event.get("length", event.get("num_elements", event.get("size"))), "gradient length")
    if new_mapping is not None and shard is not None and length is not None:
        physical_start = as_integer(
            event.get("shard_offset", event.get("physical_offset", event.get("offset", 0))),
            "physical offset",
            default=0,
        ) or 0
        routes = route_physical_write(new_mapping, shard, physical_start, length)
        if not routes:
            unsafe_reasons.append(IssueCode.GRADIENT_LOCATION_UNMAPPED)
            issues.append(
                Issue(
                    IssueCode.GRADIENT_LOCATION_UNMAPPED,
                    Severity.ERROR,
                    "Gradient physical write shard=%s offset=%s length=%s cannot be routed by new mapping"
                    % (shard, physical_start, length),
                    parameter=parameter,
                    shard=shard,
                    details={"seq": event["seq"], "step": step, "physical_start": physical_start},
                )
            )
        else:
            routed_parameters = {route["parameter"] for route in routes}
            mismatched = [route for route in routes if route["parameter"] != parameter]
            if mismatched or len(routed_parameters) > 1:
                unsafe_reasons.append(IssueCode.GRADIENT_ROUTING_MISMATCH)
                issues.append(
                    Issue(
                        IssueCode.GRADIENT_ROUTING_MISMATCH,
                        Severity.ERROR,
                        "Gradient write on shard %s routes to %s instead of %s"
                        % (shard, sorted(routed_parameters), parameter),
                        parameter=parameter,
                        shard=shard,
                        details={
                            "seq": event["seq"],
                            "step": step,
                            "physical_start": physical_start,
                            "routes": routes,
                        },
                    )
                )

    summary = {
        "seq": event["seq"],
        "rank": _event_rank(event),
        "step": step,
        "parameter": parameter,
        "canonical_range": canonical_range,
        "shard": shard,
        "physical_start": None
        if shard is None
        else as_integer(
            event.get("shard_offset", event.get("physical_offset", event.get("offset", 0))),
            "physical offset",
            default=0,
        ),
        "length": length,
        "routes": routes,
        "unsafe": bool(unsafe_reasons),
        "reasons": sorted(set(unsafe_reasons)),
    }
    return {"summary": summary, "unsafe": bool(unsafe_reasons)}


def _resolve_rollback_target(analysis: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    request_event = analysis.get("rollback_request_event")
    complete_event = analysis.get("rollback_complete_event")
    checkpoints = analysis["checkpoints"]

    if request_event is not None:
        target_seq = request_event.get("target_seq")
        if target_seq is not None:
            for checkpoint in checkpoints:
                if checkpoint["seq"] == target_seq:
                    return checkpoint
        target_name = request_event.get("target_checkpoint")
        if target_name is not None:
            for checkpoint in reversed(checkpoints):
                if str(checkpoint.get("checkpoint")) == str(target_name):
                    return checkpoint
        request_seq = request_event["seq"]
        candidates = [cp for cp in checkpoints if int(cp["seq"]) <= int(request_seq)]
        if candidates:
            return candidates[-1]

    if complete_event is not None and complete_event.get("checkpoint") is not None:
        target_name = complete_event["checkpoint"]
        for checkpoint in reversed(checkpoints):
            if str(checkpoint.get("checkpoint")) == str(target_name):
                return checkpoint
        return {
            "seq": complete_event["seq"],
            "step": None,
            "checkpoint": target_name,
            "rank": complete_event.get("rank"),
        }

    if checkpoints:
        return checkpoints[-1]
    return None


def build_rollback_plan(
    analysis: Dict[str, Any],
    blocking_issue_count: int = 0,
    recompute_required: bool = False,
) -> Dict[str, Any]:
    unsafe_count = len(analysis["unsafe_gradient_writes"])
    requested = bool(analysis["rollback_requested"])
    completed = bool(analysis["rollback_completed"])
    needs_rollback = requested or unsafe_count > 0 or (
        analysis["training_started"] and blocking_issue_count > 0
    )
    target = analysis.get("rollback_target")
    steps = analysis.get("affected_steps", [])

    actions: List[Dict[str, Any]] = []
    if needs_rollback:
        restore_status = ActionStatus.COMPLETED if completed else ActionStatus.PENDING
        actions.extend(
            [
                {
                    "order": 1,
                    "action": "STOP_TRAINING",
                    "description": "Stop the affected rank and reject further gradient writes.",
                    "status": ActionStatus.COMPLETED
                    if analysis["training_stopped"] or completed
                    else ActionStatus.PENDING,
                },
                {
                    "order": 2,
                    "action": "FREEZE_CONTAMINATED_GRADIENTS",
                    "description": "Discard or quarantine gradients written under inconsistent coordinates.",
                    "status": restore_status,
                    "details": {"unsafe_gradient_writes": unsafe_count},
                },
                {
                    "order": 3,
                    "action": "VERIFY_ROLLBACK_CHECKPOINT",
                    "description": "Verify checkpoint identity, version, checksums, and shard coverage.",
                    "status": restore_status,
                    "target": target,
                },
                {
                    "order": 4,
                    "action": "RESTORE_PARAMETER_SHARDS",
                    "description": "Restore parameter tensors through the validated old-to-new coordinate map.",
                    "status": restore_status,
                    "target": target,
                },
                {
                    "order": 5,
                    "action": "RESTORE_OR_RESET_OPTIMIZER_STATE",
                    "description": "Migrate safe optimizer slices; reset and recompute blocked or missing slices.",
                    "status": ActionStatus.PENDING,
                },
                {
                    "order": 6,
                    "action": "VERIFY_NEW_SHARD_MAPPING",
                    "description": "Reload each rank and verify physical-to-logical routing before training.",
                    "status": ActionStatus.PENDING,
                },
                {
                    "order": 7,
                    "action": "DISCARD_CONTAMINATED_STEPS",
                    "description": "Mark steps after the safe checkpoint as invalid and exclude them from resume.",
                    "status": restore_status,
                    "steps": steps,
                },
                {
                    "order": 8,
                    "action": "RECOMPUTE_AFFECTED_RANGE",
                    "description": "Replay data/gradients for affected steps or rebuild optimizer moments.",
                    "status": ActionStatus.PENDING,
                    "required": recompute_required or bool(steps),
                },
                {
                    "order": 9,
                    "action": "RESUME_TRAINING_AFTER_VALIDATION",
                    "description": "Resume only after all mapping checks and recomputation are complete.",
                    "status": ActionStatus.PENDING,
                },
            ]
        )

    return {
        "required": bool(needs_rollback),
        "requested": requested,
        "completed": completed,
        "incomplete": bool(needs_rollback and not completed),
        "target": target,
        "discarded_steps": steps,
        "unsafe_gradient_write_count": unsafe_count,
        "actions": actions,
    }
