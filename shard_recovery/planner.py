"""Deterministic legal-load and migration planning for 64 -> 80 shards."""

from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Set, Union

from .events import (
    analyze_recovery_events,
    build_rollback_plan,
    normalize_artifact,
    normalize_events,
)
from .geometry import merge_intervals
from .mapping import analyze_mapping, as_integer, parse_mapping, parse_parameters, partition_target
from .model import ActionStatus, Issue, IssueCode, Severity, ShardMapping


ARTIFACTS = ("old_parameter", "new_parameter", "old_optimizer", "new_optimizer")
OLD_MAPPING_KEYS = ("old_mapping", "old_parameter_mapping", "old_parameter_shard_mapping")
NEW_MAPPING_KEYS = ("new_mapping", "new_parameter_mapping", "new_parameter_shard_mapping")


def _resolve_rank(rank: Any) -> Union[int, str]:
    if rank is None:
        return "all"
    if isinstance(rank, bool):
        raise ValueError("rank must be an integer or 'all'")
    if isinstance(rank, int):
        if rank < 0:
            raise ValueError("rank must be non-negative")
        return rank
    if isinstance(rank, str):
        text = rank.strip().lower()
        if text in {"all", "*", "any", "-1"}:
            return "all"
        value = int(text)
        if value < 0:
            raise ValueError("rank must be non-negative")
        return value
    raise ValueError("rank must be an integer or 'all'")


class RecoveryPlanner:
    """Build a JSON-serializable recovery plan from a plain request dict."""

    def __init__(self, request: Dict[str, Any], rank_override: Any = None) -> None:
        if not isinstance(request, dict):
            raise ValueError("request must be a JSON-like object")
        self.request = request
        self.rank = _resolve_rank(rank_override if rank_override is not None else request.get("rank", "all"))

        self.parameters = parse_parameters(request.get("parameters") or [])
        self.shape_by_name = {parameter["name"]: int(parameter["numel"]) for parameter in self.parameters}

        self.old_param = parse_mapping(self._required_raw(OLD_MAPPING_KEYS), "old_parameter")
        self.new_param = parse_mapping(self._required_raw(NEW_MAPPING_KEYS), "new_parameter")
        self.old_optimizer = self._parse_optimizer_mapping()

        self.allowed_shards: Dict[str, Optional[Set[int]]] = {artifact: None for artifact in ARTIFACTS}
        self.unavailable_shards: Dict[str, Set[int]] = {artifact: set() for artifact in ARTIFACTS}
        self._parse_availability()

        self.shard_owners: Dict[str, Dict[int, int]] = {artifact: {} for artifact in ARTIFACTS}
        self._parse_shard_owners()

        self.events = normalize_events(request.get("recovery_events") or [])
        self._apply_event_availability()

        self.reports: Dict[str, Any] = {
            "old_parameter": analyze_mapping(
                self.old_param,
                self.parameters,
                self.allowed_shards["old_parameter"],
                self.unavailable_shards["old_parameter"],
            ),
            "new_parameter": analyze_mapping(
                self.new_param,
                self.parameters,
                self.allowed_shards["new_parameter"],
                self.unavailable_shards["new_parameter"],
            ),
            "old_optimizer": analyze_mapping(
                self.old_optimizer,
                self.parameters,
                self.allowed_shards["old_optimizer"],
                self.unavailable_shards["old_optimizer"],
            ),
        }

        self.issues: List[Issue] = []
        for report in self.reports.values():
            self.issues.extend(report.issues)

        self.blocked_artifacts: Set[str] = set()
        self.blocked_fragment_keys: Set[tuple] = set()
        self._apply_version_policy()

        event_rank = None if self.rank == "all" else int(self.rank)
        self.event_analysis = analyze_recovery_events(
            self.events, self.shape_by_name, self.new_param, event_rank
        )
        self.issues.extend(self.event_analysis["issues"])
        self._add_event_version_issues()

        self.optimizer_by_param_state: Dict[tuple, List[Any]] = {}
        for fragment in self.old_optimizer.fragments:
            key = (fragment.parameter, fragment.state_key or "default")
            self.optimizer_by_param_state.setdefault(key, []).append(fragment)

    def _required_raw(self, keys: Sequence[str]) -> Any:
        for key in keys:
            if key in self.request and self.request[key] is not None:
                return self.request[key]
        raise ValueError("Request is missing one of mapping keys: %s" % ", ".join(keys))

    def _parse_optimizer_mapping(self) -> ShardMapping:
        optimizer_raw = None
        for key in ("old_optimizer_mapping", "optimizer_mapping", "old_optimizer"):
            if key in self.request and self.request[key] is not None:
                optimizer_raw = self.request[key]
                break
        if optimizer_raw is not None:
            return parse_mapping(optimizer_raw, "old_optimizer")

        optimizer_state = self.request.get("optimizer_state") or []
        if not isinstance(optimizer_state, list):
            raise ValueError("optimizer_state must be a list")
        shard_count = as_integer(
            self.request.get("optimizer_shard_count", self.request.get("old_optimizer_shard_count")),
            "optimizer_shard_count",
        )
        if shard_count is None:
            max_shard = -1
            for entry in optimizer_state:
                if isinstance(entry, dict):
                    shard = as_integer(entry.get("shard", entry.get("shard_id")), "optimizer shard")
                    if shard is not None:
                        max_shard = max(max_shard, shard)
            shard_count = max_shard + 1 if max_shard >= 0 else 1

        return parse_mapping(
            {
                "shard_count": shard_count,
                "version": self.request.get("optimizer_version", self.request.get("old_optimizer_version")),
                "coordinate_system": self.request.get(
                    "optimizer_coordinate_system", "optimizer-flat-v1"
                ),
                "assignments": optimizer_state,
            },
            "old_optimizer",
        )

    def _parse_availability(self) -> None:
        raw_availability = self.request.get("available_shards") or {}
        if isinstance(raw_availability, dict):
            for key, value in raw_availability.items():
                artifact = normalize_artifact(key)
                if artifact in self.allowed_shards and isinstance(value, (list, tuple, set)):
                    self.allowed_shards[artifact] = {int(shard) for shard in value}

        for item in self.request.get("missing_shards") or []:
            if not isinstance(item, dict):
                continue
            artifact = normalize_artifact(item.get("artifact", item.get("mapping", item.get("source"))))
            shard = as_integer(item.get("shard", item.get("shard_id")), "missing shard")
            if artifact in self.unavailable_shards and shard is not None:
                self.unavailable_shards[artifact].add(int(shard))

    def _parse_shard_owners(self) -> None:
        raw_owners = self.request.get("shard_owners") or {}
        if not isinstance(raw_owners, dict):
            return
        for key, value in raw_owners.items():
            if isinstance(value, dict):
                artifact = normalize_artifact(key)
                if artifact in self.shard_owners:
                    for shard_key, rank_value in value.items():
                        self.shard_owners[artifact][int(shard_key)] = int(rank_value)
            elif str(key).isdigit() and isinstance(value, (int, str)):
                self.shard_owners["new_parameter"][int(key)] = int(value)

        raw_shard_ranks = self.request.get("shard_ranks") or {}
        if isinstance(raw_shard_ranks, dict):
            for key, value in raw_shard_ranks.items():
                if str(key).isdigit():
                    self.shard_owners["new_parameter"][int(key)] = int(value)

    def _apply_event_availability(self) -> None:
        for event in self.events:
            event_type = event["type"]
            artifact = normalize_artifact(
                event.get("artifact", event.get("mapping", event.get("source")))
            )
            shard_value = event.get("shard", event.get("shard_id"))
            shards = shard_value if isinstance(shard_value, (list, tuple)) else [shard_value]
            for raw_shard in shards:
                shard = as_integer(raw_shard, "event shard")
                if artifact not in self.unavailable_shards or shard is None:
                    continue
                if event_type in {"SHARD_MISSING", "LOAD_FAILED"}:
                    self.unavailable_shards[artifact].add(int(shard))
                elif event_type in {"SHARD_LOADED", "LOAD_SUCCEEDED"} and event.get("ok", True) is not False:
                    self.unavailable_shards[artifact].discard(int(shard))
                    if self.allowed_shards[artifact] is not None:
                        self.allowed_shards[artifact].add(int(shard))

    def _mapping_by_artifact(self, artifact: str) -> ShardMapping:
        return {
            "old_parameter": self.old_param,
            "new_parameter": self.new_param,
            "old_optimizer": self.old_optimizer,
        }[artifact]

    def _owns_new_fragment(self, fragment: Any) -> bool:
        if self.rank == "all":
            return True
        rank = int(self.rank)
        if fragment.rank is not None:
            return fragment.rank == rank
        owner = self.shard_owners["new_parameter"].get(fragment.shard)
        if owner is not None:
            return owner == rank
        return fragment.shard == rank

    def _source_block_status(self, fragment: Any, artifact: str) -> Optional[str]:
        if artifact in self.blocked_artifacts or fragment.key() in self.blocked_fragment_keys:
            return ActionStatus.BLOCKED_VERSION
        allowed = self.allowed_shards.get(artifact)
        if allowed is not None and fragment.shard not in allowed:
            return ActionStatus.SOURCE_UNAVAILABLE
        if fragment.shard in self.unavailable_shards.get(artifact, set()):
            return ActionStatus.SOURCE_UNAVAILABLE
        return None

    def _apply_version_policy(self) -> None:
        expected_versions = self.request.get("expected_versions") or {}
        if not isinstance(expected_versions, dict):
            return
        role_mapping = {
            "old_parameter": self.old_param,
            "old_mapping": self.old_param,
            "new_parameter": self.new_param,
            "new_mapping": self.new_param,
            "old_optimizer": self.old_optimizer,
            "optimizer_mapping": self.old_optimizer,
            "optimizer": self.old_optimizer,
        }
        for role, expected_version in expected_versions.items():
            if role == "optimizer_state":
                for fragment in self.old_optimizer.fragments:
                    if fragment.version is not None and str(fragment.version) != str(expected_version):
                        self._add_version_issue(
                            "Optimizer state %s/%s shard %s has version %s, expected %s"
                            % (
                                fragment.parameter,
                                fragment.state_key or "default",
                                fragment.shard,
                                fragment.version,
                                expected_version,
                            ),
                            fragment.parameter,
                            fragment.shard,
                            [fragment.param_start, fragment.param_end],
                        )
                        self.blocked_fragment_keys.add(fragment.key())
                continue

            mapping = role_mapping.get(role)
            if mapping is None or mapping.version is None:
                continue
            if str(mapping.version) != str(expected_version):
                self._add_version_issue(
                    "%s version is %s, expected %s" % (mapping.name, mapping.version, expected_version),
                    mapping_parameter=None,
                )
                self.blocked_artifacts.add(mapping.name)

        for mapping in (self.old_param, self.new_param, self.old_optimizer):
            fragment_versions = {
                fragment.version for fragment in mapping.fragments if fragment.version is not None
            }
            if len(fragment_versions) > 1:
                self._add_version_issue(
                    "Mapping %s contains mixed fragment versions: %s"
                    % (mapping.name, sorted(fragment_versions))
                )
                self.blocked_artifacts.add(mapping.name)

            if mapping.version is not None:
                for fragment in mapping.fragments:
                    if fragment.version is not None and str(fragment.version) != str(mapping.version):
                        self._add_version_issue(
                            "Fragment %s/%s shard %s version %s differs from mapping version %s"
                            % (
                                fragment.parameter,
                                fragment.state_key or "default",
                                fragment.shard,
                                fragment.version,
                                mapping.version,
                            ),
                            fragment.parameter,
                            fragment.shard,
                            [fragment.param_start, fragment.param_end],
                        )
                        self.blocked_fragment_keys.add(fragment.key())

    def _add_version_issue(
        self,
        message: str,
        mapping_parameter: Optional[str] = None,
        shard: Optional[int] = None,
        range_value: Optional[List[int]] = None,
    ) -> None:
        self.issues.append(
            Issue(
                IssueCode.VERSION_MISMATCH,
                Severity.ERROR,
                message,
                parameter=mapping_parameter,
                shard=shard,
                range=range_value,
            )
        )

    def _add_event_version_issues(self) -> None:
        for loaded in self.event_analysis["loaded_shards"]:
            version = loaded.get("version")
            artifact = loaded.get("artifact")
            if version is None or artifact not in {"old_parameter", "new_parameter", "old_optimizer"}:
                continue
            mapping = self._mapping_by_artifact(artifact)
            if mapping.version is not None and str(version) != str(mapping.version):
                self.issues.append(
                    Issue(
                        IssueCode.EVENT_VERSION_MISMATCH,
                        Severity.ERROR,
                        "Recovery event loaded %s shard %s with version %s but plan expects %s"
                        % (artifact, loaded.get("shard"), version, mapping.version),
                        shard=loaded.get("shard"),
                        details={"seq": loaded.get("seq"), "artifact": artifact},
                    )
                )

    def _target_location(self, target: Any, segment: List[int], artifact: str = "new_parameter") -> Dict[str, Any]:
        target_rank = target.rank
        if target_rank is None and isinstance(self.rank, int):
            target_rank = self.rank
        return {
            "artifact": artifact,
            "shard": target.shard,
            "rank": target_rank,
            "canonical_range": list(segment),
            "shard_range": target.physical_range_for(segment[0], segment[1]),
            "version": self.new_param.version,
            "coordinate_system": self.new_param.coordinate_system,
            "layout": "aligned_with_new_parameter_mapping",
        }

    def _source_location(self, fragment: Any, segment: List[int], artifact: str) -> Dict[str, Any]:
        mapping = self._mapping_by_artifact(artifact)
        return {
            "artifact": artifact,
            "shard": fragment.shard,
            "canonical_range": list(segment),
            "shard_range": fragment.physical_range_for(segment[0], segment[1]),
            "version": fragment.version or mapping.version,
            "checksum": fragment.checksum,
            "coordinate_system": fragment.coordinate_system or mapping.coordinate_system,
        }

    def _slice_action(
        self,
        action_name: str,
        parameter_name: str,
        target: Any,
        slice_item: Dict[str, Any],
        source_artifact: str,
        target_artifact: str,
        state_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        segment = list(slice_item["segment_range"])
        fragment = slice_item.get("fragment")
        action: Dict[str, Any] = {
            "action": action_name,
            "status": slice_item["status"],
            "parameter": parameter_name,
            "state_key": state_key,
            "rank": self.rank if isinstance(self.rank, int) else (target.rank if target.rank is not None else None),
            "elements": segment[1] - segment[0],
            "segment_range": segment,
            "target": self._target_location(target, segment, target_artifact),
            "source": None,
        }
        if fragment is not None:
            block_status = self._source_block_status(fragment, source_artifact)
            if block_status is not None:
                action["status"] = block_status
            elif slice_item.get("duplicate"):
                action["status"] = ActionStatus.DUPLICATE_SELECTED
            action["source"] = self._source_location(fragment, segment, source_artifact)
            if slice_item.get("candidate_shards") is not None:
                action["candidate_source_shards"] = slice_item["candidate_shards"]
        return action

    def plan_parameter(self, parameter_name: str) -> Dict[str, Any]:
        new_fragments = [
            fragment
            for fragment in self.new_param.fragments
            if fragment.parameter == parameter_name and self._owns_new_fragment(fragment)
        ]
        old_fragments = [
            fragment for fragment in self.old_param.fragments if fragment.parameter == parameter_name
        ]
        old_coverage = self.reports["old_parameter"].coverage.get(parameter_name)
        old_blocked = old_coverage.blocked_overlap_ranges if old_coverage is not None else []

        parameter_actions: List[Dict[str, Any]] = []
        parameter_problem_ranges: List[tuple] = []
        for target in new_fragments:
            slices = partition_target(
                target.param_start, target.param_end, old_fragments, old_blocked
            )
            for slice_item in slices:
                action = self._slice_action(
                    "RESHARD_PARAMETER_SLICE",
                    parameter_name,
                    target,
                    slice_item,
                    "old_parameter",
                    "new_parameter",
                )
                parameter_actions.append(action)
                if action["status"] not in {ActionStatus.PLANNED, ActionStatus.DUPLICATE_SELECTED}:
                    parameter_problem_ranges.append(tuple(action["segment_range"]))

            target_block = self._source_block_status(target, "new_parameter")
            if target_block is not None:
                parameter_problem_ranges.append((target.param_start, target.param_end))
                for action in parameter_actions[-len(slices):]:
                    action["status"] = target_block

        optimizer_plans: List[Dict[str, Any]] = []
        optimizer_recompute_entries: List[Dict[str, Any]] = []
        state_keys = sorted(
            {
                fragment.state_key or "default"
                for fragment in self.old_optimizer.fragments
                if fragment.parameter == parameter_name
            }
        )
        for state_key in state_keys:
            optimizer_fragments = self.optimizer_by_param_state[(parameter_name, state_key)]
            coverage_key = parameter_name if state_key == "default" else "%s\x00%s" % (
                parameter_name,
                state_key,
            )
            optimizer_coverage = self.reports["old_optimizer"].coverage.get(coverage_key)
            optimizer_blocked = (
                optimizer_coverage.blocked_overlap_ranges if optimizer_coverage is not None else []
            )
            actions: List[Dict[str, Any]] = []
            state_problems: List[Dict[str, Any]] = []
            for target in new_fragments:
                slices = partition_target(
                    target.param_start,
                    target.param_end,
                    optimizer_fragments,
                    optimizer_blocked,
                )
                for slice_item in slices:
                    action = self._slice_action(
                        "MIGRATE_OPTIMIZER_STATE",
                        parameter_name,
                        target,
                        slice_item,
                        "old_optimizer",
                        "new_optimizer",
                        state_key=state_key,
                    )
                    actions.append(action)
                    if action["status"] not in {
                        ActionStatus.PLANNED,
                        ActionStatus.DUPLICATE_SELECTED,
                    }:
                        state_problems.append(
                            {
                                "range": list(action["segment_range"]),
                                "reason": action["status"],
                            }
                        )

            recompute_ranges: List[Dict[str, Any]] = []
            by_reason: Dict[str, List[tuple]] = {}
            for problem in state_problems:
                by_reason.setdefault(problem["reason"], []).append(tuple(problem["range"]))
            for reason, ranges in sorted(by_reason.items()):
                for merged_range in merge_intervals(ranges):
                    recompute_ranges.append({"range": list(merged_range), "reason": reason})
                    optimizer_recompute_entries.append(
                        {
                            "parameter": parameter_name,
                            "state_key": state_key,
                            "range": list(merged_range),
                            "reason": reason,
                        }
                    )

            migratable: Optional[bool]
            if not actions:
                migratable = None
            else:
                migratable = not state_problems
            optimizer_plans.append(
                {
                    "state_key": state_key,
                    "migratable": migratable,
                    "actions": actions,
                    "recompute_ranges": recompute_ranges,
                }
            )

        issue_dicts = [
            issue.to_dict() for issue in self.issues if issue.parameter == parameter_name
        ]
        merged_parameter_problems = [list(item) for item in merge_intervals(parameter_problem_ranges)]
        owned = bool(new_fragments)
        if not owned and self.rank != "all":
            status = "not_owned_by_rank"
            legal_load: Optional[bool] = None
            unmigratable = False
        else:
            legal_load = owned and not merged_parameter_problems
            recompute_required = bool(optimizer_recompute_entries)
            unmigratable = not legal_load or recompute_required
            if not legal_load:
                status = "blocked_parameter_load"
            elif recompute_required:
                status = "optimizer_recompute_required"
            elif parameter_actions or any(
                optimizer_plan["actions"] for optimizer_plan in optimizer_plans
            ):
                status = "migration_plan_ready"
            else:
                status = "ready"

        shape = next(
            (parameter["shape"] for parameter in self.parameters if parameter["name"] == parameter_name),
            None,
        )
        return {
            "parameter": parameter_name,
            "shape": shape,
            "numel": self.shape_by_name.get(parameter_name),
            "rank": self.rank,
            "status": status,
            "legal_load": legal_load,
            "owned_new_shards": sorted({fragment.shard for fragment in new_fragments}),
            "parameter_load": {
                "legal": legal_load,
                "actions": parameter_actions,
                "problem_ranges": merged_parameter_problems,
            },
            "optimizer_states": optimizer_plans,
            "recompute": {
                "required": bool(optimizer_recompute_entries),
                "optimizer_states": optimizer_recompute_entries,
            },
            "unmigratable": unmigratable,
            "issues": issue_dicts,
        }

    def _build_recompute_scope(
        self, optimizer_entries: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        grouped: Dict[tuple, List[Any]] = {}
        for entry in optimizer_entries:
            key = (entry["parameter"], entry["state_key"], entry["reason"])
            grouped.setdefault(key, []).append(tuple(entry["range"]))

        optimizer_states: List[Dict[str, Any]] = []
        coordinate_ranges: List[Dict[str, Any]] = []
        for (parameter_name, state_key, reason), ranges in sorted(grouped.items()):
            for merged_range in merge_intervals(ranges):
                item = {
                    "parameter": parameter_name,
                    "state_key": state_key,
                    "range": [merged_range[0], merged_range[1]],
                    "reason": reason,
                }
                optimizer_states.append(item)
                coordinate_ranges.append(
                    {
                        "parameter": parameter_name,
                        "state_key": state_key,
                        "range": list(merged_range),
                        "reason": reason,
                        "strategy": "reset_optimizer_slice_and_replay_gradients",
                    }
                )

        gradient_events: List[Dict[str, Any]] = []
        affected_steps = self.event_analysis["affected_steps"]
        for write in self.event_analysis["gradient_writes"]:
            if write.get("unsafe") or write.get("step") in affected_steps:
                gradient_events.append(
                    {
                        "seq": write.get("seq"),
                        "step": write.get("step"),
                        "parameter": write.get("parameter"),
                        "range": write.get("canonical_range"),
                        "shard": write.get("shard"),
                        "reason": write.get("reasons") or ["CONTAMINATED_ROLLBACK_WINDOW"],
                        "unsafe": bool(write.get("unsafe")),
                    }
                )

        event_ranks = sorted(
            {
                event_rank
                for event_rank in [
                    event.get("rank") for event in self.events if event.get("rank") is not None
                ]
                if isinstance(event_rank, int)
            }
        )
        ranks = [int(self.rank)] if isinstance(self.rank, int) else event_ranks
        return {
            "required": bool(optimizer_states or gradient_events),
            "optimizer_states": optimizer_states,
            "coordinate_ranges": coordinate_ranges,
            "gradient_events": gradient_events,
            "training_steps": affected_steps,
            "ranks": ranks,
            "strategy": (
                "Do not reuse optimizer moments or gradients written under mismatched coordinates; "
                "restore the safe checkpoint, migrate verified slices, and replay the affected steps."
            ),
        }

    def _event_analysis_dict(self) -> Dict[str, Any]:
        data = {key: value for key, value in self.event_analysis.items() if key != "issues"}
        data["issues"] = [issue.to_dict() for issue in self.event_analysis["issues"]]
        return data

    def _build_unmigratable(self, plans: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        result: List[Dict[str, Any]] = []
        for plan in plans:
            if not plan["unmigratable"]:
                continue
            reasons = {
                issue["code"]
                for issue in plan["issues"]
                if issue["severity"] == Severity.ERROR
            }
            optimizer_ranges: List[Dict[str, Any]] = []
            for optimizer_plan in plan["optimizer_states"]:
                for recompute_range in optimizer_plan["recompute_ranges"]:
                    reasons.add(recompute_range["reason"])
                    optimizer_ranges.append(
                        {
                            "state_key": optimizer_plan["state_key"],
                            "range": recompute_range["range"],
                            "reason": recompute_range["reason"],
                        }
                    )
            parameter_ranges = plan["parameter_load"]["problem_ranges"]
            if not plan["legal_load"]:
                strategy = "RESTORE_PARAMETER_SHARD_OR_AUTHORITATIVE_CHECKPOINT"
            else:
                strategy = "RECOMPUTE_OPTIMIZER_STATE_FOR_LISTED_RANGES"
            result.append(
                {
                    "parameter": plan["parameter"],
                    "rank": plan["rank"],
                    "reasons": sorted(reasons),
                    "parameter_ranges": parameter_ranges,
                    "optimizer_ranges": optimizer_ranges,
                    "recovery_strategy": strategy,
                }
            )
        return result

    def _summary(
        self,
        plans: List[Dict[str, Any]],
        recompute_scope: Dict[str, Any],
        rollback: Dict[str, Any],
        blocking_issues: List[Issue],
    ) -> Dict[str, Any]:
        status_counts = Counter(plan["status"] for plan in plans)
        action_status_counts = Counter()
        action_type_counts = Counter()
        for plan in plans:
            for action in plan["parameter_load"]["actions"]:
                action_status_counts[action["status"]] += 1
                action_type_counts[action["action"]] += 1
            for optimizer_plan in plan["optimizer_states"]:
                for action in optimizer_plan["actions"]:
                    action_status_counts[action["status"]] += 1
                    action_type_counts[action["action"]] += 1

        issue_counts = Counter(issue.code for issue in self.issues)
        severity_counts = Counter(issue.severity for issue in self.issues)
        missing_shards: List[Dict[str, Any]] = []
        seen_missing = set()
        for artifact, report in self.reports.items():
            for shard in report.unavailable_shards:
                key = (artifact, shard)
                if key not in seen_missing:
                    seen_missing.add(key)
                    missing_shards.append({"artifact": artifact, "shard": shard})
        for event in self.event_analysis["missing_shard_events"]:
            key = (event.get("artifact"), event.get("shard"))
            if key not in seen_missing and event.get("shard") is not None:
                seen_missing.add(key)
                missing_shards.append({"artifact": event.get("artifact"), "shard": event.get("shard")})

        overlap_count = 0
        overlap_conflict_count = 0
        overlap_details: List[Dict[str, Any]] = []
        for artifact, report in self.reports.items():
            for coverage in report.coverage.values():
                for segment in coverage.overlap_segments:
                    overlap_count += 1
                    if segment["code"] == IssueCode.SHARD_OVERLAP_CONFLICT:
                        overlap_conflict_count += 1
                    overlap_details.append(
                        {
                            "artifact": artifact,
                            "parameter": coverage.parameter,
                            "state_key": coverage.state_key,
                            "range": segment["range"],
                            "code": segment["code"],
                            "shards": segment["shards"],
                        }
                    )

        return {
            "parameter_count": len(plans),
            "status_counts": dict(sorted(status_counts.items())),
            "action_type_counts": dict(sorted(action_type_counts.items())),
            "action_status_counts": dict(sorted(action_status_counts.items())),
            "issue_counts": dict(sorted(issue_counts.items())),
            "severity_counts": dict(sorted(severity_counts.items())),
            "blocking_issue_count": len(blocking_issues),
            "missing_shards": missing_shards,
            "overlap_segment_count": overlap_count,
            "overlap_conflict_count": overlap_conflict_count,
            "overlaps": overlap_details,
            "unmigratable_parameter_count": sum(1 for plan in plans if plan["unmigratable"]),
            "recompute_optimizer_range_count": len(recompute_scope["optimizer_states"]),
            "recompute_gradient_event_count": len(recompute_scope["gradient_events"]),
            "rollback_required": rollback["required"],
            "rollback_completed": rollback["completed"],
        }

    def _next_actions(
        self,
        plans: List[Dict[str, Any]],
        recompute_scope: Dict[str, Any],
        rollback: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        actions: List[Dict[str, Any]] = []
        if rollback["incomplete"]:
            actions.append(
                {
                    "order": 1,
                    "action": "COMPLETE_ROLLBACK",
                    "description": "Restore the safe checkpoint and stop contaminated training.",
                    "target": rollback.get("target"),
                }
            )
        blocked_parameters = [plan["parameter"] for plan in plans if plan["status"] == "blocked_parameter_load"]
        if blocked_parameters:
            actions.append(
                {
                    "order": len(actions) + 1,
                    "action": "REPAIR_PARAMETER_SHARDS",
                    "description": "Restore missing, conflicting, or version-inconsistent parameter slices.",
                    "parameters": blocked_parameters,
                }
            )
        if recompute_scope["required"]:
            actions.append(
                {
                    "order": len(actions) + 1,
                    "action": "EXECUTE_RECOMPUTE_SCOPE",
                    "description": "Reset affected optimizer slices and replay the listed steps/ranges.",
                    "scope": {
                        "optimizer_states": recompute_scope["optimizer_states"],
                        "training_steps": recompute_scope["training_steps"],
                    },
                }
            )
        if any(
            action["status"] in {ActionStatus.PLANNED, ActionStatus.DUPLICATE_SELECTED}
            for plan in plans
            for action in plan["parameter_load"]["actions"]
        ):
            actions.append(
                {
                    "order": len(actions) + 1,
                    "action": "EXECUTE_VALIDATED_MIGRATION",
                    "description": "Copy and reshard only planned coordinate slices; verify checksums and coverage.",
                }
            )
        actions.append(
            {
                "order": len(actions) + 1,
                "action": "RUN_GRADIENT_ROUTING_SMOKE_TEST",
                "description": "Write a tiny controlled gradient and verify it lands in the intended parameter range.",
            }
        )
        return actions

    def build(self) -> Dict[str, Any]:
        parameter_names = list(self.shape_by_name.keys())
        for mapping in (self.old_param, self.new_param, self.old_optimizer):
            for fragment in mapping.fragments:
                if fragment.parameter not in self.shape_by_name and fragment.parameter not in parameter_names:
                    parameter_names.append(fragment.parameter)

        plans = [self.plan_parameter(name) for name in parameter_names]
        optimizer_entries = [
            entry
            for plan in plans
            for entry in plan["recompute"]["optimizer_states"]
        ]
        recompute_scope = self._build_recompute_scope(optimizer_entries)
        blocking_issues = [issue for issue in self.issues if issue.severity == Severity.ERROR]
        rollback = build_rollback_plan(
            self.event_analysis,
            blocking_issue_count=len(blocking_issues),
            recompute_required=bool(
                recompute_scope["optimizer_states"] or recompute_scope["gradient_events"]
            ),
        )
        unmigratable = self._build_unmigratable(plans)
        summary = self._summary(plans, recompute_scope, rollback, blocking_issues)
        next_actions = self._next_actions(plans, recompute_scope, rollback)

        has_unresolved_rollback = bool(rollback["required"] and rollback["incomplete"])
        if has_unresolved_rollback:
            overall_status = "rollback_required"
        elif any(plan["status"] == "blocked_parameter_load" for plan in plans):
            overall_status = "blocked"
        elif recompute_scope["required"] or (rollback["completed"] and rollback["discarded_steps"]):
            overall_status = "recovery_with_recompute"
        else:
            overall_status = "ready"

        safe_to_train = (
            not blocking_issues
            and not has_unresolved_rollback
            and not recompute_scope["required"]
        )

        return {
            "schema_version": "shard-recovery-plan/1.0",
            "planner": "shard_recovery",
            "python_compatibility": "3.8.2+",
            "rank": self.rank,
            "status": overall_status,
            "safe_to_start_training": safe_to_train,
            "summary": summary,
            "mapping_validation": {
                artifact: report.to_dict() for artifact, report in self.reports.items()
            },
            "parameters": plans,
            "unmigratable_parameters": unmigratable,
            "recompute_scope": recompute_scope,
            "recovery": self._event_analysis_dict(),
            "rollback": rollback,
            "issues": [issue.to_dict() for issue in self.issues],
            "blocking_issues": [issue.to_dict() for issue in blocking_issues],
            "next_actions": next_actions,
        }


def build_recovery_plan(request: Dict[str, Any], rank: Any = None) -> Dict[str, Any]:
    """Build the complete plan for ``request`` and optional rank override."""

    return RecoveryPlanner(request, rank_override=rank).build()


def plan_for_rank(request: Dict[str, Any], rank: int) -> Dict[str, Any]:
    """Convenience wrapper for planning one rank."""

    return build_recovery_plan(request, rank=rank)

