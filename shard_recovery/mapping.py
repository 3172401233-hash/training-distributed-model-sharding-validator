"""Parsing and geometric validation of shard coordinate mappings."""

from typing import Any, Dict, List, Mapping as TypingMapping, Optional, Sequence, Tuple

from .geometry import (
    Interval,
    intersect_intervals,
    merge_intervals,
    product_shape,
    segment_points,
    subtract_intervals,
)
from .model import (
    ActionStatus,
    CoverageReport,
    Fragment,
    Issue,
    IssueCode,
    MappingReport,
    Severity,
    ShardMapping,
)


def as_integer(value: Any, field_name: str, default: Optional[int] = None) -> Optional[int]:
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValueError("Boolean is not a valid integer for %s" % field_name)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not value.is_integer():
            raise ValueError("%s must be an integer, got %r" % (field_name, value))
        return int(value)
    if isinstance(value, str):
        return int(value.strip())
    raise ValueError("%s must be an integer, got %r" % (field_name, value))


def _first_present(raw: TypingMapping[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if key in raw and raw[key] is not None:
            return raw[key]
    return None


def _read_interval(
    raw: TypingMapping[str, Any],
    range_keys: Sequence[str],
    start_keys: Sequence[str],
    end_keys: Sequence[str],
    offset_keys: Sequence[str],
    length_keys: Sequence[str],
) -> Optional[Interval]:
    range_value = _first_present(raw, range_keys)
    if isinstance(range_value, (list, tuple)) and len(range_value) == 2:
        return int(range_value[0]), int(range_value[1])

    start_value = _first_present(raw, start_keys)
    end_value = _first_present(raw, end_keys)
    if start_value is not None and end_value is not None:
        return int(start_value), int(end_value)

    offset_value = _first_present(raw, offset_keys)
    length_value = _first_present(raw, length_keys)
    if offset_value is not None and length_value is not None:
        offset = int(offset_value)
        length = int(length_value)
        return offset, offset + length

    if start_value is not None and length_value is not None:
        start = int(start_value)
        length = int(length_value)
        return start, start + length

    return None


def fragment_from_dict(raw: TypingMapping[str, Any], source: str) -> Fragment:
    parameter = _first_present(
        raw, ("parameter", "parameter_name", "param_name", "name")
    )
    if parameter is None:
        raise ValueError("A shard assignment requires a parameter name: %r" % (raw,))
    parameter = str(parameter)

    shard = as_integer(
        _first_present(raw, ("shard", "shard_id", "old_shard", "new_shard", "rank_shard")),
        "shard",
    )
    if shard is None:
        raise ValueError("Assignment for %s requires shard" % parameter)

    param_interval = _read_interval(
        raw,
        range_keys=("param_range", "parameter_range", "logical_range", "range"),
        start_keys=("param_start", "parameter_start", "logical_start"),
        end_keys=("param_end", "parameter_end", "logical_end"),
        offset_keys=("param_offset", "parameter_offset", "logical_offset"),
        length_keys=("param_length", "parameter_length", "length"),
    )
    if param_interval is None:
        raise ValueError("Assignment for %s requires a parameter coordinate interval" % parameter)

    shard_interval = _read_interval(
        raw,
        range_keys=("shard_range", "physical_range", "storage_range"),
        start_keys=("shard_start", "shard_offset", "physical_start"),
        end_keys=("shard_end", "physical_end"),
        offset_keys=("shard_offset", "physical_offset"),
        length_keys=("shard_length", "physical_length"),
    )
    if shard_interval is None:
        # Explicit canonical coordinates are mandatory for an inconsistent
        # optimizer coordinate system, but identity is a useful default for
        # ordinary parameter mappings.
        shard_interval = param_interval

    state_key = _first_present(
        raw, ("state_key", "state", "optimizer_state_key", "optimizer_key")
    )
    if state_key is not None:
        state_key = str(state_key)

    rank = as_integer(_first_present(raw, ("rank", "owner_rank", "target_rank")), "rank")
    checksum = _first_present(
        raw, ("checksum", "content_checksum", "digest", "sha256")
    )
    version = _first_present(raw, ("version", "artifact_version", "mapping_version"))
    coordinate_system = _first_present(
        raw, ("coordinate_system", "coordinate_layout", "layout")
    )

    return Fragment(
        parameter=parameter,
        shard=int(shard),
        param_start=param_interval[0],
        param_end=param_interval[1],
        shard_start=shard_interval[0],
        shard_end=shard_interval[1],
        source=source,
        state_key=str(state_key) if state_key is not None else None,
        rank=rank,
        checksum=str(checksum) if checksum is not None else None,
        version=str(version) if version is not None else None,
        coordinate_system=str(coordinate_system) if coordinate_system is not None else None,
        raw=dict(raw),
    )


def parse_mapping(raw: Any, name: str) -> ShardMapping:
    if isinstance(raw, ShardMapping):
        return raw
    if not isinstance(raw, TypingMapping):
        raise ValueError("%s mapping must be an object" % name)

    shard_count = as_integer(
        _first_present(raw, ("shard_count", "num_shards", "shard_total", "total_shards")),
        "%s.shard_count" % name,
    )
    if shard_count is None or shard_count <= 0:
        raise ValueError("%s.shard_count must be a positive integer" % name)

    raw_assignments = _first_present(
        raw, ("assignments", "fragments", "shards", "entries", "mapping")
    )
    if raw_assignments is None:
        assignments: List[Any] = []
    elif isinstance(raw_assignments, TypingMapping):
        assignments = list(raw_assignments.values())
    elif isinstance(raw_assignments, (list, tuple)):
        assignments = list(raw_assignments)
    else:
        raise ValueError("%s.assignments must be a list" % name)

    fragments: List[Fragment] = []
    for index, assignment in enumerate(assignments):
        if isinstance(assignment, Fragment):
            fragments.append(assignment)
        elif isinstance(assignment, TypingMapping):
            fragments.append(fragment_from_dict(assignment, source=name))
        else:
            raise ValueError("%s assignments[%d] must be an object" % (name, index))

    version = _first_present(raw, ("version", "checkpoint_version", "mapping_version"))
    format_version = _first_present(raw, ("format_version", "schema_version", "format"))
    coordinate_system = _first_present(
        raw, ("coordinate_system", "coordinate_layout", "layout")
    )

    return ShardMapping(
        name=name,
        shard_count=int(shard_count),
        fragments=fragments,
        version=str(version) if version is not None else None,
        format_version=str(format_version) if format_version is not None else None,
        coordinate_system=str(coordinate_system) if coordinate_system is not None else "flat-parameter-v1",
    )


def parse_parameters(raw: Any) -> List[Dict[str, Any]]:
    if not isinstance(raw, (list, tuple)):
        raise ValueError("parameters must be a list")
    parameters: List[Dict[str, Any]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, TypingMapping):
            raise ValueError("parameters[%d] must be an object" % index)
        name = item.get("name") or item.get("parameter") or item.get("parameter_name")
        if not name:
            raise ValueError("parameters[%d] requires name" % index)
        shape_value = item.get("shape", item.get("dims"))
        if not isinstance(shape_value, (list, tuple)) or not shape_value:
            raise ValueError("parameter %s requires a non-empty shape list" % name)
        shape = [int(dim) for dim in shape_value]
        if any(dim <= 0 for dim in shape):
            raise ValueError("parameter %s shape dimensions must be positive" % name)
        parameters.append(
            {
                "name": str(name),
                "shape": shape,
                "numel": product_shape(shape),
                "dtype": item.get("dtype", "unknown"),
            }
        )
    return parameters


def find_overlap_segments(
    fragments: Sequence[Fragment],
) -> Tuple[List[Dict[str, Any]], List[Interval]]:
    coordinates = set()
    for fragment in fragments:
        if fragment.param_start < fragment.param_end:
            coordinates.add(fragment.param_start)
            coordinates.add(fragment.param_end)
    ordered = sorted(coordinates)

    segments: List[Dict[str, Any]] = []
    conflict_ranges: List[Interval] = []
    for left, right in zip(ordered, ordered[1:]):
        active = [
            fragment
            for fragment in fragments
            if fragment.param_start <= left and fragment.param_end >= right
        ]
        if len(active) < 2:
            continue

        checksums = [fragment.checksum for fragment in active if fragment.checksum]
        versions = [fragment.version for fragment in active if fragment.version]
        verified_duplicate = (
            len(checksums) == len(active)
            and len(set(checksums)) == 1
            and (not versions or len(set(versions)) == 1)
        )
        segment = [left, right]
        if verified_duplicate:
            code = IssueCode.SHARD_OVERLAP_DUPLICATE
        else:
            code = IssueCode.SHARD_OVERLAP_CONFLICT
            conflict_ranges.append((left, right))

        segments.append(
            {
                "range": segment,
                "code": code,
                "verified_duplicate": verified_duplicate,
                "shards": sorted({fragment.shard for fragment in active}),
                "checksums": sorted(set(checksums)),
                "versions": sorted(set(versions)),
                "fragments": [fragment.to_dict() for fragment in active],
            }
        )

    return segments, merge_intervals(conflict_ranges)


def analyze_mapping(
    mapping: ShardMapping,
    parameters: Optional[Sequence[TypingMapping[str, Any]]] = None,
    available_shards: Optional[Sequence[int]] = None,
    unavailable_shards: Optional[Sequence[int]] = None,
) -> MappingReport:
    shape_by_name: Dict[str, int] = {}
    if parameters is not None:
        for parameter in parameters:
            shape = parameter.get("shape")
            if isinstance(shape, (list, tuple)) and shape:
                shape_by_name[str(parameter.get("name"))] = product_shape(shape)

    available = set(int(shard) for shard in available_shards) if available_shards is not None else None
    explicitly_unavailable = (
        set(int(shard) for shard in unavailable_shards)
        if unavailable_shards is not None
        else set()
    )
    report = MappingReport(mapping=mapping)
    by_group: Dict[Tuple[str, Optional[str]], List[Fragment]] = {}

    for fragment in mapping.fragments:
        group_key = (fragment.parameter, fragment.state_key)
        by_group.setdefault(group_key, []).append(fragment)

        if fragment.shard < 0 or fragment.shard >= mapping.shard_count:
            report.issues.append(
                Issue(
                    IssueCode.INVALID_SHARD_ID,
                    Severity.ERROR,
                    "Shard %s is outside mapping %s shard_count=%s"
                    % (fragment.shard, mapping.name, mapping.shard_count),
                    parameter=fragment.parameter,
                    shard=fragment.shard,
                    range=[fragment.param_start, fragment.param_end],
                    details={"mapping": mapping.name, "shard_count": mapping.shard_count},
                )
            )

        if fragment.param_start < 0 or fragment.param_end <= fragment.param_start:
            report.issues.append(
                Issue(
                    IssueCode.INVALID_PARAMETER_RANGE,
                    Severity.ERROR,
                    "Invalid parameter interval %s for %s"
                    % ([fragment.param_start, fragment.param_end], fragment.parameter),
                    parameter=fragment.parameter,
                    shard=fragment.shard,
                    range=[fragment.param_start, fragment.param_end],
                )
            )

        if fragment.shard_start < 0 or fragment.shard_end <= fragment.shard_start:
            report.issues.append(
                Issue(
                    IssueCode.INVALID_SHARD_RANGE,
                    Severity.ERROR,
                    "Invalid shard interval %s for %s"
                    % ([fragment.shard_start, fragment.shard_end], fragment.parameter),
                    parameter=fragment.parameter,
                    shard=fragment.shard,
                )
            )

        if fragment.param_length != fragment.shard_length:
            report.issues.append(
                Issue(
                    IssueCode.SHARD_RANGE_LENGTH_MISMATCH,
                    Severity.ERROR,
                    "Parameter length %s does not match shard length %s for %s"
                    % (fragment.param_length, fragment.shard_length, fragment.parameter),
                    parameter=fragment.parameter,
                    shard=fragment.shard,
                    range=[fragment.param_start, fragment.param_end],
                    details={
                        "param_range": [fragment.param_start, fragment.param_end],
                        "shard_range": [fragment.shard_start, fragment.shard_end],
                    },
                )
            )

        numel = shape_by_name.get(fragment.parameter)
        if numel is not None and fragment.param_end > numel:
            report.issues.append(
                Issue(
                    IssueCode.INVALID_PARAMETER_RANGE,
                    Severity.ERROR,
                    "Parameter interval ends at %s but %s has numel=%s"
                    % (fragment.param_end, fragment.parameter, numel),
                    parameter=fragment.parameter,
                    shard=fragment.shard,
                    range=[fragment.param_start, fragment.param_end],
                    details={"numel": numel},
                )
            )

        if (available is not None and fragment.shard not in available) or (
            fragment.shard in explicitly_unavailable
        ):
            report.issues.append(
                Issue(
                    IssueCode.SHARD_UNAVAILABLE,
                    Severity.ERROR,
                    "Mapping %s references unavailable shard %s for %s"
                    % (mapping.name, fragment.shard, fragment.parameter),
                    parameter=fragment.parameter,
                    shard=fragment.shard,
                    range=[fragment.param_start, fragment.param_end],
                    details={"mapping": mapping.name, "artifact": mapping.name},
                )
            )

    for (parameter_name, state_key), fragments in by_group.items():
        numel = shape_by_name.get(parameter_name)
        coverage = CoverageReport(
            parameter=parameter_name,
            numel=numel,
            state_key=state_key,
            fragments=list(fragments),
        )
        valid_intervals = [
            (fragment.param_start, fragment.param_end)
            for fragment in fragments
            if fragment.param_start >= 0 and fragment.param_end > fragment.param_start
        ]
        coverage.covered_ranges = [list(item) for item in merge_intervals(valid_intervals)]

        if parameters is not None and parameter_name not in shape_by_name:
            report.issues.append(
                Issue(
                    IssueCode.UNKNOWN_PARAMETER,
                    Severity.ERROR,
                    "Mapping references parameter %s which is absent from parameter list"
                    % parameter_name,
                    parameter=parameter_name,
                )
            )

        if numel is not None:
            missing = subtract_intervals((0, numel), valid_intervals)
            coverage.missing_ranges = [list(item) for item in missing]
            if missing:
                report.issues.append(
                    Issue(
                        IssueCode.MISSING_PARAMETER_COVERAGE,
                        Severity.ERROR,
                        "Mapping %s does not cover %s coordinates %s"
                    % (
                        mapping.name,
                        ("%s/%s" % (parameter_name, state_key) if state_key else parameter_name),
                        [list(item) for item in missing],
                    ),
                        parameter=parameter_name,
                        range=list(missing[0]),
                        details={"missing_ranges": [list(item) for item in missing]},
                    )
                )

        overlap_segments, blocked_ranges = find_overlap_segments(fragments)
        coverage.overlap_segments = overlap_segments
        coverage.blocked_overlap_ranges = [list(item) for item in blocked_ranges]
        for segment in overlap_segments:
            if segment["verified_duplicate"]:
                report.issues.append(
                    Issue(
                        IssueCode.SHARD_OVERLAP_DUPLICATE,
                        Severity.WARNING,
                        "Verified duplicate shard coverage for %s%s at %s; deterministic source selection will be used"
                        % (
                            parameter_name,
                            ("/" + state_key) if state_key else "",
                            segment["range"],
                        ),
                        parameter=parameter_name,
                        range=segment["range"],
                        details={
                            "shards": segment["shards"],
                            "checksums": segment["checksums"],
                        },
                    )
                )
            else:
                report.issues.append(
                    Issue(
                        IssueCode.SHARD_OVERLAP_CONFLICT,
                        Severity.ERROR,
                        "Conflicting overlapping shard coverage for %s%s at %s; overlap is excluded from auto migration"
                        % (
                            parameter_name,
                            ("/" + state_key) if state_key else "",
                            segment["range"],
                        ),
                        parameter=parameter_name,
                        range=segment["range"],
                        details={
                            "shards": segment["shards"],
                            "checksums": segment["checksums"],
                            "versions": segment["versions"],
                        },
                    )
                )

        coverage_key = parameter_name if state_key is None else "%s\x00%s" % (parameter_name, state_key)
        report.coverage[coverage_key] = coverage

    report.used_shards = sorted({fragment.shard for fragment in mapping.fragments})
    if available is not None:
        report.unavailable_shards = sorted(
            {fragment.shard for fragment in mapping.fragments if fragment.shard not in available}
        )
    report.unavailable_shards = sorted(
        set(report.unavailable_shards).union(explicitly_unavailable)
    )
    return report


def partition_target(
    target_start: int,
    target_end: int,
    fragments: Sequence[Fragment],
    blocked_ranges: Optional[Sequence[Interval]] = None,
) -> List[Dict[str, Any]]:
    """Partition a target coordinate range into safe source slices.

    Each returned slice is one of:
    ``planned``/``duplicate_selected`` with a chosen fragment,
    ``blocked_overlap``, or ``missing_coverage``.
    """

    blocked = list(blocked_ranges or [])
    boundaries: List[int] = []
    for fragment in fragments:
        boundaries.extend((fragment.param_start, fragment.param_end))
    for start, end in blocked:
        boundaries.extend((start, end))
    points = segment_points(target_start, target_end, boundaries)

    raw_slices: List[Dict[str, Any]] = []
    for left, right in zip(points, points[1:]):
        if right <= left:
            continue
        blocked_hit = any(
            intersect_intervals((left, right), blocked_interval) is not None
            for blocked_interval in blocked
        )
        if blocked_hit:
            raw_slices.append(
                {
                    "segment_range": [left, right],
                    "fragment": None,
                    "status": ActionStatus.BLOCKED_OVERLAP,
                    "duplicate": False,
                }
            )
            continue

        active = [
            fragment
            for fragment in fragments
            if fragment.param_start <= left and fragment.param_end >= right
        ]
        if not active:
            raw_slices.append(
                {
                    "segment_range": [left, right],
                    "fragment": None,
                    "status": ActionStatus.MISSING_COVERAGE,
                    "duplicate": False,
                }
            )
            continue

        chosen = min(
            active,
            key=lambda fragment: (
                fragment.shard,
                fragment.param_start,
                fragment.param_end,
                fragment.state_key or "",
                fragment.checksum or "",
                fragment.version or "",
            ),
        )
        raw_slices.append(
            {
                "segment_range": [left, right],
                "fragment": chosen,
                "status": ActionStatus.DUPLICATE_SELECTED if len(active) > 1 else ActionStatus.PLANNED,
                "duplicate": len(active) > 1,
                "candidate_shards": sorted({fragment.shard for fragment in active}),
            }
        )

    merged: List[Dict[str, Any]] = []
    for slice_item in raw_slices:
        fragment = slice_item["fragment"]
        key = fragment.key() if fragment is not None else None
        if (
            merged
            and merged[-1]["status"] == slice_item["status"]
            and merged[-1].get("fragment_key") == key
            and merged[-1]["segment_range"][1] == slice_item["segment_range"][0]
        ):
            merged[-1]["segment_range"][1] = slice_item["segment_range"][1]
        else:
            item = dict(slice_item)
            item["target_range"] = [target_start, target_end]
            item["fragment_key"] = key
            merged.append(item)
    return merged


def route_physical_write(
    mapping: ShardMapping, shard: int, physical_start: int, length: int
) -> List[Dict[str, Any]]:
    """Route a physical shard write back to logical parameter coordinates."""

    write_interval = (int(physical_start), int(physical_start) + int(length))
    routes: List[Dict[str, Any]] = []
    for fragment in mapping.fragments:
        if fragment.shard != int(shard):
            continue
        intersection = intersect_intervals(write_interval, (fragment.shard_start, fragment.shard_end))
        if intersection is None:
            continue
        canonical_start = fragment.param_start + (intersection[0] - fragment.shard_start)
        canonical_end = fragment.param_start + (intersection[1] - fragment.shard_start)
        routes.append(
            {
                "parameter": fragment.parameter,
                "canonical_range": [canonical_start, canonical_end],
                "physical_intersection": [intersection[0], intersection[1]],
                "fragment": fragment.to_dict(),
            }
        )
    return routes
