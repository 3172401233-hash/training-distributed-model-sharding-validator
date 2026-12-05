"""Data structures and stable issue codes for shard recovery planning."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


class Severity:
    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


class IssueCode:
    INVALID_SHARD_ID = "INVALID_SHARD_ID"
    INVALID_PARAMETER_RANGE = "INVALID_PARAMETER_RANGE"
    INVALID_SHARD_RANGE = "INVALID_SHARD_RANGE"
    SHARD_RANGE_LENGTH_MISMATCH = "SHARD_RANGE_LENGTH_MISMATCH"
    UNKNOWN_PARAMETER = "UNKNOWN_PARAMETER"
    MISSING_PARAMETER_COVERAGE = "MISSING_PARAMETER_COVERAGE"
    SHARD_OVERLAP_DUPLICATE = "SHARD_OVERLAP_DUPLICATE"
    SHARD_OVERLAP_CONFLICT = "SHARD_OVERLAP_CONFLICT"
    SHARD_UNAVAILABLE = "SHARD_UNAVAILABLE"
    VERSION_MISMATCH = "VERSION_MISMATCH"
    COORDINATE_SYSTEM_TRANSLATED = "COORDINATE_SYSTEM_TRANSLATED"
    COORDINATE_MAPPING_MISSING = "COORDINATE_MAPPING_MISSING"
    EVENT_VERSION_MISMATCH = "EVENT_VERSION_MISMATCH"
    TRAINING_BEFORE_SAFE_PLAN = "TRAINING_BEFORE_SAFE_PLAN"
    GRADIENT_PARAMETER_MISMATCH = "GRADIENT_PARAMETER_MISMATCH"
    GRADIENT_ROUTING_MISMATCH = "GRADIENT_ROUTING_MISMATCH"
    GRADIENT_RANGE_INVALID = "GRADIENT_RANGE_INVALID"
    GRADIENT_LOCATION_UNMAPPED = "GRADIENT_LOCATION_UNMAPPED"
    ROLLBACK_REQUIRED = "ROLLBACK_REQUIRED"
    ROLLBACK_INCOMPLETE = "ROLLBACK_INCOMPLETE"
    ROLLBACK_COMPLETED = "ROLLBACK_COMPLETED"


class ActionStatus:
    PLANNED = "planned"
    DUPLICATE_SELECTED = "duplicate_selected"
    SOURCE_UNAVAILABLE = "source_unavailable"
    BLOCKED_OVERLAP = "blocked_overlap"
    BLOCKED_VERSION = "blocked_version"
    MISSING_COVERAGE = "missing_coverage"
    COMPLETED = "completed"
    PENDING = "pending"


@dataclass
class Issue:
    code: str
    severity: str
    message: str
    parameter: Optional[str] = None
    shard: Optional[int] = None
    range: Optional[List[int]] = None
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "parameter": self.parameter,
            "shard": self.shard,
            "range": list(self.range) if self.range is not None else None,
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class Fragment:
    """One contiguous logical-parameter slice stored in one shard."""

    parameter: str
    shard: int
    param_start: int
    param_end: int
    shard_start: int
    shard_end: int
    source: str
    state_key: Optional[str] = None
    rank: Optional[int] = None
    checksum: Optional[str] = None
    version: Optional[str] = None
    coordinate_system: Optional[str] = None
    raw: Dict[str, Any] = field(default_factory=dict, compare=False)

    @property
    def param_length(self) -> int:
        return self.param_end - self.param_start

    @property
    def shard_length(self) -> int:
        return self.shard_end - self.shard_start

    def key(self) -> Tuple[Any, ...]:
        return (
            self.source,
            self.parameter,
            self.state_key,
            self.shard,
            self.param_start,
            self.param_end,
            self.shard_start,
            self.shard_end,
            self.version,
            self.checksum,
        )

    def physical_range_for(self, canonical_start: int, canonical_end: int) -> List[int]:
        offset = canonical_start - self.param_start
        return [
            self.shard_start + offset,
            self.shard_start + (canonical_end - self.param_start),
        ]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "parameter": self.parameter,
            "state_key": self.state_key,
            "shard": self.shard,
            "rank": self.rank,
            "param_range": [self.param_start, self.param_end],
            "shard_range": [self.shard_start, self.shard_end],
            "checksum": self.checksum,
            "version": self.version,
            "coordinate_system": self.coordinate_system,
            "source": self.source,
        }


@dataclass
class ShardMapping:
    name: str
    shard_count: int
    fragments: List[Fragment]
    version: Optional[str] = None
    format_version: Optional[str] = None
    coordinate_system: str = "flat-parameter-v1"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "format_version": self.format_version,
            "coordinate_system": self.coordinate_system,
            "shard_count": self.shard_count,
            "assignments": [fragment.to_dict() for fragment in self.fragments],
        }


@dataclass
class CoverageReport:
    parameter: str
    numel: Optional[int]
    state_key: Optional[str] = None
    covered_ranges: List[List[int]] = field(default_factory=list)
    missing_ranges: List[List[int]] = field(default_factory=list)
    overlap_segments: List[Dict[str, Any]] = field(default_factory=list)
    blocked_overlap_ranges: List[List[int]] = field(default_factory=list)
    fragments: List[Fragment] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "parameter": self.parameter,
            "numel": self.numel,
            "state_key": self.state_key,
            "covered_ranges": self.covered_ranges,
            "missing_ranges": self.missing_ranges,
            "overlap_segments": self.overlap_segments,
            "blocked_overlap_ranges": self.blocked_overlap_ranges,
            "fragment_count": len(self.fragments),
        }


@dataclass
class MappingReport:
    mapping: ShardMapping
    issues: List[Issue] = field(default_factory=list)
    coverage: Dict[str, CoverageReport] = field(default_factory=dict)
    used_shards: List[int] = field(default_factory=list)
    unavailable_shards: List[int] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mapping": self.mapping.to_dict(),
            "issues": [issue.to_dict() for issue in self.issues],
            "coverage": {name: report.to_dict() for name, report in self.coverage.items()},
            "used_shards": self.used_shards,
            "unavailable_shards": self.unavailable_shards,
        }
