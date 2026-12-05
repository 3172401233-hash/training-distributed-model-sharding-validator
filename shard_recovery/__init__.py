"""Safe shard migration planning for distributed training checkpoints.

This package is a deterministic planner.  It never imports PyTorch, loads
model weights, opens checkpoint binaries, or writes gradient tensors.  Inputs
are plain parameter/mapping/state/event descriptions and the output is a JSON
serializable recovery and migration plan.
"""

from .planner import RecoveryPlanner, build_recovery_plan, plan_for_rank
from .mapping import analyze_mapping, parse_mapping
from .events import analyze_recovery_events, normalize_events

__all__ = [
    "RecoveryPlanner",
    "build_recovery_plan",
    "plan_for_rank",
    "analyze_mapping",
    "parse_mapping",
    "analyze_recovery_events",
    "normalize_events",
]

__version__ = "1.0.0"
