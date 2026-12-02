"""Fault points used to simulate cancellation, I/O failures and mutated
snapshots at exact points in the pipeline.

Tests arm faults directly; the CLI (``--fault``) uses the same mechanism.
Faults are armed per query, so a cancelled query never affects the next one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .errors import QueryCancelled


class FaultInjected(BaseException):
    """Base for hard faults.  Deliberately a ``BaseException`` so that broad
    ``except Exception`` blocks in the pipeline cannot swallow it; the
    pipeline's top-level cleanup converts it to ``QueryCancelled``."""


class SimulatedCrash(FaultInjected):
    pass


@dataclass
class FaultPlan:
    """Arm faults at named pipeline points.

    ``points`` maps point name -> action.  Actions:

    * ``"cancel"``: raise the cancellation exception (``Exception`` subclass,
      caught by the pipeline and turned into a clean cancel).
    * ``"crash"``: raise ``SimulatedCrash`` (``BaseException``) as if the
      process died; handled ``BaseException`` cleanup must still release
      handles.
    * ``"mutate"``: run the callable in ``mutations[point]`` once, then
      continue.  The mutation typically compacts/drops a segment behind the
      query's back.
    * callables are invoked as ``action()``.

    ``after_rows`` limits a point to firing after N surviving rows were added.
    """

    points: dict[str, Any] = field(default_factory=dict)
    mutations: dict[str, Any] = field(default_factory=dict)
    after_rows: dict[str, int] = field(default_factory=dict)
    fired: list[str] = field(default_factory=list)

    def _take(self, point: str) -> Any | None:
        if point not in self.points:
            return None
        if point in self.fired:
            return None
        self.fired.append(point)
        return self.points[point]

    def fire(self, point: str, rows: int | None = None) -> None:
        """Trigger the action for ``point`` if armed.  No-op otherwise."""
        threshold = self.after_rows.get(point)
        if threshold is not None and (rows or 0) < threshold:
            return
        action = self._take(point)
        if action is None:
            return
        if action == "cancel":
            raise QueryCancelled(f"cancelled at {point}")
        if action == "crash":
            raise SimulatedCrash(f"simulated crash at {point}")
        if action == "mutate":
            mutation = self.mutations.get(point)
            if mutation is not None:
                mutation()
            return
        if callable(action):
            action()

    def armed(self, point: str) -> bool:
        return point in self.points and point not in self.fired


def mutation_point(plan: FaultPlan, point: str) -> bool:
    return plan.points.get(point) == "mutate"
