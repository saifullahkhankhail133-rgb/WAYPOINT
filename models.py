"""Object-oriented models for WAYPOINT.

These dataclasses replace the dictionaries and tuples used in the original
project.  Each class owns its data and the small behaviours that belong to it.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Place:
    """One named campus location."""

    id: str
    name: str
    category: str
    x: float
    y: float
    width: float = 36.0
    height: float = 26.0
    color: str = "#38bdf8"
    floors: str = "Not recorded"
    amenities: tuple[str, ...] = ()

    @property
    def point(self) -> tuple[float, float]:
        return (self.x, self.y)


@dataclass(frozen=True)
class Edge:
    """One walkable path between two places."""

    id: int
    start: str
    end: str
    stairs: bool = False
    shaded: bool = False
    surface: str = "paved"

    def other_end(self, place_id: str) -> str:
        if place_id == self.start:
            return self.end
        if place_id == self.end:
            return self.start
        raise ValueError(f"{place_id!r} is not an endpoint of edge {self.id}")


@dataclass(frozen=True)
class RouteStep:
    """One leg of a completed route."""

    from_id: str
    to_id: str
    from_name: str
    to_name: str
    meters: float
    total_meters: float
    edge_id: int


@dataclass
class SearchResult:
    """The route plus evidence about how the search behaved."""

    algorithm: str
    steps: list[RouteStep] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)
    visited_nodes: int = 0
    relaxations: int = 0
    runtime_ms: float = 0.0

    @property
    def total_meters(self) -> float:
        return self.steps[-1].total_meters if self.steps else 0.0

    @property
    def place_ids(self) -> list[str]:
        if not self.steps:
            return []
        return [self.steps[0].from_id] + [step.to_id for step in self.steps]
