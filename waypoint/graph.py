"""The campus graph and its rule-based edge costs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data_loader import METERS_PER_PIXEL, CampusData
from .models import Edge


@dataclass(frozen=True)
class Neighbour:
    place_id: str
    edge: Edge
    meters: float       # Real estimated distance, shown to the user.
    cost: float         # Search cost after the mode rules are applied.


class CampusGraph:
    """Adjacency-list graph built from cleaned Place and Edge objects."""

    # Rule-based reasoning: some surfaces are treated as harder to walk on.
    SURFACE_FACTORS = {"paved": 1.0, "gravel": 1.15, "grass": 1.3, "mud": 1.5}
    SHADED_FACTOR = 0.7

    def __init__(self, data: CampusData):
        self.data = data
        self.places = data.places
        self.edges = data.edges
        self._lengths = self._measure_edges_with_numpy()
        self._adjacency: dict[str, list[Edge]] = {pid: [] for pid in self.places}
        for edge in self.edges:
            self._adjacency[edge.start].append(edge)
            self._adjacency[edge.end].append(edge)

    def _measure_edges_with_numpy(self) -> dict[int, float]:
        """Vectorised Euclidean distances for every edge at once."""
        if not self.edges:
            return {}
        starts = np.array([self.places[e.start].point for e in self.edges], dtype=float)
        ends = np.array([self.places[e.end].point for e in self.edges], dtype=float)
        pixel_distances = np.linalg.norm(ends - starts, axis=1)
        meters = pixel_distances * METERS_PER_PIXEL
        return {edge.id: float(m) for edge, m in zip(self.edges, meters)}

    def edge_meters(self, edge: Edge) -> float:
        return self._lengths[edge.id]

    def straight_line_meters(self, first_id: str, second_id: str) -> float:
        first = np.array(self.places[first_id].point, dtype=float)
        second = np.array(self.places[second_id].point, dtype=float)
        return float(np.linalg.norm(second - first) * METERS_PER_PIXEL)

    def neighbours(
        self, place_id: str, mode: str = "shortest", blocked: set[int] | None = None
    ) -> list[Neighbour]:
        blocked = blocked or set()
        result: list[Neighbour] = []
        for edge in self._adjacency.get(place_id, []):
            # Rules: a blocked path is never used; accessible mode avoids stairs.
            if edge.id in blocked:
                continue
            if mode == "accessible" and edge.stairs:
                continue
            meters = self.edge_meters(edge)
            cost = meters * self.SURFACE_FACTORS.get(edge.surface, 1.0)
            if mode == "shaded" and edge.shaded:
                cost *= self.SHADED_FACTOR
            result.append(
                Neighbour(
                    place_id=edge.other_end(place_id),
                    edge=edge,
                    meters=meters,
                    cost=cost,
                )
            )
        return result
