"""Application service: the one object the interface talks to."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .data_loader import CampusData, CampusDataLoader
from .graph import CampusGraph
from .models import SearchResult
from .search import AStarPlanner, DijkstraPlanner, RoutePlanner


class WaypointService:
    def __init__(self, data: CampusData):
        self.data = data
        self.graph = CampusGraph(data)
        self.planners: dict[str, RoutePlanner] = {
            "A* (informed / heuristic)": AStarPlanner(self.graph),
            "Dijkstra (uninformed)": DijkstraPlanner(self.graph),
        }

    @classmethod
    def from_files(cls, places_source, edges_source) -> "WaypointService":
        data = CampusDataLoader().load(places_source, edges_source)
        return cls(data)

    @property
    def place_names(self) -> dict[str, str]:
        """id -> display name, sorted by name for select boxes."""
        return {
            place.id: place.name
            for place in sorted(self.data.places.values(), key=lambda p: p.name)
        }

    def plan(
        self,
        stop_ids: list[str],
        algorithm: str,
        mode: str = "shortest",
        blocked: set[int] | None = None,
    ) -> SearchResult:
        planner = self.planners[algorithm]
        return planner.find_multi_stop_route(stop_ids, mode, blocked or set())

    def compare_algorithms(
        self,
        stop_ids: list[str],
        mode: str = "shortest",
        blocked: set[int] | None = None,
    ) -> pd.DataFrame:
        """Run both searches on the same problem and tabulate the evidence."""
        rows = []
        for name, planner in self.planners.items():
            result = planner.find_multi_stop_route(stop_ids, mode, blocked or set())
            rows.append(
                {
                    "Algorithm": name,
                    "Distance (m)": round(result.total_meters),
                    "Visited nodes": result.visited_nodes,
                    "Relaxations": result.relaxations,
                    "Runtime (ms)": round(result.runtime_ms, 3),
                }
            )
        return pd.DataFrame(rows)

    @staticmethod
    def route_frame(result: SearchResult) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "From": step.from_name,
                    "To": step.to_name,
                    "Meters": round(step.meters),
                    "Total meters": round(step.total_meters),
                    "Edge id": step.edge_id,
                }
                for step in result.steps
            ]
        )

    @staticmethod
    def route_json(result: SearchResult, mode: str) -> str:
        payload = {
            "algorithm": result.algorithm,
            "mode": mode,
            "total_meters": round(result.total_meters, 1),
            "visited_nodes": result.visited_nodes,
            "relaxations": result.relaxations,
            "steps": [
                {
                    "from": step.from_name,
                    "to": step.to_name,
                    "meters": round(step.meters, 1),
                    "total_meters": round(step.total_meters, 1),
                }
                for step in result.steps
            ],
        }
        return json.dumps(payload, indent=2)

    @staticmethod
    def walking_minutes(total_meters: float, pace_mps: float, buffer_min: float) -> float:
        return float(total_meters / (pace_mps * 60) + buffer_min)

    def nearest_places(self, place_id: str, count: int = 3) -> list[tuple[str, float]]:
        """NumPy nearest-neighbour lookup for the place inspector."""
        ids = list(self.data.places_frame["id"])
        coords = self.data.coordinates
        origin = np.array(self.data.places[place_id].point, dtype=float)
        distances = np.linalg.norm(coords - origin, axis=1)
        order = np.argsort(distances)
        result = []
        for index in order:
            other_id = ids[int(index)]
            if other_id == place_id:
                continue
            result.append(
                (self.data.places[other_id].name, float(distances[index] * 0.85))
            )
            if len(result) == count:
                break
        return result
