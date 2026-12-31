"""Core AI search: Dijkstra (uninformed) and A* (informed/heuristic).

Both planners share one implementation.  The only difference is the priority
used to choose the next node:

* Dijkstra:  f(n) = g(n)            -- cost so far
* A*:        f(n) = g(n) + h(n)     -- cost so far + estimated cost to goal

The heuristic h(n) is the straight-line distance to the goal.  It never
overestimates the remaining walking cost, so A* still returns an optimal
route while usually visiting fewer nodes.
"""

from __future__ import annotations

import heapq
import itertools
import time

from .graph import CampusGraph
from .models import RouteStep, SearchResult


class RoutePlanner:
    """Base class: the shared best-first search loop."""

    name = "Base planner"
    use_heuristic = False

    def __init__(self, graph: CampusGraph):
        self.graph = graph

    def heuristic(self, place_id: str, goal_id: str, mode: str) -> float:
        if not self.use_heuristic:
            return 0.0
        estimate = self.graph.straight_line_meters(place_id, goal_id)
        # In shaded mode a path can cost 0.7 x its metres, so the estimate is
        # scaled the same way to stay admissible (never too high).
        if mode == "shaded":
            estimate *= CampusGraph.SHADED_FACTOR
        return estimate

    def find_route(
        self,
        start_id: str,
        goal_id: str,
        mode: str = "shortest",
        blocked: set[int] | None = None,
    ) -> SearchResult:
        if start_id not in self.graph.places or goal_id not in self.graph.places:
            raise ValueError("Choose valid start and destination places.")
        began = time.perf_counter()
        result = SearchResult(algorithm=self.name)
        if start_id == goal_id:
            result.runtime_ms = (time.perf_counter() - began) * 1000
            return result

        counter = itertools.count()
        open_heap: list[tuple[float, int, str]] = []
        g_cost: dict[str, float] = {start_id: 0.0}
        previous: dict[str, tuple[str, int, float]] = {}
        visited: set[str] = set()
        heapq.heappush(
            open_heap,
            (self.heuristic(start_id, goal_id, mode), next(counter), start_id),
        )

        while open_heap:
            _, _, current = heapq.heappop(open_heap)
            if current in visited:
                continue
            visited.add(current)
            updates: list[str] = []

            for neighbour in self.graph.neighbours(current, mode, blocked):
                if neighbour.place_id in visited:
                    continue
                new_cost = g_cost[current] + neighbour.cost
                if new_cost < g_cost.get(neighbour.place_id, float("inf")):
                    g_cost[neighbour.place_id] = new_cost
                    previous[neighbour.place_id] = (
                        current,
                        neighbour.edge.id,
                        neighbour.meters,
                    )
                    result.relaxations += 1
                    updates.append(
                        f"{self.graph.places[neighbour.place_id].name} = "
                        f"{new_cost:.0f} via {self.graph.places[current].name}"
                    )
                    priority = new_cost + self.heuristic(
                        neighbour.place_id, goal_id, mode
                    )
                    heapq.heappush(
                        open_heap, (priority, next(counter), neighbour.place_id)
                    )

            result.trace.append(
                {
                    "node": current,
                    "name": self.graph.places[current].name,
                    "cost": round(g_cost[current]),
                    "heuristic": round(self.heuristic(current, goal_id, mode)),
                    "updates": updates,
                }
            )
            if current == goal_id:
                break

        result.visited_nodes = len(visited)
        result.runtime_ms = (time.perf_counter() - began) * 1000
        if goal_id not in previous:
            raise ValueError(
                "No open route from "
                f"{self.graph.places[start_id].name} to "
                f"{self.graph.places[goal_id].name}."
            )

        # Walk the parent pointers backwards, then reverse into travel order.
        legs: list[tuple[str, str, int, float]] = []
        node = goal_id
        while node != start_id:
            parent, edge_id, meters = previous[node]
            legs.append((parent, node, edge_id, meters))
            node = parent
        legs.reverse()

        total = 0.0
        for from_id, to_id, edge_id, meters in legs:
            total += meters
            result.steps.append(
                RouteStep(
                    from_id=from_id,
                    to_id=to_id,
                    from_name=self.graph.places[from_id].name,
                    to_name=self.graph.places[to_id].name,
                    meters=meters,
                    total_meters=total,
                    edge_id=edge_id,
                )
            )
        return result

    def find_multi_stop_route(
        self,
        stop_ids: list[str],
        mode: str = "shortest",
        blocked: set[int] | None = None,
    ) -> SearchResult:
        """Plan stop-to-stop legs and combine them into one route."""
        if len(stop_ids) < 2:
            raise ValueError("Choose at least two stops.")
        combined = SearchResult(algorithm=self.name)
        offset = 0.0
        for start_id, goal_id in zip(stop_ids, stop_ids[1:]):
            leg = self.find_route(start_id, goal_id, mode, blocked)
            for step in leg.steps:
                combined.steps.append(
                    RouteStep(
                        from_id=step.from_id,
                        to_id=step.to_id,
                        from_name=step.from_name,
                        to_name=step.to_name,
                        meters=step.meters,
                        total_meters=offset + step.total_meters,
                        edge_id=step.edge_id,
                    )
                )
            offset += leg.total_meters
            combined.trace.extend(leg.trace)
            combined.visited_nodes += leg.visited_nodes
            combined.relaxations += leg.relaxations
            combined.runtime_ms += leg.runtime_ms
        return combined


class DijkstraPlanner(RoutePlanner):
    name = "Dijkstra (uninformed)"
    use_heuristic = False


class AStarPlanner(RoutePlanner):
    name = "A* (informed / heuristic)"
    use_heuristic = True
