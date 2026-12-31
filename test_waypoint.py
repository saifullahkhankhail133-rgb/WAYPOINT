import io
import unittest
from pathlib import Path

from waypoint import WaypointService
from waypoint.data_loader import CampusDataLoader

BASE = Path(__file__).resolve().parents[1]


class WaypointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = WaypointService.from_files(
            BASE / "data" / "places.csv", BASE / "data" / "edges.csv"
        )

    def test_bundled_data_loads(self):
        self.assertEqual(len(self.service.data.places), 34)
        self.assertEqual(len(self.service.data.edges), 41)

    def test_astar_matches_dijkstra_but_visits_fewer_nodes(self):
        astar = self.service.plan(["gate", "centre"], "A* (informed / heuristic)")
        dijkstra = self.service.plan(["gate", "centre"], "Dijkstra (uninformed)")
        self.assertAlmostEqual(astar.total_meters, dijkstra.total_meters, places=6)
        self.assertLess(astar.visited_nodes, dijkstra.visited_nodes)

    def test_cleaning_removes_duplicates_and_invalid_rows(self):
        places = io.BytesIO(
            b"id,name,category,x,y\n"
            b" a , Alpha , academic , 0 , 0 \n"
            b"a,Duplicate,Academic,5,5\n"
            b"bad,Broken,Academic,not-a-number,5\n"
            b"b,Beta,Food,100,0\n"
        )
        edges = io.BytesIO(
            b"start,end,stairs,shaded,surface\n"
            b"a,b,yes,no,paved\n"
            b"b,a,no,no,paved\n"
            b"a,missing,no,no,paved\n"
        )
        data = CampusDataLoader().load(places, edges)
        self.assertEqual(sorted(data.places), ["a", "b"])
        self.assertEqual(len(data.edges), 1)
        self.assertTrue(data.edges[0].stairs)
        self.assertEqual(data.cleaning_report["duplicate_place_ids_removed"], 1)
        self.assertEqual(data.cleaning_report["invalid_place_rows_removed"], 1)

    def test_accessible_mode_avoids_stairs(self):
        places = io.BytesIO(
            b"id,name,category,x,y\n"
            b"a,Alpha,Academic,0,0\n"
            b"b,Beta,Academic,100,0\n"
            b"c,Gamma,Academic,50,80\n"
        )
        edges = io.BytesIO(
            b"start,end,stairs,shaded,surface\n"
            b"a,b,true,false,paved\n"
            b"a,c,false,false,paved\n"
            b"c,b,false,false,paved\n"
        )
        service = WaypointService.from_files(places, edges)
        route = service.plan(["a", "b"], "A* (informed / heuristic)", "accessible")
        self.assertEqual(route.place_ids, ["a", "c", "b"])


if __name__ == "__main__":
    unittest.main()
