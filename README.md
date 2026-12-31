# WAYPOINT — PAF-IAST Smart Campus Navigation

Programming for AI Lab project (AI Fall 2025, Yellow), semester 3.
Group members: Muhammad Bilal, Saifullah Khan and Hassan Khan.
Instructor: Mr Nafees Ahmad.

PAF-IAST Smart Campus Navigation, rebuilt so the whole project is Python.
The previous HTML/CSS/JavaScript frontend, `pywebview` window and custom
HTTP server have been removed and replaced with a Streamlit interface.

## How it meets the lab instructions (labs 1–13)

| Requirement | Where it is in this project |
|---|---|
| Object-Oriented Design in Python | `waypoint/models.py` (`Place`, `Edge`, `RouteStep`, `SearchResult`), `waypoint/graph.py` (`CampusGraph`), `waypoint/search.py` (`RoutePlanner` base class with `DijkstraPlanner` and `AStarPlanner` subclasses), `waypoint/data_loader.py` (`CampusDataLoader`), `waypoint/service.py` (`WaypointService`) |
| Data handling, cleaning and transformation with Pandas & NumPy | Campus data lives in `data/places.csv` and `data/edges.csv`. `CampusDataLoader` uses Pandas to strip text, normalise ids/categories, coerce numeric columns, drop invalid and duplicate rows, parse booleans and validate edge endpoints, and produces a cleaning report. NumPy computes all edge lengths vectorially, place coordinates, nearest places and the A* heuristic. Pandas `groupby` produces the category summary. |
| Core AI problem solving | **A\*** informed/heuristic search with an admissible straight-line-distance heuristic, `f(n) = g(n) + h(n)`. Dijkstra is kept for comparison: same optimal distance, more visited nodes. Rule-based reasoning: accessible mode excludes stairs, shaded mode discounts shaded paths, blocked paths are excluded, and surface type changes walking cost. |
| File handling / interactive integration | Streamlit web interface (`app.py`): multi-stop route planning, algorithm comparison, search trace, place inspector, CSV upload for replacement campus data, and downloads for cleaned CSVs, route CSV/JSON and preset JSON. |

## Project structure

```text
WAYPOINT/
├── app.py                  Streamlit interface (all Python)
├── run.py                  One-command launcher
├── requirements.txt
├── data/
│   ├── places.csv          Campus places (34)
│   └── edges.csv           Walkable paths (41)
├── waypoint/
│   ├── models.py           OOP dataclasses
│   ├── data_loader.py      Pandas/NumPy loading and cleaning
│   ├── graph.py            Campus graph + rule-based costs
│   ├── search.py           Dijkstra and A* planners
│   └── service.py          Application service used by the interface
└── tests/
    └── test_waypoint.py
```

## Run it

Windows (PowerShell or Command Prompt), from this folder:

```bat
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python run.py
```

Or directly:

```bat
streamlit run app.py
```

Then open the local address Streamlit prints (usually http://localhost:8501).

## Tests

```bat
python -m unittest discover -s tests -v
```

## Viva flow

`data/*.csv` → `CampusDataLoader` (Pandas cleaning) → `Place`/`Edge` objects →
`CampusGraph` (NumPy distances, rule-based costs) → `AStarPlanner`
(`f(n) = g(n) + h(n)`) → `WaypointService` → Streamlit map, comparison,
trace and exports.

Example evidence: Main Gate → Student Centre is about **608 m** with both
algorithms, but A* visits **12 nodes** while Dijkstra visits **23**, because
the heuristic guides A* towards the goal.

## Honest limitations

- Distances use `METERS_PER_PIXEL = 0.85`, carried over from the original
  project. It is an estimate traced from the map, not a surveyed measurement.
- The original data did not record which paths have stairs or shade, so
  `stairs` and `shaded` in `data/edges.csv` default to `false`. Mark the
  paths you verify on campus as `true` and the accessible/shaded rules will
  use them immediately.
- Path geometry is straight lines between place centres; the original bend
  points were empty for every edge.
