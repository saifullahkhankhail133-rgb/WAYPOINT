"""WAYPOINT Streamlit interface.

Everything in this project is Python: the interface below, the OOP backend in
the ``waypoint`` package, and the CSV data files.  There is no HTML, CSS or
JavaScript written by us.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import streamlit as st

from waypoint import WaypointService
from waypoint.models import SearchResult

BASE = Path(__file__).resolve().parent
DEFAULT_PLACES = BASE / "data" / "places.csv"
DEFAULT_EDGES = BASE / "data" / "edges.csv"

st.set_page_config(page_title="WAYPOINT", page_icon="🧭", layout="wide")


@st.cache_resource
def load_default_service() -> WaypointService:
    return WaypointService.from_files(DEFAULT_PLACES, DEFAULT_EDGES)


def get_service() -> WaypointService:
    """Use uploaded CSVs when the user provides both, else the bundled data."""
    uploaded_places = st.session_state.get("uploaded_places")
    uploaded_edges = st.session_state.get("uploaded_edges")
    if uploaded_places is not None and uploaded_edges is not None:
        try:
            return WaypointService.from_files(uploaded_places, uploaded_edges)
        except Exception as error:  # Show the data problem, keep the app alive.
            st.error(f"Uploaded data could not be used: {error}")
    return load_default_service()


def draw_map(service: WaypointService, result: SearchResult | None, blocked: set[int]):
    """Draw the campus with Matplotlib (pure Python rendering)."""
    fig, ax = plt.subplots(figsize=(13, 8))
    fig.patch.set_facecolor("#04050b")
    ax.set_facecolor("#04050b")

    route_edges = {step.edge_id for step in result.steps} if result else set()
    for edge in service.data.edges:
        start = service.data.places[edge.start]
        end = service.data.places[edge.end]
        if edge.id in blocked:
            ax.plot([start.x, end.x], [start.y, end.y], color="#ef4444",
                    linewidth=2, linestyle=(0, (4, 3)), zorder=1)
        elif edge.id in route_edges:
            ax.plot([start.x, end.x], [start.y, end.y], color="#22d3ee",
                    linewidth=4, zorder=3)
        else:
            ax.plot([start.x, end.x], [start.y, end.y], color="#475569",
                    linewidth=1.2, alpha=0.8, zorder=1)

    for place in service.data.places.values():
        ax.add_patch(
            Rectangle(
                (place.x - place.width / 2, place.y - place.height / 2),
                place.width,
                place.height,
                facecolor=place.color,
                edgecolor="#0f172a",
                linewidth=0.6,
                zorder=4,
            )
        )
        label = (
            place.name.replace("Academic Block", "Block")
            .replace("Administration Block", "Admin")
            .replace("Sewage Treatment Plant", "Sewage Plant")
        )
        ax.text(place.x, place.y - place.height / 2 - 8, label,
                color="white", fontsize=6.5, ha="center", va="bottom", zorder=5)

    if result and result.steps:
        points = [service.data.places[pid].point for pid in result.place_ids]
        ax.scatter([points[0][0]], [points[0][1]], s=140, color="#22c55e", zorder=6)
        ax.scatter([points[-1][0]], [points[-1][1]], s=140, color="#ef4444", zorder=6)

    ax.set_xlim(80, 1150)
    ax.set_ylim(1120, 520)  # Map coordinates grow downwards, like the original.
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    return fig


def main() -> None:
    st.title("🧭 WAYPOINT")
    st.caption(
        "PAF-IAST Smart Campus Navigation — all-Python edition "
        "(OOP + Pandas/NumPy + A* heuristic search + Streamlit)"
    )
    service = get_service()
    names = service.place_names
    ids = list(names)

    with st.sidebar:
        st.header("Plan your walk")
        stop_count = st.number_input("Number of stops", 2, 6, 2)
        defaults = ["gate", "centre", "lib", "a1", "mess", "h1"]
        stops: list[str] = []
        for index in range(int(stop_count)):
            default = defaults[index] if defaults[index] in ids else ids[0]
            stops.append(
                st.selectbox(
                    f"Stop {index + 1}",
                    ids,
                    index=ids.index(default),
                    format_func=lambda pid: names[pid],
                    key=f"stop_{index}",
                )
            )
        algorithm = st.radio(
            "Search algorithm",
            list(service.planners),
            help="A* uses a straight-line heuristic; Dijkstra does not.",
        )
        mode = st.radio(
            "Route mode (rule-based)",
            ["shortest", "accessible", "shaded"],
            help="Accessible avoids stairs. Shaded prefers shaded paths.",
        )
        pace = st.slider("Walking pace (m/s)", 0.8, 2.0, 1.3, 0.1)
        buffer_min = st.number_input("Stair/slope buffer (minutes)", 0, 30, 0)

        edge_labels = {
            edge.id: f"{names[edge.start]} ↔ {names[edge.end]}"
            for edge in service.data.edges
        }
        blocked = set(
            st.multiselect(
                "Blocked paths",
                list(edge_labels),
                format_func=lambda eid: edge_labels[eid],
            )
        )

        st.divider()
        st.subheader("Replace campus data")
        st.file_uploader("places.csv", type="csv", key="uploaded_places")
        st.file_uploader("edges.csv", type="csv", key="uploaded_edges")
        st.caption("Upload both files to use your own cleaned campus data.")

    result: SearchResult | None = None
    error: str | None = None
    try:
        result = service.plan(stops, algorithm, mode, blocked)
    except ValueError as exc:
        error = str(exc)

    route_tab, compare_tab, data_tab, files_tab = st.tabs(
        ["Route", "Algorithm comparison", "Data & cleaning", "Files & export"]
    )

    with route_tab:
        if error:
            st.error(error)
            st.pyplot(draw_map(service, None, blocked))
        elif result is not None:
            minutes = service.walking_minutes(result.total_meters, pace, buffer_min)
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Distance", f"{result.total_meters:,.0f} m")
            col2.metric("Walk time", f"~{minutes:.0f} min")
            col3.metric("Visited nodes", result.visited_nodes)
            col4.metric("Relaxations", result.relaxations)
            st.pyplot(draw_map(service, result, blocked))

            st.subheader("Directions")
            st.dataframe(service.route_frame(result), width="stretch")

            with st.expander("Search trace (how the algorithm explored the graph)"):
                for number, item in enumerate(result.trace, start=1):
                    updates = "; ".join(item["updates"]) or "No distances improved"
                    st.write(
                        f"**Step {number}: {item['name']}** — "
                        f"g(n) = {item['cost']} m, h(n) = {item['heuristic']} m. {updates}"
                    )

            st.subheader("Place inspector")
            inspected = st.selectbox(
                "Inspect a place", ids, format_func=lambda pid: names[pid]
            )
            place = service.data.places[inspected]
            st.write(
                f"**{place.name}** · {place.category} · Floors: {place.floors}"
            )
            if place.amenities:
                st.write("Amenities: " + ", ".join(place.amenities))
            nearest = service.nearest_places(inspected)
            st.write(
                "Nearest places: "
                + ", ".join(f"{name} (~{meters:.0f} m)" for name, meters in nearest)
            )

    with compare_tab:
        st.write(
            "Both algorithms solve the same problem. A* should return the same "
            "optimal distance while visiting fewer nodes, because its heuristic "
            "guides the search towards the goal."
        )
        try:
            comparison = service.compare_algorithms(stops, mode, blocked)
            st.dataframe(comparison, width="stretch")
            st.bar_chart(comparison.set_index("Algorithm")["Visited nodes"])
        except ValueError as exc:
            st.error(str(exc))

    with data_tab:
        st.subheader("Cleaning report")
        st.json(service.data.cleaning_report)
        st.subheader("Places by category (Pandas group-by)")
        st.dataframe(service.data.category_summary(), width="stretch")
        st.subheader("Cleaned places")
        st.dataframe(service.data.places_frame, width="stretch")
        st.subheader("Cleaned edges")
        st.dataframe(service.data.edges_frame, width="stretch")
        st.caption(
            "Edit data/edges.csv and set stairs/shaded to true for paths you "
            "have verified on campus; accessible and shaded modes use those rules."
        )

    with files_tab:
        st.subheader("Download cleaned data")
        st.download_button(
            "Download cleaned places.csv",
            service.data.places_frame.to_csv(index=False),
            "places_cleaned.csv",
            "text/csv",
        )
        st.download_button(
            "Download cleaned edges.csv",
            service.data.edges_frame.to_csv(index=False),
            "edges_cleaned.csv",
            "text/csv",
        )
        if result is not None:
            st.subheader("Download route")
            st.download_button(
                "Download route.csv",
                service.route_frame(result).to_csv(index=False),
                "route.csv",
                "text/csv",
            )
            st.download_button(
                "Download route.json",
                service.route_json(result, mode),
                "route.json",
                "application/json",
            )
            preset = json.dumps({"stops": stops, "algorithm": algorithm, "mode": mode})
            st.download_button(
                "Download preset.json", preset, "preset.json", "application/json"
            )


if __name__ == "__main__":
    main()
