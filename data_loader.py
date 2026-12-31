"""Pandas/NumPy data loading, cleaning and transformation.

The original project hard-coded campus data inside ``campus.py``.  This
version keeps the data in CSV files, so it can be inspected, corrected and
replaced without editing Python code.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd

from .models import Edge, Place

METERS_PER_PIXEL = 0.85  # Approximate scale carried over from the original map.

PLACE_COLUMNS = [
    "id", "name", "category", "x", "y", "width", "height",
    "color", "floors", "amenities",
]
EDGE_COLUMNS = ["id", "start", "end", "stairs", "shaded", "surface"]


@dataclass
class CampusData:
    places: dict[str, Place]
    edges: list[Edge]
    places_frame: pd.DataFrame
    edges_frame: pd.DataFrame
    cleaning_report: dict[str, int]

    @property
    def coordinates(self) -> np.ndarray:
        """Place coordinates as a NumPy array, in DataFrame row order."""
        return self.places_frame[["x", "y"]].to_numpy(dtype=float)

    def category_summary(self) -> pd.DataFrame:
        """Pandas group-by transformation used in the data tab."""
        return (
            self.places_frame.groupby("category", as_index=False)
            .agg(places=("id", "count"), mean_x=("x", "mean"), mean_y=("y", "mean"))
            .round(1)
            .sort_values("places", ascending=False)
        )


class CampusDataLoader:
    """Loads and cleans the two CSV files that describe the campus."""

    def load(self, places_source, edges_source) -> CampusData:
        raw_places = pd.read_csv(self._readable(places_source), dtype=str)
        raw_edges = pd.read_csv(self._readable(edges_source), dtype=str)
        report: dict[str, int] = {
            "place_rows_in": len(raw_places),
            "edge_rows_in": len(raw_edges),
        }

        places_frame = self._clean_places(raw_places, report)
        edges_frame = self._clean_edges(raw_edges, set(places_frame["id"]), report)
        report["place_rows_out"] = len(places_frame)
        report["edge_rows_out"] = len(edges_frame)

        places = {
            row.id: Place(
                id=row.id,
                name=row.name,
                category=row.category,
                x=float(row.x),
                y=float(row.y),
                width=float(row.width),
                height=float(row.height),
                color=row.color,
                floors=row.floors,
                amenities=tuple(
                    item.strip() for item in str(row.amenities).split(";") if item.strip()
                ),
            )
            for row in places_frame.itertuples(index=False)
        }
        edges = [
            Edge(
                id=int(row.id),
                start=row.start,
                end=row.end,
                stairs=bool(row.stairs),
                shaded=bool(row.shaded),
                surface=row.surface,
            )
            for row in edges_frame.itertuples(index=False)
        ]
        return CampusData(places, edges, places_frame, edges_frame, report)

    @staticmethod
    def _readable(source):
        """Accept a path, uploaded bytes, or a Streamlit uploaded file."""
        if isinstance(source, (str, Path)):
            return source
        if isinstance(source, bytes):
            return BytesIO(source)
        if hasattr(source, "getvalue"):  # Streamlit UploadedFile
            return BytesIO(source.getvalue())
        if isinstance(source, BinaryIO):
            return source
        return source

    @staticmethod
    def _clean_places(frame: pd.DataFrame, report: dict[str, int]) -> pd.DataFrame:
        frame = frame.copy()
        frame.columns = [str(c).strip().lower() for c in frame.columns]
        missing = [c for c in ("id", "name", "category", "x", "y") if c not in frame]
        if missing:
            raise ValueError(f"places.csv is missing columns: {', '.join(missing)}")
        for column in PLACE_COLUMNS:
            if column not in frame:
                frame[column] = np.nan
        frame = frame[PLACE_COLUMNS]

        # Text cleaning: remove accidental spaces and normalise identifiers.
        for column in ("id", "name", "category", "color", "floors", "amenities"):
            frame[column] = frame[column].astype("string").str.strip()
        frame["id"] = frame["id"].str.lower()
        frame["category"] = frame["category"].str.title()

        # Numeric cleaning: bad values become NaN, then invalid rows are dropped.
        for column in ("x", "y", "width", "height"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        before = len(frame)
        frame = frame.dropna(subset=["id", "name", "x", "y"])
        frame = frame[(frame["id"] != "") & (frame["name"] != "")]
        report["invalid_place_rows_removed"] = before - len(frame)

        before = len(frame)
        frame = frame.drop_duplicates(subset="id", keep="first")
        report["duplicate_place_ids_removed"] = before - len(frame)

        frame["category"] = frame["category"].fillna("Other").replace("", "Other")
        frame["width"] = frame["width"].fillna(36).clip(lower=4)
        frame["height"] = frame["height"].fillna(26).clip(lower=4)
        frame["color"] = frame["color"].fillna("#38bdf8").replace("", "#38bdf8")
        frame["floors"] = frame["floors"].fillna("Not recorded").replace("", "Not recorded")
        frame["amenities"] = frame["amenities"].fillna("")
        return frame.sort_values("name").reset_index(drop=True)

    @staticmethod
    def _clean_edges(
        frame: pd.DataFrame, valid_ids: set[str], report: dict[str, int]
    ) -> pd.DataFrame:
        frame = frame.copy()
        frame.columns = [str(c).strip().lower() for c in frame.columns]
        missing = [c for c in ("start", "end") if c not in frame]
        if missing:
            raise ValueError(f"edges.csv is missing columns: {', '.join(missing)}")
        for column in EDGE_COLUMNS:
            if column not in frame:
                frame[column] = np.nan
        frame = frame[EDGE_COLUMNS]

        for column in ("start", "end", "surface"):
            frame[column] = frame[column].astype("string").str.strip().str.lower()
        frame["surface"] = frame["surface"].fillna("paved").replace("", "paved")
        frame["stairs"] = CampusDataLoader._to_bool(frame["stairs"])
        frame["shaded"] = CampusDataLoader._to_bool(frame["shaded"])

        before = len(frame)
        frame = frame.dropna(subset=["start", "end"])
        frame = frame[frame["start"].isin(valid_ids) & frame["end"].isin(valid_ids)]
        frame = frame[frame["start"] != frame["end"]]
        report["invalid_edge_rows_removed"] = before - len(frame)

        # An undirected path listed twice (A-B and B-A) is one path.
        pair = frame.apply(lambda r: tuple(sorted((r["start"], r["end"]))), axis=1)
        before = len(frame)
        frame = frame.loc[~pair.duplicated(keep="first")]
        report["duplicate_edges_removed"] = before - len(frame)

        frame = frame.reset_index(drop=True)
        frame["id"] = np.arange(len(frame), dtype=int)
        return frame

    @staticmethod
    def _to_bool(series: pd.Series) -> pd.Series:
        return (
            series.astype("string")
            .str.strip()
            .str.lower()
            .map({"true": True, "1": True, "yes": True, "y": True,
                  "false": False, "0": False, "no": False, "n": False})
            .fillna(False)
            .astype(bool)
        )
