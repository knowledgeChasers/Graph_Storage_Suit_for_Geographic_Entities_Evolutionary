#!/usr/bin/env python3
"""Generate 2020 parcel adjacency facts for the IJGIS postgis evidence pack.

Primary path: GeoPandas + Shapely ``touches``.
Fallback path: pure-Python DBF/SHP parsing with boundary segment touch tests.

The script appends symmetric ADJACENT_TO facts derived from the 2020 MapPLUTO
geometry snapshot to a copy of the existing cadastral fact table. It never
overwrites the original fact table.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import struct
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple


try:  # Optional; unavailable in the current Windows sandbox.
    import geopandas as gpd  # type: ignore
    import pandas as pd  # type: ignore
    from shapely.validation import make_valid  # type: ignore
except Exception:  # pragma: no cover - exercised in dependency-light environments.
    gpd = None
    pd = None
    make_valid = None


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CADASTRAL_ROOT = PROJECT_ROOT / "case_study" / "cadastral"
DATA_ROOT = CADASTRAL_ROOT / "data"
RESULTS_ROOT = CADASTRAL_ROOT / "results"
Point = Tuple[float, float]
Segment = Tuple[Point, Point]
Pair = Tuple[str, str]


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.resolve().name


def _normalize_bbl(raw: Any) -> Optional[str]:
    text = str(raw).strip()
    if not text:
        return None
    try:
        return str(int(float(text)))
    except ValueError:
        digits = "".join(ch for ch in text if ch.isdigit())
        return digits or None


def _read_fact_entity_ids(facts_csv: Path) -> set[str]:
    entity_ids: set[str] = set()
    with facts_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            entity_ids.add(str(row["EntityID"]))
    return entity_ids


def _compute_adjacency_geopandas(shapefile: Path, target_crs: str) -> Tuple[List[Pair], set[str], str, int]:
    if gpd is None or pd is None or make_valid is None:
        raise ImportError("geopandas stack is not available")

    try:
        gdf = gpd.read_file(shapefile, engine="pyogrio", columns=["BBL", "BOROUGH", "geometry"])
    except Exception:
        gdf = gpd.read_file(shapefile)

    rename: Dict[str, str] = {}
    for col in gdf.columns:
        upper = col.upper()
        if upper == "BBL":
            rename[col] = "BBL"
        elif upper == "BOROUGH":
            rename[col] = "BOROUGH"
    gdf = gdf.rename(columns=rename)
    if "BBL" not in gdf.columns:
        raise ValueError("MapPLUTO 2020 data does not contain a BBL column")

    gdf["BBL"] = pd.to_numeric(gdf["BBL"], errors="coerce").fillna(0).astype("int64").astype(str)
    gdf = gdf[gdf["BBL"] != "0"].copy()
    if "BOROUGH" in gdf.columns:
        borough = gdf["BOROUGH"].astype(str).str.upper()
        gdf = gdf[(borough == "MN") | (borough == "1")].copy()
    else:
        gdf = gdf[gdf["BBL"].str.startswith("1")].copy()

    if gdf.crs is None:
        raise ValueError("MapPLUTO 2020 data has no CRS; cannot compute adjacency safely")
    if str(gdf.crs) != target_crs:
        gdf = gdf.to_crs(target_crs)

    gdf["geometry"] = gdf["geometry"].map(lambda geom: make_valid(geom) if geom is not None else None)
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    gdf = gdf.drop_duplicates(subset=["BBL"], keep="first")
    gdf = gdf[["BBL", "geometry"]].reset_index(drop=True)

    left = gdf.rename(columns={"BBL": "BBL_left"})
    right = gdf.rename(columns={"BBL": "BBL_right"})
    joined = gpd.sjoin(left, right, how="inner", predicate="touches")
    pairs_df = joined[["BBL_left", "BBL_right"]].copy()
    pairs_df = pairs_df[pairs_df["BBL_left"] != pairs_df["BBL_right"]]
    pairs_df["source"] = pairs_df[["BBL_left", "BBL_right"]].min(axis=1)
    pairs_df["target"] = pairs_df[["BBL_left", "BBL_right"]].max(axis=1)
    pairs_df = pairs_df[["source", "target"]].drop_duplicates().sort_values(["source", "target"])

    pairs = [(str(row.source), str(row.target)) for row in pairs_df.itertuples(index=False)]
    return pairs, set(gdf["BBL"].astype(str)), "geopandas_touches", int(len(gdf))


def _read_dbf_keep_map(dbf_path: Path) -> Dict[int, str]:
    """Return zero-based DBF record index -> Manhattan BBL."""
    keep: Dict[int, str] = {}
    with dbf_path.open("rb") as fh:
        header = fh.read(32)
        if len(header) != 32:
            raise ValueError(f"Invalid DBF header: {dbf_path}")
        n_records = struct.unpack("<I", header[4:8])[0]
        header_len = struct.unpack("<H", header[8:10])[0]
        record_len = struct.unpack("<H", header[10:12])[0]

        fields = []
        offset = 1
        while True:
            desc = fh.read(32)
            if not desc or desc[0] == 0x0D:
                break
            name = desc[:11].split(b"\x00", 1)[0].decode("ascii", errors="ignore").strip().upper()
            length = desc[16]
            fields.append({"name": name, "offset": offset, "length": length})
            offset += length

        by_name = {field["name"]: field for field in fields}
        bbl_field = by_name.get("BBL")
        borough_field = by_name.get("BOROUGH") or by_name.get("BORO") or by_name.get("BOROCODE")
        if bbl_field is None:
            raise ValueError(f"DBF file lacks BBL field: {dbf_path}")

        fh.seek(header_len)
        for idx in range(n_records):
            record = fh.read(record_len)
            if len(record) != record_len:
                break
            if record[:1] == b"*":
                continue
            raw_bbl = record[bbl_field["offset"] : bbl_field["offset"] + bbl_field["length"]]
            bbl = _normalize_bbl(raw_bbl.decode("latin1", errors="ignore"))
            if not bbl:
                continue

            is_manhattan = bbl.startswith("1")
            if borough_field is not None:
                raw_boro = record[borough_field["offset"] : borough_field["offset"] + borough_field["length"]]
                boro = raw_boro.decode("latin1", errors="ignore").strip().upper()
                is_manhattan = boro in {"MN", "1", "MANHATTAN"} or bbl.startswith("1")
            if is_manhattan:
                keep[idx] = bbl
    return keep


def _iter_shp_records(shp_path: Path, keep_map: Dict[int, str]) -> Iterator[Dict[str, Any]]:
    with shp_path.open("rb") as fh:
        header = fh.read(100)
        if len(header) != 100:
            raise ValueError(f"Invalid SHP header: {shp_path}")
        record_idx = 0
        while True:
            rec_header = fh.read(8)
            if not rec_header:
                break
            if len(rec_header) != 8:
                raise ValueError("Truncated SHP record header")
            content_len_words = struct.unpack(">i", rec_header[4:8])[0]
            content = fh.read(content_len_words * 2)
            if record_idx in keep_map:
                parsed = _parse_polygon_record(content, keep_map[record_idx])
                if parsed is not None:
                    yield parsed
            record_idx += 1


def _parse_polygon_record(content: bytes, bbl: str) -> Optional[Dict[str, Any]]:
    if len(content) < 44:
        return None
    shape_type = struct.unpack("<i", content[:4])[0]
    if shape_type == 0:
        return None
    if shape_type not in {5, 15, 25}:
        return None
    minx, miny, maxx, maxy = struct.unpack("<4d", content[4:36])
    num_parts = struct.unpack("<i", content[36:40])[0]
    num_points = struct.unpack("<i", content[40:44])[0]
    if num_parts <= 0 or num_points <= 1:
        return None
    parts_offset = 44
    points_offset = parts_offset + 4 * num_parts
    if len(content) < points_offset + 16 * num_points:
        return None
    parts = list(struct.unpack(f"<{num_parts}i", content[parts_offset:points_offset]))
    parts.append(num_points)
    coords = struct.unpack(f"<{num_points * 2}d", content[points_offset : points_offset + 16 * num_points])
    points: List[Point] = [(coords[i], coords[i + 1]) for i in range(0, len(coords), 2)]

    segments: List[Tuple[float, float, float, float, Segment]] = []
    for part_idx in range(num_parts):
        start = parts[part_idx]
        end = parts[part_idx + 1]
        ring = points[start:end]
        if len(ring) < 2:
            continue
        if ring[0] != ring[-1]:
            ring = ring + [ring[0]]
        for p1, p2 in zip(ring, ring[1:]):
            sx1 = min(p1[0], p2[0])
            sy1 = min(p1[1], p2[1])
            sx2 = max(p1[0], p2[0])
            sy2 = max(p1[1], p2[1])
            segments.append((sx1, sy1, sx2, sy2, (p1, p2)))

    if not segments:
        return None
    return {"bbl": bbl, "bbox": (minx, miny, maxx, maxy), "segments": segments}


def _bbox_maybe_touch(a: Sequence[float], b: Sequence[float], tol: float) -> bool:
    return not (a[2] < b[0] - tol or b[2] < a[0] - tol or a[3] < b[1] - tol or b[3] < a[1] - tol)


def _orientation(a: Point, b: Point, c: Point) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(a: Point, b: Point, c: Point, tol: float) -> bool:
    return (
        min(a[0], c[0]) - tol <= b[0] <= max(a[0], c[0]) + tol
        and min(a[1], c[1]) - tol <= b[1] <= max(a[1], c[1]) + tol
        and abs(_orientation(a, c, b)) <= tol
    )


def _segments_touch(seg1: Segment, seg2: Segment, tol: float) -> bool:
    a, b = seg1
    c, d = seg2
    o1 = _orientation(a, b, c)
    o2 = _orientation(a, b, d)
    o3 = _orientation(c, d, a)
    o4 = _orientation(c, d, b)

    if abs(o1) <= tol and _on_segment(a, c, b, tol):
        return True
    if abs(o2) <= tol and _on_segment(a, d, b, tol):
        return True
    if abs(o3) <= tol and _on_segment(c, a, d, tol):
        return True
    if abs(o4) <= tol and _on_segment(c, b, d, tol):
        return True
    return (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0)


def _boundaries_touch(poly_a: Dict[str, Any], poly_b: Dict[str, Any], tol: float) -> bool:
    for sx1, sy1, sx2, sy2, seg1 in poly_a["segments"]:
        for tx1, ty1, tx2, ty2, seg2 in poly_b["segments"]:
            if sx2 < tx1 - tol or tx2 < sx1 - tol or sy2 < ty1 - tol or ty2 < sy1 - tol:
                continue
            if _segments_touch(seg1, seg2, tol):
                return True
    return False


def _compute_adjacency_pure(shapefile: Path, tolerance: float) -> Tuple[List[Pair], set[str], str, int]:
    dbf_path = shapefile.with_suffix(".dbf")
    keep_map = _read_dbf_keep_map(dbf_path)
    start = time.time()
    polygons = list(_iter_shp_records(shapefile, keep_map))
    polygons.sort(key=lambda item: (item["bbox"][0], item["bbox"][1], item["bbl"]))

    pairs: set[Pair] = set()
    active: List[Dict[str, Any]] = []
    for idx, poly in enumerate(polygons, 1):
        minx, miny, maxx, maxy = poly["bbox"]
        active = [candidate for candidate in active if candidate["bbox"][2] >= minx - tolerance]
        for candidate in active:
            if not _bbox_maybe_touch(poly["bbox"], candidate["bbox"], tolerance):
                continue
            if _boundaries_touch(poly, candidate, tolerance):
                source, target = sorted((poly["bbl"], candidate["bbl"]))
                if source != target:
                    pairs.add((source, target))
        active.append(poly)
        if idx % 5000 == 0:
            print(f"processed {idx:,}/{len(polygons):,} Manhattan geometries; pairs={len(pairs):,}")

    elapsed = time.time() - start
    print(f"pure-python adjacency completed in {elapsed:.1f}s")
    return sorted(pairs), {poly["bbl"] for poly in polygons}, "pure_shp_boundary_touch", len(polygons)


def _compute_adjacency(shapefile: Path, target_crs: str, tolerance: float, force_pure: bool) -> Tuple[List[Pair], set[str], str, int]:
    if not force_pure:
        try:
            return _compute_adjacency_geopandas(shapefile, target_crs)
        except Exception as exc:
            print(f"geopandas path unavailable, falling back to pure parser: {exc}")
    return _compute_adjacency_pure(shapefile, tolerance)


def _write_enhanced_facts(
    base_facts: Path,
    output_facts: Path,
    pairs: Iterable[Pair],
    start_year: int,
    end_value: int,
) -> int:
    output_facts.parent.mkdir(parents=True, exist_ok=True)
    directed_rows = 0
    with base_facts.open("r", encoding="utf-8", newline="") as src, output_facts.open(
        "w", encoding="utf-8", newline=""
    ) as dst:
        reader = csv.reader(src)
        writer = csv.writer(dst, lineterminator="\n")
        header = next(reader)
        writer.writerow(header)
        for row in reader:
            writer.writerow(row)

        for source, target in pairs:
            writer.writerow([source, "Parcel", "ADJACENT_TO", target, 1, start_year, end_value])
            writer.writerow([target, "Parcel", "ADJACENT_TO", source, 1, start_year, end_value])
            directed_rows += 2
    return directed_rows


def _write_adjacency_csv(path: Path, pairs: Iterable[Pair], start_year: int, end_value: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["source", "target", "start", "end"], lineterminator="\n")
        writer.writeheader()
        for source, target in pairs:
            writer.writerow({"source": source, "target": target, "start": start_year, "end": end_value})


def _degree_summary(pairs: Iterable[Pair], limit: int = 10) -> List[Dict[str, Any]]:
    counts: Dict[str, int] = {}
    for source, target in pairs:
        counts[source] = counts.get(source, 0) + 1
        counts[target] = counts.get(target, 0) + 1
    top = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:limit]
    return [{"bbl": bbl, "degree": degree} for bbl, degree in top]


def _validate_pairs(pairs: Sequence[Pair], valid_bbls: set[str], fact_entity_ids: set[str]) -> Dict[str, Any]:
    pair_set = set(pairs)
    self_loops = sum(1 for source, target in pairs if source == target)
    missing_from_2020 = sum(1 for source, target in pairs if source not in valid_bbls or target not in valid_bbls)
    missing_from_facts = sum(1 for source, target in pairs if source not in fact_entity_ids or target not in fact_entity_ids)
    duplicate_undirected = len(pairs) - len(pair_set)
    return {
        "self_loops": self_loops,
        "duplicate_undirected_pairs": duplicate_undirected,
        "pairs_with_endpoint_missing_from_2020": missing_from_2020,
        "pairs_with_endpoint_missing_from_base_facts": missing_from_facts,
        "valid": self_loops == 0
        and duplicate_undirected == 0
        and missing_from_2020 == 0
        and missing_from_facts == 0,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-facts", type=Path, default=DATA_ROOT / "final_manhattan_facts.csv")
    parser.add_argument("--shapefile", type=Path, default=DATA_ROOT / "MapPLUTO_Data" / "2020" / "MapPLUTO.shp")
    parser.add_argument(
        "--output-facts",
        type=Path,
        default=DATA_ROOT / "final_manhattan_facts_with_adjacency_2020.csv",
    )
    parser.add_argument("--adjacency-csv", type=Path, default=DATA_ROOT / "adjacency_2020_edges.csv")
    parser.add_argument("--summary-json", type=Path, default=RESULTS_ROOT / "adjacency_2020_summary.json")
    parser.add_argument("--target-crs", default="EPSG:2263")
    parser.add_argument("--start-year", type=int, default=2020)
    parser.add_argument("--end-value", type=int, default=9999)
    parser.add_argument("--tolerance", type=float, default=1.0e-6)
    parser.add_argument("--force-pure", action="store_true", help="Use the dependency-free SHP/DBF parser.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_facts = args.base_facts.resolve()
    output_facts = args.output_facts.resolve()
    adjacency_csv = args.adjacency_csv.resolve()
    summary_json = args.summary_json.resolve()
    shapefile = args.shapefile.resolve()

    if base_facts == output_facts:
        raise ValueError("Refusing to overwrite the base fact table")
    if not base_facts.exists():
        raise FileNotFoundError(f"Base fact table not found: {base_facts}")
    if not shapefile.exists():
        raise FileNotFoundError(f"2020 MapPLUTO shapefile not found: {shapefile}")

    pairs, valid_bbls, method, n_parcels = _compute_adjacency(
        shapefile, args.target_crs, args.tolerance, args.force_pure
    )
    fact_entity_ids = _read_fact_entity_ids(base_facts)
    validation = _validate_pairs(pairs, valid_bbls, fact_entity_ids)
    if not validation["valid"]:
        raise ValueError(f"Adjacency validation failed: {validation}")

    directed_rows = _write_enhanced_facts(base_facts, output_facts, pairs, args.start_year, args.end_value)
    _write_adjacency_csv(adjacency_csv, pairs, args.start_year, args.end_value)

    summary = {
        "base_facts": _display_path(base_facts),
        "output_facts": _display_path(output_facts),
        "adjacency_csv": _display_path(adjacency_csv),
        "shapefile": _display_path(shapefile),
        "snapshot_year": args.start_year,
        "end_value": args.end_value,
        "method": method,
        "directionality": "bidirectional facts appended from canonical undirected parcel boundary-touch pairs",
        "n_2020_manhattan_parcels": int(n_parcels),
        "n_undirected_adjacency_pairs": int(len(pairs)),
        "n_directed_adjacency_facts_appended": int(directed_rows),
        "base_fact_entities": int(len(fact_entity_ids)),
        "validation": validation,
        "top_degree_parcels": _degree_summary(pairs),
    }
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
