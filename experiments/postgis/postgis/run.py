#!/usr/bin/env python3
"""Run a minimal PostgreSQL/PostGIS comparison for the cadastral postgis.

This version deliberately avoids Python GIS/database dependencies. It prepares
AMA-like and SVM-like relational tables from the fact CSV with the standard
library, imports the 2020 MapPLUTO geometry with ``shp2pgsql``, and measures
Q3/Q4/Q5 through ``psql``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import statistics
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT_ROOT = Path(__file__).resolve().parent
CADASTRAL_ROOT = PROJECT_ROOT / "case_study" / "cadastral"
POSTGIS_DATA_ROOT = EXPERIMENT_ROOT / "data"
POSTGIS_SQL_ROOT = EXPERIMENT_ROOT / "sql"
POSTGIS_RESULTS_ROOT = EXPERIMENT_ROOT / "results"

ATTRS = ("AssessTot", "LandUse")
YEARS = tuple(range(2011, 2021))


def _display_path(path: Path) -> str:
    """Store repository paths portably in result metadata."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return resolved.name


def _safe_int(value: Any) -> Optional[int]:
    if value in (None, "", "None"):
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _load_histories(facts_csv: Path) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    histories: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    with facts_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if row["Type"] != "0" or row["Attribute"] not in ATTRS:
                continue
            start = _safe_int(row["Start"])
            end = _safe_int(row["End"])
            if start is None:
                continue
            histories[str(row["EntityID"])][row["Attribute"]].append(
                {"start": start, "end": end if end is not None else 9999, "value": str(row["Value"])}
            )

    for attr_map in histories.values():
        for attr in ATTRS:
            attr_map[attr].sort(key=lambda item: (item["start"], item["end"] or 9999))
    return histories


def _value_at(history: List[Dict[str, Any]], year: int) -> Optional[str]:
    candidates = [
        item
        for item in history
        if item["start"] <= year and (item.get("end") in (None, 9999) or int(item["end"]) >= year)
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda item: item["start"])["value"]


def _to_float(value: Optional[str]) -> Optional[float]:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _build_ama_rows(histories: Dict[str, Dict[str, List[Dict[str, Any]]]]) -> List[Tuple[str, str, str]]:
    rows: List[Tuple[str, str, str]] = []
    for bbl, attr_map in sorted(histories.items()):
        rows.append(
            (
                bbl,
                json.dumps(attr_map.get("AssessTot", []), separators=(",", ":")),
                json.dumps(attr_map.get("LandUse", []), separators=(",", ":")),
            )
        )
    return rows


def _build_svm_rows(
    histories: Dict[str, Dict[str, List[Dict[str, Any]]]]
) -> List[Tuple[str, int, Optional[float], Optional[str]]]:
    rows: List[Tuple[str, int, Optional[float], Optional[str]]] = []
    for bbl, attr_map in sorted(histories.items()):
        assess_history = attr_map.get("AssessTot", [])
        landuse_history = attr_map.get("LandUse", [])
        for year in YEARS:
            rows.append(
                (
                    bbl,
                    year,
                    _to_float(_value_at(assess_history, year)),
                    _value_at(landuse_history, year),
                )
            )
    return rows


def _load_target_metadata(adjacency_summary: Path, facts_csv: Path, adjacency_csv: Path) -> Dict[str, Any]:
    neo4j_meta = (
        PROJECT_ROOT
        / "experiments"
        / "postgis"
        / "cadastral_neo4j"
        / "results"
        / "run_metadata.json"
    )
    if neo4j_meta.exists():
        data = json.loads(neo4j_meta.read_text(encoding="utf-8"))
        inferred = data.get("inferred_filters") or {}
        if data.get("target_bbl") and inferred:
            return {
                "bbl": str(data["target_bbl"]),
                "time": 2020,
                "neighbor_time": 2020,
                "start_year": 2011,
                "end_year": 2020,
                "landuse": str(inferred.get("landuse", "4")),
                "min_assess": int(inferred.get("min_assess", 0)),
                "neighbor_count": int(inferred.get("neighbor_count", 0)),
                "source": _display_path(neo4j_meta),
            }

    summary = json.loads(adjacency_summary.read_text(encoding="utf-8"))
    target_bbl = str((summary.get("top_degree_parcels") or [{"bbl": "1000287501"}])[0]["bbl"])
    neighbors = set()
    with adjacency_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            source = str(row["source"])
            target = str(row["target"])
            if source == target_bbl:
                neighbors.add(target)
            elif target == target_bbl:
                neighbors.add(source)

    histories = _load_histories(facts_csv)
    landuses = []
    assess = []
    for neighbor in neighbors:
        attr_map = histories.get(neighbor, {})
        landuse = _value_at(attr_map.get("LandUse", []), 2020)
        assess_value = _to_float(_value_at(attr_map.get("AssessTot", []), 2020))
        if landuse:
            landuses.append(landuse)
        if assess_value is not None:
            assess.append(assess_value)

    return {
        "bbl": target_bbl,
        "time": 2020,
        "neighbor_time": 2020,
        "start_year": 2011,
        "end_year": 2020,
        "landuse": max(set(landuses), key=landuses.count) if landuses else "4",
        "min_assess": max(0, int(min(assess) - 1)) if assess else 0,
        "neighbor_count": len(neighbors),
        "source": str(adjacency_summary),
    }


def _find_executable(name: str, explicit: Optional[Path]) -> Path:
    if explicit is not None:
        path = explicit.expanduser().resolve()
        if path.exists():
            return path
        raise FileNotFoundError(f"{name} not found at explicit path: {path}")

    found = shutil.which(name)
    if found:
        return Path(found)

    candidates = [
        Path(r"D:\Program Files\PostgreSQL\17\bin") / name,
        Path(r"C:\Program Files\PostgreSQL\17\bin") / name,
        Path(r"D:\Program Files\PostgreSQL\16\bin") / name,
        Path(r"C:\Program Files\PostgreSQL\16\bin") / name,
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Unable to locate {name}; pass --{name.replace('.exe', '')}.")


def _write_csv(path: Path, fieldnames: Iterable[str], rows: Iterable[Tuple[Any, ...]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(list(fieldnames))
        for row in rows:
            writer.writerow(["" if value is None else value for value in row])
            count += 1
    return count


def _sql_file_path(path: Path) -> str:
    return str(path.resolve()).replace("\\", "/").replace("'", "''")


def _sql_literal(value: Any) -> str:
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    return "'" + str(value).replace("'", "''") + "'"


class PsqlRunner:
    def __init__(self, psql: Path, host: str, port: int, database: str, user: str, password: str):
        self.psql = psql
        self.host = host
        self.port = port
        self.database = database
        self.user = user
        self.password = password

    def env(self) -> Dict[str, str]:
        env = os.environ.copy()
        env["PGPASSWORD"] = self.password
        env["PGCLIENTENCODING"] = "UTF8"
        return env

    def base_cmd(self, *, tuples_only: bool = False) -> List[str]:
        cmd = [
            str(self.psql),
            "-X",
            "-v",
            "ON_ERROR_STOP=1",
            "-P",
            "pager=off",
            "-h",
            self.host,
            "-p",
            str(self.port),
            "-U",
            self.user,
            "-d",
            self.database,
        ]
        if tuples_only:
            cmd.extend(["-t", "-A"])
        return cmd

    def run_sql(self, sql: str, *, tuples_only: bool = False, timeout: int = 600) -> str:
        result = subprocess.run(
            self.base_cmd(tuples_only=tuples_only) + ["-q", "-c", sql],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=self.env(),
            timeout=timeout,
        )
        if result.returncode != 0:
            raise RuntimeError(
                "psql command failed\n"
                f"SQL:\n{sql}\n"
                f"STDOUT:\n{result.stdout}\n"
                f"STDERR:\n{result.stderr}"
            )
        return result.stdout.strip()

    def run_file(self, path: Path, *, timeout: int = 1800) -> str:
        result = subprocess.run(
            self.base_cmd() + ["-q", "-f", str(path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=self.env(),
            timeout=timeout,
        )
        if result.returncode != 0:
            raise RuntimeError(
                "psql file execution failed\n"
                f"FILE: {path}\n"
                f"STDOUT:\n{result.stdout}\n"
                f"STDERR:\n{result.stderr}"
            )
        return (result.stdout + "\n" + result.stderr).strip()

    def query_json(self, sql: str, *, timeout: int = 600) -> Any:
        text = self.run_sql(sql, tuples_only=True, timeout=timeout).strip()
        return json.loads(text)

    def query_scalar(self, sql: str, *, timeout: int = 600) -> str:
        return self.run_sql(sql, tuples_only=True, timeout=timeout).strip()


def write_load_files(facts_csv: Path, output_dir: Path) -> Dict[str, Any]:
    histories = _load_histories(facts_csv)
    ama_rows = _build_ama_rows(histories)
    svm_rows = _build_svm_rows(histories)

    ama_csv = output_dir / "cad_ama.csv"
    svm_csv = output_dir / "cad_svm.csv"
    n_ama = _write_csv(ama_csv, ("bbl", "assess_tot_hist", "landuse_hist"), ama_rows)
    n_svm = _write_csv(svm_csv, ("bbl", "year", "assess_tot", "landuse"), svm_rows)

    return {
        "histories": len(histories),
        "ama_csv": str(ama_csv.resolve()),
        "svm_csv": str(svm_csv.resolve()),
        "n_ama_rows": n_ama,
        "n_svm_rows": n_svm,
    }


def write_prepare_sql(load_summary: Dict[str, Any], path: Path) -> None:
    ama_csv = _sql_file_path(Path(load_summary["ama_csv"]))
    svm_csv = _sql_file_path(Path(load_summary["svm_csv"]))
    sql = f"""
CREATE EXTENSION IF NOT EXISTS postgis;

DROP TABLE IF EXISTS cad_ama CASCADE;
DROP TABLE IF EXISTS cad_svm CASCADE;
DROP TABLE IF EXISTS parcel_geom_2020 CASCADE;

CREATE TABLE cad_ama (
    bbl TEXT PRIMARY KEY,
    assess_tot_hist JSONB NOT NULL,
    landuse_hist JSONB NOT NULL
);

CREATE TABLE cad_svm (
    bbl TEXT NOT NULL,
    year INT NOT NULL,
    assess_tot NUMERIC,
    landuse TEXT,
    PRIMARY KEY (bbl, year)
);

\\copy cad_ama (bbl, assess_tot_hist, landuse_hist) FROM '{ama_csv}' WITH (FORMAT csv, HEADER true)
\\copy cad_svm (bbl, year, assess_tot, landuse) FROM '{svm_csv}' WITH (FORMAT csv, HEADER true)

CREATE INDEX idx_cad_svm_year ON cad_svm (year);
CREATE INDEX idx_cad_svm_landuse_assess ON cad_svm (landuse, assess_tot);

CREATE TABLE parcel_geom_2020 AS
WITH normalized AS (
    SELECT DISTINCT ON (round(bbl::numeric)::bigint::text)
        round(bbl::numeric)::bigint::text AS bbl,
        ST_Multi(ST_CollectionExtract(ST_MakeValid(geom), 3))::geometry(MultiPolygon, 2263) AS geom
    FROM parcel_geom_raw_2020
    WHERE bbl IS NOT NULL
      AND geom IS NOT NULL
      AND (
          upper(coalesce(borough::text, '')) IN ('MN', '1', 'MANHATTAN')
          OR round(bbl::numeric)::bigint::text LIKE '1%'
      )
    ORDER BY round(bbl::numeric)::bigint::text, gid
)
SELECT bbl, geom
FROM normalized
WHERE bbl <> ''
  AND geom IS NOT NULL
  AND NOT ST_IsEmpty(geom);

ALTER TABLE parcel_geom_2020 ADD PRIMARY KEY (bbl);
CREATE INDEX idx_parcel_geom_2020_geom ON parcel_geom_2020 USING GIST (geom);

ANALYZE cad_ama;
ANALYZE cad_svm;
ANALYZE parcel_geom_2020;
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(sql.strip() + "\n", encoding="utf-8")


def run_shp2pgsql(shp2pgsql: Path, runner: PsqlRunner, shapefile: Path, log_path: Path) -> Dict[str, Any]:
    runner.run_sql("CREATE EXTENSION IF NOT EXISTS postgis; DROP TABLE IF EXISTS parcel_geom_raw_2020 CASCADE;")
    shp_cmd = [
        str(shp2pgsql),
        "-c",
        "-D",
        "-I",
        "-s",
        "2263",
        "-t",
        "2D",
        "-g",
        "geom",
        "-W",
        "UTF-8",
        str(shapefile),
        "parcel_geom_raw_2020",
    ]
    psql_cmd = runner.base_cmd() + ["-q"]

    start = time.perf_counter()
    shp_proc = subprocess.Popen(shp_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert shp_proc.stdout is not None
    psql_proc = subprocess.Popen(
        psql_cmd,
        stdin=shp_proc.stdout,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=runner.env(),
    )
    shp_proc.stdout.close()
    psql_out, psql_err = psql_proc.communicate()
    shp_err = shp_proc.stderr.read() if shp_proc.stderr is not None else b""
    shp_code = shp_proc.wait()
    elapsed = time.perf_counter() - start

    log = {
        "shp2pgsql_command": shp_cmd,
        "psql_command": [item if item != runner.password else "<password>" for item in psql_cmd],
        "elapsed_s": elapsed,
        "shp2pgsql_returncode": shp_code,
        "psql_returncode": psql_proc.returncode,
        "shp2pgsql_stderr": shp_err.decode("utf-8", errors="replace"),
        "psql_stdout_tail": psql_out.decode("utf-8", errors="replace")[-4000:],
        "psql_stderr": psql_err.decode("utf-8", errors="replace"),
    }
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(log, indent=2), encoding="utf-8")

    if shp_code != 0 or psql_proc.returncode != 0:
        raise RuntimeError(f"shp2pgsql import failed; see {log_path}")
    return log


SQL_TEMPLATES: Dict[str, Dict[str, str]] = {
    "Q3_MultiConstraint": {
        "AMA": """
            SELECT a.bbl
            FROM cad_ama a
            WHERE EXISTS (
                SELECT 1 FROM jsonb_array_elements(a.assess_tot_hist) h
                WHERE (h->>'start')::int <= {time}
                  AND COALESCE(h->>'end', '9999')::int >= {time}
                  AND (h->>'value')::numeric > {min_assess}
            )
            AND EXISTS (
                SELECT 1 FROM jsonb_array_elements(a.landuse_hist) h
                WHERE (h->>'start')::int <= {time}
                  AND COALESCE(h->>'end', '9999')::int >= {time}
                  AND h->>'value' = {landuse}
            )
            LIMIT 100
        """,
        "SVM": """
            SELECT bbl
            FROM cad_svm
            WHERE year = {time}
              AND assess_tot > {min_assess}
              AND landuse = {landuse}
            LIMIT 100
        """,
    },
    "Q4_SpatialAdjacencyAttribute": {
        "AMA": """
            WITH target AS (
                SELECT geom FROM parcel_geom_2020 WHERE bbl = {bbl}
            )
            SELECT a.bbl
            FROM target t
            JOIN parcel_geom_2020 g ON ST_Touches(g.geom, t.geom)
            JOIN cad_ama a ON a.bbl = g.bbl
            WHERE EXISTS (
                SELECT 1 FROM jsonb_array_elements(a.assess_tot_hist) h
                WHERE (h->>'start')::int <= {time}
                  AND COALESCE(h->>'end', '9999')::int >= {time}
                  AND (h->>'value')::numeric > {min_assess}
            )
            AND EXISTS (
                SELECT 1 FROM jsonb_array_elements(a.landuse_hist) h
                WHERE (h->>'start')::int <= {time}
                  AND COALESCE(h->>'end', '9999')::int >= {time}
                  AND h->>'value' = {landuse}
            )
            LIMIT 100
        """,
        "SVM": """
            WITH target AS (
                SELECT geom FROM parcel_geom_2020 WHERE bbl = {bbl}
            )
            SELECT s.bbl
            FROM target t
            JOIN parcel_geom_2020 g ON ST_Touches(g.geom, t.geom)
            JOIN cad_svm s ON s.bbl = g.bbl
            WHERE s.year = {time}
              AND s.assess_tot > {min_assess}
              AND s.landuse = {landuse}
            LIMIT 100
        """,
    },
    "Q5_SpatialNeighborHistory": {
        "AMA": """
            WITH target AS (
                SELECT geom FROM parcel_geom_2020 WHERE bbl = {bbl}
            ),
            neighbors AS (
                SELECT g.bbl
                FROM target t
                JOIN parcel_geom_2020 g ON ST_Touches(g.geom, t.geom)
            )
            SELECT a.bbl, h->>'value' AS assess_tot, (h->>'start')::int AS start_year
            FROM neighbors n
            JOIN cad_ama a ON a.bbl = n.bbl
            CROSS JOIN LATERAL jsonb_array_elements(a.assess_tot_hist) h
            WHERE (h->>'start')::int BETWEEN {start_year} AND {end_year}
            ORDER BY a.bbl, start_year
            LIMIT 500
        """,
        "SVM": """
            WITH target AS (
                SELECT geom FROM parcel_geom_2020 WHERE bbl = {bbl}
            ),
            neighbors AS (
                SELECT g.bbl
                FROM target t
                JOIN parcel_geom_2020 g ON ST_Touches(g.geom, t.geom)
            )
            SELECT s.bbl, s.assess_tot, s.year AS start_year
            FROM neighbors n
            JOIN cad_svm s ON s.bbl = n.bbl
            WHERE s.year BETWEEN {start_year} AND {end_year}
              AND s.assess_tot IS NOT NULL
            ORDER BY s.bbl, s.year
            LIMIT 500
        """,
    },
}


def _render_sql(template: str, params: Dict[str, Any]) -> str:
    literals = {key: _sql_literal(value) for key, value in params.items()}
    return template.format(**literals).strip()


def write_query_sql(sql_queries: Dict[str, Dict[str, str]], path: Path) -> None:
    lines = []
    for query_name, variants in sql_queries.items():
        for schema_name, sql in variants.items():
            lines.append(f"-- {query_name} / {schema_name}")
            lines.append(sql.rstrip(";") + ";")
            lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _p95(values: List[float]) -> float:
    sorted_values = sorted(values)
    return sorted_values[int(round(0.95 * (len(sorted_values) - 1)))]


def _measure_one(runner: PsqlRunner, sql: str, warmups: int, runs: int) -> Dict[str, Any]:
    for _ in range(warmups):
        runner.run_sql(sql, tuples_only=True, timeout=900)

    count_sql = f"SELECT count(*) FROM ({sql.rstrip(';')}) AS q"
    result_count = int(runner.query_scalar(count_sql, timeout=900))

    latencies: List[float] = []
    explain_samples: List[Any] = []
    for run_idx in range(runs):
        explain_sql = "EXPLAIN (ANALYZE, FORMAT JSON) " + sql.rstrip(";")
        explain = runner.query_json(explain_sql, timeout=900)
        execution_ms = float(explain[0]["Execution Time"])
        latencies.append(execution_ms)
        if run_idx < 3:
            explain_samples.append(explain)

    return {
        "result_count_first_run": result_count,
        "runs": runs,
        "median_ms": statistics.median(latencies),
        "p95_ms": _p95(latencies),
        "min_ms": min(latencies),
        "max_ms": max(latencies),
        "raw_ms": latencies,
        "explain_format": "EXPLAIN (ANALYZE, FORMAT JSON), server-side execution time",
        "explain_samples_first_3": explain_samples,
        "sql": sql,
    }


def measure_queries(runner: PsqlRunner, params: Dict[str, Any], warmups: int, runs: int) -> Dict[str, Any]:
    results: Dict[str, Any] = {}
    rendered: Dict[str, Dict[str, str]] = {}
    for query_name, variants in SQL_TEMPLATES.items():
        results[query_name] = {}
        rendered[query_name] = {}
        for schema_name, template in variants.items():
            sql = _render_sql(template, params)
            rendered[query_name][schema_name] = sql
            results[query_name][schema_name] = _measure_one(runner, sql, warmups, runs)
    write_query_sql(rendered, POSTGIS_SQL_ROOT / "query_definitions.sql")
    return results


def prepare_database(
    runner: PsqlRunner,
    shp2pgsql: Path,
    facts_csv: Path,
    shapefile: Path,
    skip_shapefile_import: bool,
) -> Dict[str, Any]:
    load_start = time.perf_counter()
    load_summary = write_load_files(facts_csv, POSTGIS_DATA_ROOT)
    prepare_sql = POSTGIS_SQL_ROOT / "prepare_postgis.sql"
    write_prepare_sql(load_summary, prepare_sql)

    shp_log: Optional[Dict[str, Any]] = None
    if not skip_shapefile_import:
        shp_log = run_shp2pgsql(
            shp2pgsql,
            runner,
            shapefile,
            POSTGIS_RESULTS_ROOT / "shp2pgsql_import_log.json",
        )

    prepare_log = runner.run_file(prepare_sql, timeout=1800)
    (POSTGIS_RESULTS_ROOT / "prepare_postgis.log").write_text(
        prepare_log + "\n", encoding="utf-8"
    )

    counts = runner.query_json(
        """
        SELECT json_build_object(
            'n_ama_rows', (SELECT count(*) FROM cad_ama),
            'n_svm_rows', (SELECT count(*) FROM cad_svm),
            'n_geom_rows', (SELECT count(*) FROM parcel_geom_2020),
            'raw_geom_rows', (SELECT count(*) FROM parcel_geom_raw_2020)
        )::text
        """,
        timeout=900,
    )
    load_summary.update(counts)
    load_summary["prepare_sql"] = str(prepare_sql.resolve())
    load_summary["load_elapsed_s"] = time.perf_counter() - load_start
    if shp_log is not None:
        load_summary["shp2pgsql_elapsed_s"] = shp_log["elapsed_s"]
        load_summary["shp2pgsql_log"] = str(
            (POSTGIS_RESULTS_ROOT / "shp2pgsql_import_log.json").relative_to(PROJECT_ROOT)
        )
    return load_summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=os.environ.get("POSTGIS_HOST", "localhost"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("POSTGIS_PORT", "5432")))
    parser.add_argument("--database", default=os.environ.get("POSTGIS_DB", "postgis"))
    parser.add_argument("--user", default=os.environ.get("POSTGIS_USER", "postgres"))
    parser.add_argument("--password", default=os.environ.get("POSTGIS_PASSWORD"))
    parser.add_argument("--dsn", default=None, help="Deprecated; retained for compatibility with earlier script versions.")
    parser.add_argument("--psql", type=Path, default=None)
    parser.add_argument("--shp2pgsql", type=Path, default=None)
    parser.add_argument(
        "--facts",
        type=Path,
        default=CADASTRAL_ROOT / "data" / "final_manhattan_facts_with_adjacency_2020.csv",
    )
    parser.add_argument(
        "--shapefile",
        type=Path,
        default=CADASTRAL_ROOT / "data" / "MapPLUTO_Data" / "2020" / "MapPLUTO.shp",
    )
    parser.add_argument(
        "--adjacency-summary",
        type=Path,
        default=CADASTRAL_ROOT / "results" / "adjacency_2020_summary.json",
    )
    parser.add_argument(
        "--adjacency-csv",
        type=Path,
        default=CADASTRAL_ROOT / "data" / "adjacency_2020_edges.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=POSTGIS_RESULTS_ROOT / "postgis_results.json",
    )
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--skip-prepare", action="store_true")
    parser.add_argument("--skip-shapefile-import", action="store_true")
    parser.add_argument("--no-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.password and not args.no_run:
        raise SystemExit("Set POSTGIS_PASSWORD or pass --password before running PostGIS.")
    output = args.output.resolve()
    payload: Dict[str, Any] = {
        "inputs": {
            "facts": _display_path(args.facts),
            "shapefile": _display_path(args.shapefile),
            "adjacency_summary": _display_path(args.adjacency_summary),
            "adjacency_csv": _display_path(args.adjacency_csv),
        },
        "connection": {
            "host": args.host,
            "port": args.port,
            "database": args.database,
            "user": args.user,
        },
        "schemas": ["AMA-like JSONB history columns", "SVM-like annual temporal snapshots"],
        "postgis_used_for": "2020 geometry table and ST_Touches spatial adjacency in Q4/Q5",
        "timing": "PostgreSQL server-side execution time from EXPLAIN ANALYZE JSON",
    }

    try:
        psql = _find_executable("psql.exe", args.psql)
        shp2pgsql = _find_executable("shp2pgsql.exe", args.shp2pgsql)
        payload["tools"] = {"psql": psql.name, "shp2pgsql": shp2pgsql.name}
        runner = PsqlRunner(psql, args.host, args.port, args.database, args.user, args.password)

        if not args.skip_prepare:
            load_summary = prepare_database(
                runner, shp2pgsql, args.facts.resolve(), args.shapefile.resolve(), args.skip_shapefile_import
            )
            for key in ("ama_csv", "svm_csv", "prepare_sql", "shp2pgsql_log"):
                if load_summary.get(key):
                    load_summary[key] = _display_path(Path(load_summary[key]))
            payload["load_summary"] = load_summary

        params = _load_target_metadata(args.adjacency_summary.resolve(), args.facts.resolve(), args.adjacency_csv.resolve())
        payload["query_params"] = params
        payload["sql_templates"] = SQL_TEMPLATES

        if not args.no_run:
            payload["query_results"] = measure_queries(runner, params, args.warmups, args.runs)
            payload["status"] = "completed"
        else:
            payload["status"] = "prepared_no_run"
    except Exception as exc:
        payload["status"] = "failed"
        payload["error"] = str(exc)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(json.dumps({"status": payload["status"], "error": payload["error"], "output": str(output)}, indent=2))
        raise

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"status": payload["status"], "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
