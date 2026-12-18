#!/usr/bin/env python3
"""Small evidence enhancements for the IJGIS postgis package.

Outputs:
- Neo4j Q3/Q4 PROFILE summaries and Q3/Q4/Q5 returned row counts.
- AMA history-array/property-bloat statistics from the enhanced cadastral fact table.
- Synthetic G2 storage trend extracted from the existing experiment results.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


PROJECT_ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT_ROOT = Path(__file__).resolve().parent
RESULTS_ROOT = EXPERIMENT_ROOT / "results"
CADASTRAL_ROOT = PROJECT_ROOT / "case_study" / "cadastral"
CADASTRAL_SCRIPTS = CADASTRAL_ROOT / "scripts"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(CADASTRAL_SCRIPTS))

from neo4j import GraphDatabase  # noqa: E402
from kgstore_benchmark import ETLRunner, prepare_isolated_db  # noqa: E402
from experiments.postgis.cadastral_neo4j.run import (  # noqa: E402
    load_facts_from_csv_stdlib,
)


def _display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return resolved.name


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_int(value: Any) -> Optional[int]:
    if value in (None, "", "None"):
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _safe_float(value: Any) -> Optional[float]:
    if value in (None, "", "None"):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _percentile(values: Iterable[float], q: float) -> Optional[float]:
    items = sorted(float(v) for v in values)
    if not items:
        return None
    if len(items) == 1:
        return items[0]
    idx = q * (len(items) - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return items[lo]
    return items[lo] + (items[hi] - items[lo]) * (idx - lo)


def _series_stats(values: Iterable[float]) -> Dict[str, Any]:
    items = [float(v) for v in values]
    if not items:
        return {"count": 0}
    return {
        "count": len(items),
        "min": min(items),
        "p50": statistics.median(items),
        "p95": _percentile(items, 0.95),
        "p99": _percentile(items, 0.99),
        "max": max(items),
        "mean": sum(items) / len(items),
    }


def load_neo4j_config(default_database: str) -> Dict[str, Any]:
    config_path = PROJECT_ROOT / "config" / "experiment_config.json"
    config: Dict[str, Any] = {}
    if config_path.exists():
        text = config_path.read_text(encoding="utf-8", errors="ignore")
        try:
            config = json.loads(text).get("neo4j", {})
        except json.JSONDecodeError:
            # Some earlier runs produced configs with path escaping issues. Pull only the
            # fields needed for this script.
            for key in ["uri", "user", "password", "database", "db_parent"]:
                match = re.search(rf'"{key}"\s*:\s*"([^"]*)"', text)
                if match:
                    config[key] = match.group(1)
    return {
        "uri": config.get("uri", "bolt://localhost:7687"),
        "user": config.get("user", "neo4j"),
        "password": os.environ.get("NEO4J_PASSWORD") or config.get("password"),
        "database": default_database or config.get("database", "postgis-db"),
    }


def _plain_record(record: Any) -> Dict[str, Any]:
    plain: Dict[str, Any] = {}
    for key in record.keys():
        value = record[key]
        if isinstance(value, (str, int, float, bool)) or value is None:
            plain[key] = value
        else:
            plain[key] = str(value)
    return plain


def _distinct_counts(query_name: str, records: List[Dict[str, Any]]) -> Dict[str, Any]:
    serialized = {json.dumps(record, sort_keys=True, ensure_ascii=False) for record in records}
    counts: Dict[str, Any] = {
        "distinct_record_count": len(serialized),
    }
    if query_name == "Query4_AdjacencyAttributeFilter2020":
        adjacent = {record.get("adjacent_bbl") for record in records if record.get("adjacent_bbl") is not None}
        counts["distinct_adjacent_bbl_count"] = len(adjacent)
        counts["summary_count"] = len(adjacent)
        counts["summary_count_semantics"] = "distinct adjacent parcels returned by Q4"
    elif query_name == "Query5_AdjacentParcelHistory2011_2020":
        counts["summary_count"] = len(serialized)
        counts["summary_count_semantics"] = "distinct adjacent parcel history rows returned by Q5"
    else:
        counts["summary_count"] = len(serialized)
        counts["summary_count_semantics"] = "distinct result rows"
    return counts


def _node_get(node: Any, key: str, default: Any = None) -> Any:
    if isinstance(node, dict):
        return node.get(key, default)
    return getattr(node, key, default)


def _args_get(args: Dict[str, Any], *names: str) -> Optional[float]:
    normalized = {str(k).lower().replace(" ", "").replace("_", ""): v for k, v in args.items()}
    for name in names:
        key = name.lower().replace(" ", "").replace("_", "")
        value = normalized.get(key)
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            numeric = _safe_float(value.replace(",", ""))
            if numeric is not None:
                return numeric
    return None


def summarize_profile_tree(root: Any) -> Dict[str, Any]:
    operators: List[Dict[str, Any]] = []

    def visit(node: Any, depth: int = 0) -> None:
        if node is None:
            return
        args = _node_get(node, "args", None) or _node_get(node, "arguments", None) or {}
        if not isinstance(args, dict):
            args = {}
        operator = (
            _node_get(node, "operatorType", None)
            or _node_get(node, "operator_type", None)
            or _node_get(node, "operator", None)
            or "UNKNOWN"
        )
        row = _args_get(args, "Rows", "rows")
        db_hits = _args_get(args, "DbHits", "dbHits", "db_hits")
        page_hits = _args_get(args, "PageCacheHits", "page_cache_hits")
        page_misses = _args_get(args, "PageCacheMisses", "page_cache_misses")
        identifiers = _node_get(node, "identifiers", []) or []
        operators.append(
            {
                "depth": depth,
                "operator": str(operator),
                "rows": row,
                "db_hits": db_hits,
                "page_cache_hits": page_hits,
                "page_cache_misses": page_misses,
                "identifiers": list(identifiers) if isinstance(identifiers, (list, tuple)) else str(identifiers),
            }
        )
        for child in _node_get(node, "children", []) or []:
            visit(child, depth + 1)

    visit(root)
    op_counts = Counter(op["operator"] for op in operators)
    by_db_hits = sorted(
        (op for op in operators if op.get("db_hits") is not None),
        key=lambda op: float(op["db_hits"]),
        reverse=True,
    )
    by_rows = sorted(
        (op for op in operators if op.get("rows") is not None),
        key=lambda op: float(op["rows"]),
        reverse=True,
    )
    return {
        "root_operator": operators[0]["operator"] if operators else None,
        "operator_count": len(operators),
        "operator_type_counts": dict(sorted(op_counts.items())),
        "total_db_hits": sum(float(op["db_hits"] or 0) for op in operators),
        "total_profile_rows": sum(float(op["rows"] or 0) for op in operators),
        "top_db_hit_operators": by_db_hits[:8],
        "top_row_operators": by_rows[:8],
        "operator_tree": operators,
    }


def run_query_counts_and_profiles(
    model: str,
    queries: Dict[str, Any],
    uri: str,
    user: str,
    password: str,
    database: str,
) -> Dict[str, Any]:
    selected_queries = [
        "Query3_SpatioTemporalJointQuery",
        "Query4_AdjacencyAttributeFilter2020",
        "Query5_AdjacentParcelHistory2011_2020",
    ]
    profiled_queries = {
        "Query3_SpatioTemporalJointQuery",
        "Query4_AdjacencyAttributeFilter2020",
    }
    driver = GraphDatabase.driver(uri, auth=(user, password))
    output: Dict[str, Any] = {}
    try:
        with driver.session(database=database) as session:
            for query_name in selected_queries:
                query_def = queries[query_name]
                cypher = query_def["cypher"][model]
                params = query_def.get("params", {})
                count_start = time.perf_counter()
                result = session.run(cypher, params)
                records = list(result)
                summary = result.consume()
                plain_records = [_plain_record(record) for record in records]
                count_elapsed = (time.perf_counter() - count_start) * 1000
                item: Dict[str, Any] = {
                    "returned_count": len(records),
                    **_distinct_counts(query_name, plain_records),
                    "count_elapsed_ms": count_elapsed,
                    "result_available_after_ms": getattr(summary, "result_available_after", None),
                    "result_consumed_after_ms": getattr(summary, "result_consumed_after", None),
                    "sample_records": plain_records[:5],
                }
                if query_name in profiled_queries:
                    profile_start = time.perf_counter()
                    prof_result = session.run("PROFILE\n" + cypher, params)
                    prof_records = list(prof_result)
                    prof_summary = prof_result.consume()
                    item["profile_elapsed_ms"] = (time.perf_counter() - profile_start) * 1000
                    item["profile_returned_count"] = len(prof_records)
                    item["profile_plan_summary"] = summarize_profile_tree(prof_summary.profile)
                output[query_name] = item
    finally:
        driver.close()
    return output


def run_neo4j_enhancements(args: argparse.Namespace) -> Dict[str, Any]:
    metadata_path = (
        PROJECT_ROOT
        / "experiments"
        / "postgis"
        / "cadastral_neo4j"
        / "results"
        / "run_metadata.json"
    )
    metadata = _load_json(metadata_path) if metadata_path.exists() else {}
    default_database = (metadata.get("neo4j") or {}).get("database", "postgis-db")
    neo4j_cfg = load_neo4j_config(default_database)
    neo4j_cfg["database"] = args.database or default_database
    neo4j_cfg["uri"] = args.uri or neo4j_cfg["uri"]
    neo4j_cfg["user"] = args.user or neo4j_cfg["user"]
    neo4j_cfg["password"] = args.password or neo4j_cfg["password"]

    facts_path = Path(
        metadata.get("input")
        or CADASTRAL_ROOT / "data" / "final_manhattan_facts_with_adjacency_2020.csv"
    )
    queries_path = Path(
        metadata.get("resolved_queries")
        or PROJECT_ROOT
        / "experiments"
        / "postgis"
        / "cadastral_neo4j"
        / "resolved_queries.json"
    )
    if not facts_path.is_absolute():
        facts_path = PROJECT_ROOT / facts_path
    if not queries_path.is_absolute():
        queries_path = PROJECT_ROOT / queries_path
    queries = _load_json(queries_path)
    labels = ["Parcel"]

    results: Dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "scope": "Neo4j Q3/Q4 PROFILE summaries and Q3/Q4/Q5 returned row counts",
        "database": neo4j_cfg["database"],
        "queries_file": _display_path(queries_path),
        "facts_file": _display_path(facts_path),
        "models": {},
    }

    for model in args.models:
        print(f"\n[Neo4j enhancement] Loading facts for Model {model}...")
        facts = load_facts_from_csv_stdlib(facts_path, model=model)
        print(f"[Neo4j enhancement] Rebuilding {neo4j_cfg['database']} for Model {model}...")
        prepare_isolated_db(neo4j_cfg["uri"], neo4j_cfg["user"], neo4j_cfg["password"], neo4j_cfg["database"])
        runner = ETLRunner(
            neo4j_cfg["uri"],
            neo4j_cfg["user"],
            neo4j_cfg["password"],
            database=neo4j_cfg["database"],
        )
        try:
            runner.clear_database_and_setup_indices(labels)
            start = time.perf_counter()
            getattr(runner, f"run_etl_model_{model.lower()}")(facts, [])
            ingest_elapsed = time.perf_counter() - start
            with runner.driver.session(database=neo4j_cfg["database"]) as session:
                n_nodes = session.run("MATCH (n) RETURN count(n) AS count").single()["count"]
                n_edges = session.run("MATCH ()-[r]->() RETURN count(r) AS count").single()["count"]
            print(f"[Neo4j enhancement] Model {model}: nodes={n_nodes:,}, edges={n_edges:,}")
        finally:
            runner.close()

        query_results = run_query_counts_and_profiles(
            model,
            queries,
            neo4j_cfg["uri"],
            neo4j_cfg["user"],
            neo4j_cfg["password"],
            neo4j_cfg["database"],
        )
        results["models"][model] = {
            "ingest_elapsed_s": ingest_elapsed,
            "n_nodes": n_nodes,
            "n_edges": n_edges,
            "query_results": query_results,
        }

    args.neo4j_output.parent.mkdir(parents=True, exist_ok=True)
    args.neo4j_output.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return results


def compute_ama_property_bloat(facts_path: Path, synthetic_results_path: Path) -> Dict[str, Any]:
    entity_history_items: Counter[str] = Counter()
    entity_history_bytes: Counter[str] = Counter()
    attr_history_items: Counter[str] = Counter()
    attr_history_bytes: Counter[str] = Counter()
    entity_attr_items: Counter[tuple[str, str]] = Counter()
    entity_attr_bytes: Counter[tuple[str, str]] = Counter()
    relation_outdegree: Counter[str] = Counter()
    relation_type_counts: Counter[str] = Counter()
    attr_fact_count = 0
    rel_fact_count = 0
    entities: set[str] = set()

    with facts_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            entity = str(row["EntityID"])
            attr = str(row["Attribute"])
            entities.add(entity)
            if str(row["Type"]) == "0":
                attr_fact_count += 1
                end = _safe_int(row.get("End"))
                if end == 9999:
                    end = None
                item = {
                    "start": _safe_int(row.get("Start")),
                    "end": end,
                    "value": row.get("Value"),
                }
                payload = json.dumps(item)
                payload_bytes = len(payload.encode("utf-8"))
                entity_history_items[entity] += 1
                entity_history_bytes[entity] += payload_bytes
                attr_history_items[attr] += 1
                attr_history_bytes[attr] += payload_bytes
                entity_attr_items[(entity, attr)] += 1
                entity_attr_bytes[(entity, attr)] += payload_bytes
            else:
                rel_fact_count += 1
                relation_outdegree[entity] += 1
                relation_type_counts[attr] += 1

    entity_attr_rows = [
        {
            "entity": entity,
            "attribute": attr,
            "history_items": count,
            "json_bytes": entity_attr_bytes[(entity, attr)],
        }
        for (entity, attr), count in entity_attr_items.items()
    ]
    top_entity_attr_items = sorted(entity_attr_rows, key=lambda row: row["history_items"], reverse=True)[:10]
    top_entity_attr_bytes = sorted(entity_attr_rows, key=lambda row: row["json_bytes"], reverse=True)[:10]

    synthetic_g2: List[Dict[str, Any]] = []
    if synthetic_results_path.exists():
        synthetic_data = _load_json(synthetic_results_path)
        for item in synthetic_data:
            config = str(item.get("config", ""))
            if not config.startswith("G2_Vol_Attr"):
                continue
            params = item.get("params") or {}
            results = item.get("results") or {}
            row = {
                "config": config,
                "v_attribute": params.get("v_attribute"),
                "n_entities": params.get("n_entities"),
                "n_dynamic_props": params.get("n_dynamic_props"),
                "n_facts": item.get("n_facts"),
                "store_mb_A": (results.get("A") or {}).get("store_mb") or (results.get("A") or {}).get("cost_store_mb"),
                "store_mb_B": (results.get("B") or {}).get("store_mb") or (results.get("B") or {}).get("cost_store_mb"),
                "store_mb_C": (results.get("C") or {}).get("store_mb") or (results.get("C") or {}).get("cost_store_mb"),
            }
            if row["store_mb_A"] and row["store_mb_B"]:
                row["B_over_A_store_ratio"] = row["store_mb_B"] / row["store_mb_A"]
            if row["store_mb_A"] and row["n_facts"]:
                row["A_store_bytes_per_fact"] = row["store_mb_A"] * 1024 * 1024 / row["n_facts"]
            synthetic_g2.append(row)
        synthetic_g2.sort(key=lambda row: float(row.get("v_attribute") or 0))

    output = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "facts_file": _display_path(facts_path),
        "scope": "AMA serialized history-array/property-bloat statistics",
        "cadastral_enhanced": {
            "n_entities": len(entities),
            "attribute_fact_count": attr_fact_count,
            "relationship_fact_count": rel_fact_count,
            "relationship_type_counts": dict(sorted(relation_type_counts.items())),
            "total_history_json_bytes": int(sum(entity_history_bytes.values())),
            "total_history_json_mb": sum(entity_history_bytes.values()) / (1024 * 1024),
            "history_items_per_entity": _series_stats(entity_history_items.values()),
            "history_json_bytes_per_entity": _series_stats(entity_history_bytes.values()),
            "history_items_per_entity_attribute": _series_stats(entity_attr_items.values()),
            "history_json_bytes_per_entity_attribute": _series_stats(entity_attr_bytes.values()),
            "relation_outdegree_facts_per_entity": _series_stats(relation_outdegree.values()),
            "top_entity_attribute_by_items": top_entity_attr_items,
            "top_entity_attribute_by_json_bytes": top_entity_attr_bytes,
            "top_attributes_by_items": [
                {
                    "attribute": attr,
                    "history_items": count,
                    "json_bytes": attr_history_bytes[attr],
                }
                for attr, count in attr_history_items.most_common(20)
            ],
        },
        "synthetic_g2_storage_trend": synthetic_g2,
    }
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=["A", "B", "C"], default=["A", "B", "C"])
    parser.add_argument("--skip-neo4j", action="store_true")
    parser.add_argument("--uri", default=None)
    parser.add_argument("--user", default=None)
    parser.add_argument("--password", default=None)
    parser.add_argument("--database", default=None)
    parser.add_argument(
        "--neo4j-output",
        type=Path,
        default=RESULTS_ROOT / "neo4j_query_profiles.json",
    )
    parser.add_argument(
        "--bloat-output",
        type=Path,
        default=RESULTS_ROOT / "ama_property_history_stats.json",
    )
    parser.add_argument(
        "--facts",
        type=Path,
        default=CADASTRAL_ROOT / "data" / "final_manhattan_facts_with_adjacency_2020.csv",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    neo4j_data: Optional[Dict[str, Any]] = None
    if not args.skip_neo4j:
        neo4j_data = run_neo4j_enhancements(args)

    bloat_data = compute_ama_property_bloat(
        args.facts,
        PROJECT_ROOT
        / "experiments"
        / "baseline"
        / "results"
        / "synthetic_g1_g4_results.json",
    )
    args.bloat_output.write_text(json.dumps(bloat_data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "neo4j_profiles_counts": None
                if args.skip_neo4j
                else _display_path(args.neo4j_output),
                "ama_property_bloat_stats": _display_path(args.bloat_output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
