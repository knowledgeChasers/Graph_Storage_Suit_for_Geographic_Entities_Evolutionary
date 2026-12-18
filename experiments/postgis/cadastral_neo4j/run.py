#!/usr/bin/env python3
"""Run the cadastral Neo4j postgis experiment on the enhanced fact table."""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


PROJECT_ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT_ROOT = Path(__file__).resolve().parent
CADASTRAL_ROOT = PROJECT_ROOT / "case_study" / "cadastral"
CADASTRAL_SCRIPTS = CADASTRAL_ROOT / "scripts"
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(CADASTRAL_SCRIPTS))

from kgstore_benchmark import Fact  # noqa: E402
from run_experiment import run_experiment_for_model  # noqa: E402


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_config(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return _load_json(path)
    except json.JSONDecodeError as exc:
        print(f"Warning: cannot parse {path}: {exc}. Falling back to command-line defaults.")
        return {}


def load_facts_from_csv_stdlib(csv_path: Path, model: str = "A") -> List[Fact]:
    """Load facts without pandas so the postgis runner works in minimal Python environments."""
    facts: List[Fact] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            raw_end = row.get("End")
            if raw_end in (None, "", "None"):
                end_val = None
            else:
                try:
                    end_num = int(float(raw_end))
                    end_val = None if end_num == 9999 else end_num
                except ValueError:
                    end_val = None
            facts.append(
                Fact(
                    entity_id=str(row["EntityID"]),
                    entity_label=str(row["Label"]),
                    attribute=str(row["Attribute"]),
                    value=str(row["Value"]),
                    value_type=int(row["Type"]),
                    start=int(float(row["Start"])),
                    end=end_val,
                )
            )

    if model.upper() in {"A", "B"}:
        facts.sort(key=lambda fact: (fact.entity_id, fact.start, fact.attribute))
    elif model.upper() == "C":
        facts.sort(key=lambda fact: (fact.entity_id, fact.attribute, fact.start, str(fact.value)))
    return facts


def _choose_target(summary_path: Path, explicit_bbl: Optional[str]) -> str:
    if explicit_bbl:
        return explicit_bbl
    summary = _load_json(summary_path)
    top = summary.get("top_degree_parcels") or []
    if not top:
        raise ValueError(f"No top-degree parcel found in adjacency summary: {summary_path}")
    return str(top[0]["bbl"])


def _load_adjacency_neighbors(adjacency_csv: Path, bbl: str) -> List[str]:
    neighbors: List[str] = []
    with adjacency_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            source = str(row["source"])
            target = str(row["target"])
            if source == bbl:
                neighbors.append(target)
            elif target == bbl:
                neighbors.append(source)
    return sorted(set(neighbors))


def _valid_at(row: Dict[str, str], time_value: int) -> bool:
    start = int(float(row["Start"]))
    raw_end = row.get("End")
    if raw_end in (None, "", "None"):
        return start <= time_value
    end = int(float(raw_end))
    return start <= time_value and (end == 9999 or end >= time_value)


def _infer_neighbor_filters(facts_csv: Path, neighbors: Iterable[str], time_value: int) -> Dict[str, Any]:
    neighbor_set = set(neighbors)
    landuses: List[str] = []
    assess_values: List[float] = []

    with facts_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if str(row["EntityID"]) not in neighbor_set or row["Type"] != "0":
                continue
            if not _valid_at(row, time_value):
                continue
            attr = row["Attribute"]
            if attr == "LandUse":
                landuses.append(str(row["Value"]))
            elif attr == "AssessTot":
                try:
                    assess_values.append(float(row["Value"]))
                except ValueError:
                    pass

    if landuses:
        landuse = max(set(landuses), key=landuses.count)
    else:
        landuse = "4"

    # Keep this permissive so Q4 returns rows for latency and result-count checks.
    min_assess = 0
    if assess_values:
        min_assess = max(0, int(min(assess_values) - 1))

    return {
        "landuse": landuse,
        "min_assess": min_assess,
        "neighbor_count": len(neighbor_set),
        "neighbor_landuse_values": sorted(set(landuses)),
        "neighbor_assess_min": min(assess_values) if assess_values else None,
        "neighbor_assess_median": statistics.median(assess_values) if assess_values else None,
        "neighbor_assess_max": max(assess_values) if assess_values else None,
    }


def _resolve_queries(
    query_template: Path,
    output_path: Path,
    target_bbl: str,
    inferred_filters: Dict[str, Any],
) -> Dict[str, Any]:
    queries = _load_json(query_template)
    for query in queries.values():
        params = query.get("params", {})
        for key, value in list(params.items()):
            if value == "AUTO_ADJACENCY_TARGET":
                params[key] = target_bbl

    if "Query4_AdjacencyAttributeFilter2020" in queries:
        params = queries["Query4_AdjacencyAttributeFilter2020"].setdefault("params", {})
        params["landuse"] = inferred_filters["landuse"]
        params["min_assess"] = inferred_filters["min_assess"]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(queries, indent=2), encoding="utf-8")
    return queries


def parse_args() -> argparse.Namespace:
    config = _load_config(PROJECT_ROOT / "config" / "experiment_config.json")
    neo4j_config = config.get("neo4j", {})

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=CADASTRAL_ROOT / "data" / "final_manhattan_facts_with_adjacency_2020.csv",
    )
    parser.add_argument(
        "--query-template",
        type=Path,
        default=EXPERIMENT_ROOT / "queries.json",
    )
    parser.add_argument(
        "--resolved-queries",
        type=Path,
        default=EXPERIMENT_ROOT / "resolved_queries.json",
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
    parser.add_argument("--bbl", default=None, help="Override the automatically selected adjacency target.")
    parser.add_argument("--models", nargs="+", choices=["A", "B", "C"], default=["A", "B", "C"])
    parser.add_argument("--uri", default=neo4j_config.get("uri", "bolt://localhost:7687"))
    parser.add_argument("--user", default=neo4j_config.get("user", "neo4j"))
    parser.add_argument(
        "--password",
        default=os.environ.get("NEO4J_PASSWORD") or neo4j_config.get("password", ""),
    )
    parser.add_argument("--database", default=neo4j_config.get("database", "neo4j"))
    parser.add_argument("--db-parent", default=neo4j_config.get("db_parent"))
    parser.add_argument(
        "--output",
        type=Path,
        default=EXPERIMENT_ROOT / "results" / "neo4j_cadastral_results.json",
    )
    parser.add_argument(
        "--run-metadata",
        type=Path,
        default=EXPERIMENT_ROOT / "results" / "run_metadata.json",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.password in {None, "", "change-me"}:
        raise SystemExit("Set NEO4J_PASSWORD or pass --password before running this experiment.")
    if not args.input.exists():
        raise FileNotFoundError(
            f"Enhanced fact table not found: {args.input}. Run "
            "experiments/postgis/cadastral_neo4j/generate_adjacency.py first."
        )
    if not args.adjacency_summary.exists():
        raise FileNotFoundError(
            f"Adjacency summary not found: {args.adjacency_summary}. Run "
            "experiments/postgis/cadastral_neo4j/generate_adjacency.py first."
        )

    target_bbl = _choose_target(args.adjacency_summary, args.bbl)
    neighbors = _load_adjacency_neighbors(args.adjacency_csv, target_bbl)
    inferred = _infer_neighbor_filters(args.input, neighbors, time_value=2020)
    _resolve_queries(args.query_template, args.resolved_queries, target_bbl, inferred)

    metadata = {
        "input": str(args.input.resolve().relative_to(PROJECT_ROOT)),
        "query_template": str(args.query_template.resolve().relative_to(PROJECT_ROOT)),
        "resolved_queries": str(args.resolved_queries.resolve().relative_to(PROJECT_ROOT)),
        "adjacency_summary": str(args.adjacency_summary.resolve().relative_to(PROJECT_ROOT)),
        "target_bbl": target_bbl,
        "inferred_filters": inferred,
        "models": args.models,
        "neo4j": {
            "uri": args.uri,
            "database": args.database,
            "isolated_store_path_configured": bool(args.db_parent),
        },
    }
    args.run_metadata.parent.mkdir(parents=True, exist_ok=True)
    args.run_metadata.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    results: Dict[str, Any] = {}
    static_attributes: List[str] = []
    for model in args.models:
        try:
            print(f"\nLoading enhanced data for Model {model}...")
            facts = load_facts_from_csv_stdlib(args.input, model=model)
            print(f"  Loaded {len(facts):,} facts")
            results[model] = run_experiment_for_model(
                model=model,
                facts=facts,
                static_attributes=static_attributes,
                uri=args.uri,
                user=args.user,
                password=args.password,
                database=args.database,
                db_parent=args.db_parent,
                queries_file=args.resolved_queries,
            )
        except Exception as exc:
            import traceback

            traceback.print_exc()
            results[model] = {"error": str(exc)}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nRevision Neo4j experiment results saved to {args.output}")


if __name__ == "__main__":
    main()
