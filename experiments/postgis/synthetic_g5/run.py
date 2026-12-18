#!/usr/bin/env python3
"""Run the G5 synthetic spatial-topology postgis experiment.

The experiment adds a controlled graph-native spatial workload to the original
synthetic benchmark. Entities are placed on a regular grid, ADJACENT_TO facts
are generated from topology templates, and the same fact stream is loaded into
AMA/SVM/PAM using the existing ETL implementation.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT_ROOT = Path(__file__).resolve().parent
RESULTS_ROOT = EXPERIMENT_ROOT / "results"
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from neo4j import GraphDatabase  # noqa: E402
from kgstore_benchmark import (  # noqa: E402
    ETLRunner,
    Fact,
    get_db_size,
    prepare_isolated_db,
    start_database,
    stop_database,
)


QUERY_TEMPLATE = EXPERIMENT_ROOT / "queries.json"
TIME_START = 19900101
TIME_END = 20200101
YEARS = tuple(range(1990, 2021))
STATIC_ATTRS = {"name", "location"}


def _year_start(year: int) -> int:
    return year * 10000 + 101


def _year_end(year: int) -> int:
    return year * 10000 + 1231


def _valid_at(fact: Fact, time_value: int) -> bool:
    return fact.start <= time_value and (fact.end is None or fact.end >= time_value)


def _city_id(idx: int) -> str:
    return f"City_{idx}"


def _topology_offsets(topology: str) -> List[Tuple[int, int]]:
    if topology == "degree2":
        return [(0, 1)]
    if topology == "degree4":
        return [(0, 1), (1, 0)]
    if topology == "degree8":
        return [(0, 1), (1, 0), (1, 1), (1, -1)]
    raise ValueError(f"Unsupported topology: {topology}")


def _grid_pairs(side: int, topology: str) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    offsets = _topology_offsets(topology)
    for row in range(side):
        for col in range(side):
            source = row * side + col
            for drow, dcol in offsets:
                nrow = row + drow
                ncol = col + dcol
                if 0 <= nrow < side and 0 <= ncol < side:
                    target = nrow * side + ncol
                    a, b = sorted((_city_id(source), _city_id(target)))
                    if a != b:
                        pairs.append((a, b))
    return sorted(set(pairs))


def _initial_population(idx: int, side: int, rng: random.Random) -> int:
    row = idx // side
    col = idx % side
    gradient = row * 120 + col * 80
    return int(50_000 + gradient + rng.randint(0, 25_000))


def _next_population(current: int, rng: random.Random) -> int:
    return max(1_000, int(current * (1 + rng.uniform(-0.03, 0.08))))


def _next_landuse(current: str, rng: random.Random) -> str:
    values = ["1", "2", "3", "4", "5"]
    candidates = [value for value in values if value != current]
    return rng.choice(candidates)


def _emit_history(
    entity_id: str,
    attr: str,
    initial_value: Any,
    change_prob: float,
    rng: random.Random,
    next_value_fn,
) -> List[Fact]:
    facts: List[Fact] = []
    value = initial_value
    start = _year_start(YEARS[0])
    for year in YEARS[1:]:
        if rng.random() < change_prob:
            facts.append(
                Fact(
                    entity_id=entity_id,
                    entity_label="City",
                    attribute=attr,
                    value=value,
                    value_type=0,
                    start=start,
                    end=_year_end(year - 1),
                )
            )
            value = next_value_fn(value, rng)
            start = _year_start(year)

    facts.append(
        Fact(
            entity_id=entity_id,
            entity_label="City",
            attribute=attr,
            value=value,
            value_type=0,
            start=start,
            end=None,
        )
    )
    return facts


def build_spatial_facts(side: int, topology: str, change_prob: float, seed: int) -> Tuple[List[Fact], Dict[str, Any]]:
    rng = random.Random(seed)
    n_entities = side * side
    facts: List[Fact] = []

    for idx in range(n_entities):
        entity_id = _city_id(idx)
        row = idx // side
        col = idx % side
        facts.append(
            Fact(
                entity_id=entity_id,
                entity_label="City",
                attribute="name",
                value=entity_id,
                value_type=0,
                start=TIME_START,
                end=None,
            )
        )
        facts.append(
            Fact(
                entity_id=entity_id,
                entity_label="City",
                attribute="location",
                value=f"POINT({col} {row})",
                value_type=0,
                start=TIME_START,
                end=None,
            )
        )

        initial_population = _initial_population(idx, side, rng)
        initial_landuse = str(1 + ((row // 10 + col // 10 + idx) % 5))
        facts.extend(
            _emit_history(entity_id, "population", initial_population, change_prob, rng, _next_population)
        )
        facts.extend(_emit_history(entity_id, "landuse", initial_landuse, change_prob, rng, _next_landuse))

    pairs = _grid_pairs(side, topology)
    for source, target in pairs:
        facts.append(
            Fact(source, "City", "ADJACENT_TO", target, 1, TIME_END, None)
        )
        facts.append(
            Fact(target, "City", "ADJACENT_TO", source, 1, TIME_END, None)
        )

    metadata = {
        "side": side,
        "n_entities": n_entities,
        "topology": topology,
        "change_prob": change_prob,
        "seed": seed,
        "n_undirected_adjacency_pairs": len(pairs),
        "n_directed_adjacency_facts": len(pairs) * 2,
        "n_facts": len(facts),
    }
    return facts, metadata


def sort_facts_for_model(facts: Sequence[Fact], model: str) -> List[Fact]:
    if model.upper() in {"A", "B"}:
        return sorted(facts, key=lambda fact: (fact.entity_id, fact.start, fact.attribute, str(fact.value)))
    return sorted(facts, key=lambda fact: (fact.entity_id, fact.attribute, fact.start, str(fact.value)))


def current_value(facts: Sequence[Fact], entity_id: str, attr: str, time_value: int) -> Optional[Any]:
    values = [
        fact
        for fact in facts
        if fact.entity_id == entity_id and fact.attribute == attr and fact.value_type == 0 and _valid_at(fact, time_value)
    ]
    if not values:
        return None
    return max(values, key=lambda fact: fact.start).value


def target_and_filters(facts: Sequence[Fact], side: int, topology: str) -> Dict[str, Any]:
    center = (side // 2) * side + (side // 2)
    target = _city_id(center)
    neighbors: List[str] = []
    for source, target_id in _grid_pairs(side, topology):
        if source == target:
            neighbors.append(target_id)
        elif target_id == target:
            neighbors.append(source)
    neighbors = sorted(set(neighbors))

    populations: List[float] = []
    landuses: List[str] = []
    for neighbor in neighbors:
        pop = current_value(facts, neighbor, "population", TIME_END)
        landuse = current_value(facts, neighbor, "landuse", TIME_END)
        if pop is not None:
            populations.append(float(pop))
        if landuse is not None:
            landuses.append(str(landuse))

    chosen_landuse = Counter(landuses).most_common(1)[0][0] if landuses else "1"
    min_population = max(0, int(min(populations) - 1)) if populations else 0
    return {
        "target_entity": target,
        "neighbor_count": len(neighbors),
        "neighbors": neighbors,
        "landuse": chosen_landuse,
        "minPopulation": min_population,
        "neighbor_population_min": min(populations) if populations else None,
        "neighbor_population_median": statistics.median(populations) if populations else None,
        "neighbor_population_max": max(populations) if populations else None,
        "neighbor_landuse_values": sorted(set(landuses)),
    }


def resolve_queries(template_path: Path, output_path: Path, filters: Dict[str, Any]) -> Dict[str, Any]:
    queries = json.loads(template_path.read_text(encoding="utf-8"))
    for spec in queries.values():
        params = spec.setdefault("params", {})
        for key, value in list(params.items()):
            if value == "AUTO_G5_TARGET":
                params[key] = filters["target_entity"]
            elif value == "AUTO_G5_LANDUSE":
                params[key] = filters["landuse"]
        if "minPopulation" in params:
            params["minPopulation"] = filters["minPopulation"]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(queries, indent=2), encoding="utf-8")
    return queries


def measure_db_size(db_parent: Optional[str], database: str) -> Optional[float]:
    if not db_parent:
        return None
    return get_db_size(os.path.join(db_parent, database))


def graph_stats(runner: ETLRunner) -> Dict[str, int]:
    with runner.driver.session(database=runner.database) as session:
        n_nodes = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
        n_edges = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
    return {"n_nodes": int(n_nodes), "n_edges": int(n_edges)}


def run_queries(
    uri: str,
    user: str,
    password: str,
    database: str,
    queries: Dict[str, Any],
    model: str,
    warmups: int,
    runs: int,
) -> Dict[str, Any]:
    driver = GraphDatabase.driver(uri, auth=(user, password))
    results: Dict[str, Any] = {}
    try:
        with driver.session(database=database) as session:
            for query_name, query_def in queries.items():
                cypher = query_def["cypher"][model]
                params = query_def.get("params", {})

                for _ in range(warmups):
                    session.run(cypher, params).consume()

                first_rows = list(session.run(cypher, params))
                latencies: List[float] = []
                for _ in range(runs):
                    start = time.perf_counter()
                    session.run(cypher, params).consume()
                    latencies.append((time.perf_counter() - start) * 1000)
                sorted_latencies = sorted(latencies)
                results[query_name] = {
                    "result_count_first_run": len(first_rows),
                    "runs": runs,
                    "median_ms": statistics.median(latencies),
                    "p95_ms": sorted_latencies[int(round(0.95 * (len(sorted_latencies) - 1)))],
                    "min_ms": min(latencies),
                    "max_ms": max(latencies),
                    "raw_ms": latencies,
                }
    finally:
        driver.close()
    return results


def run_one_model(
    facts: Sequence[Fact],
    model: str,
    queries: Dict[str, Any],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    model_facts = sort_facts_for_model(facts, model)
    prepare_isolated_db(args.uri, args.user, args.password, args.database)
    origin_size = measure_db_size(args.db_parent, args.database)

    runner = ETLRunner(args.uri, args.user, args.password, batch_size=args.batch_size, database=args.database)
    try:
        runner.clear_database_and_setup_indices(["City"])
        start = time.perf_counter()
        method = getattr(runner, f"run_etl_model_{model.lower()}")
        ingest = method(model_facts, STATIC_ATTRS)
        elapsed = time.perf_counter() - start
        stats = graph_stats(runner)
        query_results = run_queries(
            args.uri,
            args.user,
            args.password,
            args.database,
            queries,
            model,
            args.warmups,
            args.runs,
        )
    finally:
        runner.close()

    time.sleep(2)
    stop_database(args.uri, args.user, args.password, args.database)
    time.sleep(1)
    final_size = measure_db_size(args.db_parent, args.database)
    store_mb = None
    if origin_size is not None and final_size is not None:
        store_mb = final_size - origin_size
    start_database(args.uri, args.user, args.password, args.database)

    return {
        "model": model,
        "ingest_time_s": elapsed,
        "etl_reported_time_s": ingest,
        "store_mb": store_mb,
        "n_nodes": stats["n_nodes"],
        "n_edges": stats["n_edges"],
        "query_results": query_results,
    }


def default_configs(side: int, change_prob: float, seed: int) -> List[Dict[str, Any]]:
    return [
        {"name": "G5_SpatialTopology_degree2", "side": side, "topology": "degree2", "change_prob": change_prob, "seed": seed},
        {"name": "G5_SpatialTopology_degree4", "side": side, "topology": "degree4", "change_prob": change_prob, "seed": seed},
        {"name": "G5_SpatialTopology_degree8", "side": side, "topology": "degree8", "change_prob": change_prob, "seed": seed},
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uri", default="bolt://localhost:7687")
    parser.add_argument("--user", default="neo4j")
    parser.add_argument("--password", default=os.environ.get("NEO4J_PASSWORD"))
    parser.add_argument("--database", default="synthetic-spatial-db")
    parser.add_argument("--db-parent", default=None)
    parser.add_argument("--models", nargs="+", choices=["A", "B", "C"], default=["A", "B", "C"])
    parser.add_argument("--side", type=int, default=100)
    parser.add_argument("--change-prob", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=5000)
    parser.add_argument("--topologies", nargs="+", choices=["degree2", "degree4", "degree8"], default=["degree2", "degree4", "degree8"])
    parser.add_argument("--query-template", type=Path, default=QUERY_TEMPLATE)
    parser.add_argument(
        "--output",
        type=Path,
        default=RESULTS_ROOT / "synthetic_g5_results.json",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.password:
        raise SystemExit("Set NEO4J_PASSWORD or pass --password before running G5.")
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    if output.exists():
        try:
            existing = json.loads(output.read_text(encoding="utf-8"))
            results: List[Dict[str, Any]] = existing if isinstance(existing, list) else []
        except json.JSONDecodeError:
            results = []
    else:
        results = []
    configs = [cfg for cfg in default_configs(args.side, args.change_prob, args.seed) if cfg["topology"] in args.topologies]

    for cfg in configs:
        print(f"\n=== Running {cfg['name']} ===")
        results = [item for item in results if item.get("config") != cfg["name"]]
        facts, metadata = build_spatial_facts(cfg["side"], cfg["topology"], cfg["change_prob"], cfg["seed"])
        filters = target_and_filters(facts, cfg["side"], cfg["topology"])
        queries_path = RESULTS_ROOT / "resolved_queries" / f"{cfg['topology']}.json"
        queries = resolve_queries(args.query_template, queries_path, filters)

        config_result: Dict[str, Any] = {
            "config": cfg["name"],
            "params": cfg,
            "data_summary": metadata,
            "query_filters": filters,
            "resolved_queries": str(queries_path.relative_to(PROJECT_ROOT)),
            "results": {},
        }
        for model in args.models:
            print(f"Running model {model} for {cfg['name']}...")
            try:
                config_result["results"][model] = run_one_model(facts, model, queries, args)
            except Exception as exc:
                import traceback

                traceback.print_exc()
                config_result["results"][model] = {"error": str(exc)}

            output.write_text(json.dumps(results + [config_result], indent=2), encoding="utf-8")

        results.append(config_result)
        output.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(json.dumps({"status": "completed", "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
