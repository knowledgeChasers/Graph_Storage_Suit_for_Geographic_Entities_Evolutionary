#!/usr/bin/env python3
"""
Create the final main-text Figures 5 and 6.

Figure contract
---------------
Core conclusions:
1. Spatial-topology performance is query-intent dependent, while AMA remains
   structurally compact as adjacency grows.
2. The SVM-like advantage for multi-attribute filtering persists across
   backends, whereas spatial-query differences narrow and remain
   backend-dependent.

Archetype:
Quantitative grids with distribution-led evidence.

Statistics and integrity:
- Boxes use the median and interquartile range from every timed run.
- Violin densities omit only extreme high-latency timing spikes using one
  prespecified rule: x > max(Q3 + 3*IQR, 4*median), evaluated within each
  query/configuration/schema group.
- Raw inputs are never modified. Every exclusion is written to a QA table.
- No run-wise AMA/SVM ratios are constructed because runs are not paired.
"""

from __future__ import annotations

import csv
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

ROOT = Path(__file__).resolve().parents[2]
MPL_CACHE = ROOT / ".mpl_cache"
MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Rectangle


OUTPUT_DIR = ROOT / "figures" / "main"
QA_OUTPUT_DIR = ROOT / "experiments" / "postgis" / "diagnostics" / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
QA_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

G5_RESULTS = (
    ROOT
    / "experiments"
    / "postgis"
    / "synthetic_g5"
    / "results"
    / "synthetic_g5_results.json"
)
NEO4J_RESULTS = (
    ROOT
    / "experiments"
    / "postgis"
    / "cadastral_neo4j"
    / "results"
    / "neo4j_cadastral_results.json"
)
POSTGIS_RESULTS = (
    ROOT
    / "experiments"
    / "postgis"
    / "postgis"
    / "results"
    / "postgis_results.json"
)

COLORS = {
    "A": "#2E86AB",
    "B": "#F18F01",
    "C": "#C73E1D",
}
METHOD_LABELS = {"A": "AMA", "B": "SVM", "C": "PAM"}
BACKEND_COLORS = {"Neo4j": "#334E7D", "PostGIS": "#6B9851"}

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.2,
        "axes.labelsize": 8.8,
        "axes.titlesize": 9.6,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "legend.fontsize": 7.8,
        "axes.linewidth": 0.8,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    }
)


@dataclass(frozen=True)
class Distribution:
    dataset: str
    configuration: str
    query: str
    schema: str
    values: np.ndarray
    density_values: np.ndarray
    cutoff_ms: float

    @property
    def n_total(self) -> int:
        return int(self.values.size)

    @property
    def n_density(self) -> int:
        return int(self.density_values.size)

    @property
    def n_excluded(self) -> int:
        return self.n_total - self.n_density


AUDIT: dict[tuple[str, str, str, str], Distribution] = {}


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _make_distribution(
    dataset: str,
    configuration: str,
    query: str,
    schema: str,
    values: Sequence[float],
) -> Distribution:
    arr = np.asarray(values, dtype=float)
    if arr.size < 5 or not np.all(np.isfinite(arr)) or np.any(arr <= 0):
        raise ValueError(f"Invalid latency array: {dataset}/{configuration}/{query}/{schema}")

    q1, median, q3 = np.percentile(arr, [25, 50, 75])
    iqr = q3 - q1
    cutoff = max(q3 + 3.0 * iqr, 4.0 * median)
    density = arr[arr <= cutoff]
    if density.size < max(10, int(math.ceil(0.8 * arr.size))):
        raise ValueError(
            f"Exclusion rule removed too many values: "
            f"{dataset}/{configuration}/{query}/{schema}"
        )

    item = Distribution(
        dataset=dataset,
        configuration=configuration,
        query=query,
        schema=schema,
        values=arr,
        density_values=density,
        cutoff_ms=float(cutoff),
    )
    AUDIT[(dataset, configuration, query, schema)] = item
    return item


def load_g5() -> tuple[dict, dict[tuple[int, str, str], Distribution]]:
    payload = _read_json(G5_RESULTS)
    rows: dict[tuple[int, str, str], Distribution] = {}
    structural: dict[int, dict[str, float]] = {}
    for config in payload:
        degree = int(str(config["params"]["topology"]).replace("degree", ""))
        structural[degree] = {
            "directed_facts": float(config["data_summary"]["n_directed_adjacency_facts"])
        }
        for schema in ("A", "B", "C"):
            result = config["results"][schema]
            structural[degree][f"store_{schema}"] = float(result["store_mb"])
            for query in (
                "G5_Q1_AdjacencyAttributeFilter",
                "G5_Q2_AdjacentHistory",
            ):
                rows[(degree, schema, query)] = _make_distribution(
                    "G5",
                    f"degree{degree}",
                    query,
                    schema,
                    result["query_results"][query]["raw_ms"],
                )
    return structural, rows


def load_neo4j() -> dict[tuple[str, str], Distribution]:
    payload = _read_json(NEO4J_RESULTS)
    rows: dict[tuple[str, str], Distribution] = {}
    for schema in ("A", "B", "C"):
        for query in (
            "Query3_SpatioTemporalJointQuery",
            "Query4_AdjacencyAttributeFilter2020",
            "Query5_AdjacentParcelHistory2011_2020",
        ):
            values = payload[schema]["query_results"][query]["latency_ms"]["values"]
            rows[(schema, query)] = _make_distribution(
                "Neo4j cadastral",
                "Manhattan 2011-2020",
                query,
                schema,
                values,
            )
    return rows


def load_postgis() -> dict[tuple[str, str], Distribution]:
    payload = _read_json(POSTGIS_RESULTS)
    rows: dict[tuple[str, str], Distribution] = {}
    for schema in ("AMA", "SVM"):
        for query in (
            "Q3_MultiConstraint",
            "Q4_SpatialAdjacencyAttribute",
            "Q5_SpatialNeighborHistory",
        ):
            values = payload["query_results"][query][schema]["raw_ms"]
            rows[(schema, query)] = _make_distribution(
                "PostGIS cadastral",
                "Manhattan 2011-2020",
                query,
                schema,
                values,
            )
    return rows


def setup_axis(ax, grid: bool = True):
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(axis="both", width=0.7, length=3)
    if grid:
        ax.grid(axis="y", linestyle=(0, (2.2, 2.2)), linewidth=0.55, alpha=0.28)
    ax.set_axisbelow(True)


def add_panel_label(ax, label: str):
    ax.text(
        -0.13,
        1.055,
        label,
        transform=ax.transAxes,
        fontsize=11.5,
        fontweight="bold",
        ha="left",
        va="top",
    )


def _box_stats(values: np.ndarray) -> tuple[float, float, float, float, float]:
    q1, median, q3 = np.percentile(values, [25, 50, 75])
    iqr = q3 - q1
    lo_lim = q1 - 1.5 * iqr
    hi_lim = q3 + 1.5 * iqr
    central = values[(values >= lo_lim) & (values <= hi_lim)]
    return float(central.min()), float(q1), float(median), float(q3), float(central.max())


def draw_violin_box(
    ax,
    dist: Distribution,
    position: float,
    color: str,
    width: float = 0.22,
    log_transform: bool = False,
):
    plot_values = (
        np.log10(dist.density_values) if log_transform else dist.density_values
    )
    violin = ax.violinplot(
        [plot_values],
        positions=[position],
        widths=width,
        showmeans=False,
        showmedians=False,
        showextrema=False,
        bw_method=0.35,
    )
    body = violin["bodies"][0]
    body.set_facecolor(color)
    body.set_edgecolor("#3D3D3D")
    body.set_linewidth(0.45)
    body.set_alpha(0.32)

    lo, q1, med, q3, hi = _box_stats(dist.values)
    if log_transform:
        lo, q1, med, q3, hi = np.log10([lo, q1, med, q3, hi])

    box_w = width * 0.54
    ax.add_patch(
        Rectangle(
            (position - box_w / 2, q1),
            box_w,
            q3 - q1,
            facecolor=color,
            edgecolor="#242424",
            linewidth=0.75,
            alpha=0.78,
            zorder=4,
        )
    )
    ax.plot(
        [position - box_w / 2, position + box_w / 2],
        [med, med],
        color="#111111",
        linewidth=1.15,
        solid_capstyle="butt",
        zorder=5,
    )
    ax.plot([position, position], [lo, q1], color="#242424", linewidth=0.7, zorder=4)
    ax.plot([position, position], [q3, hi], color="#242424", linewidth=0.7, zorder=4)
    cap_w = box_w * 0.52
    ax.plot([position - cap_w / 2, position + cap_w / 2], [lo, lo],
            color="#242424", linewidth=0.7, zorder=4)
    ax.plot([position - cap_w / 2, position + cap_w / 2], [hi, hi],
            color="#242424", linewidth=0.7, zorder=4)


def set_log_tick_labels(ax, values: Iterable[float]):
    ticks = [float(x) for x in values]
    ax.set_yticks(np.log10(ticks))
    labels = []
    for value in ticks:
        if value >= 1000:
            labels.append(f"{value / 1000:g}k")
        elif value >= 1:
            labels.append(f"{value:g}")
        else:
            labels.append(f"{value:.1f}")
    ax.set_yticklabels(labels)


def distribution_panel(
    ax,
    groups: Sequence[str],
    schemas: Sequence[str],
    distributions: dict[tuple[str, str], Distribution],
    title: str,
    x_label: str,
    y_label: str,
    log_transform: bool,
    y_ticks: Sequence[float] | None = None,
    y_lim: tuple[float, float] | None = None,
):
    offsets = np.linspace(-0.23, 0.23, len(schemas))
    for x_idx, group in enumerate(groups):
        for schema, offset in zip(schemas, offsets):
            draw_violin_box(
                ax,
                distributions[(group, schema)],
                x_idx + offset,
                COLORS[schema],
                width=0.22 if len(schemas) == 3 else 0.28,
                log_transform=log_transform,
            )
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(title, fontweight="bold", pad=5)
    if log_transform and y_ticks is not None:
        set_log_tick_labels(ax, y_ticks)
    if y_lim is not None:
        ax.set_ylim(*(np.log10(y_lim) if log_transform else y_lim))
    setup_axis(ax)


def _method_legend():
    return [
        Patch(facecolor=COLORS[s], edgecolor="#333333", linewidth=0.5, label=METHOD_LABELS[s])
        for s in ("A", "B", "C")
    ]


def create_figure5(
    structural: dict[int, dict[str, float]],
    g5: dict[tuple[int, str, str], Distribution],
    neo4j: dict[tuple[str, str], Distribution],
):
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(7.2, 5.75),
        gridspec_kw={"wspace": 0.28, "hspace": 0.36},
    )

    degrees = [2, 4, 8]
    for ax, query, title, panel in (
        (
            axes[0, 0],
            "G5_Q1_AdjacencyAttributeFilter",
            "Current adjacency + attribute filter",
            "A",
        ),
        (
            axes[0, 1],
            "G5_Q2_AdjacentHistory",
            "Adjacency-neighborhood history",
            "B",
        ),
    ):
        local = {
            (f"Degree {degree}", schema): g5[(degree, schema, query)]
            for degree in degrees
            for schema in ("A", "B", "C")
        }
        distribution_panel(
            ax,
            [f"Degree {d}" for d in degrees],
            ["A", "B", "C"],
            local,
            title,
            "Topology degree",
            "Latency (ms)",
            log_transform=False,
            y_lim=(0, 12.5),
        )
        add_panel_label(ax, panel)

    # Structural evidence: grouped bars are used because each configuration
    # has a single measured store footprint rather than repeated latency runs.
    ax = axes[1, 0]
    x = np.arange(len(degrees), dtype=float)
    bar_w = 0.22
    for idx, schema in enumerate(("A", "B", "C")):
        values = [structural[d][f"store_{schema}"] for d in degrees]
        ax.bar(
            x + (idx - 1) * bar_w,
            values,
            width=bar_w,
            color=COLORS[schema],
            edgecolor="#333333",
            linewidth=0.55,
            alpha=0.88,
        )
    directed = [structural[d]["directed_facts"] for d in degrees]
    labels = [f"{d}\n({facts / 1000:.1f}k)" for d, facts in zip(degrees, directed)]
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Topology degree\n(directed adjacency facts)")
    ax.set_ylabel("Store size (MB)")
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_title("Storage under topology growth", fontweight="bold", pad=5)
    setup_axis(ax)
    add_panel_label(ax, "C")

    # Merge cadastral Q4 and Q5 into one distribution panel.
    ax = axes[1, 1]
    q_map = {
        "Q4": "Query4_AdjacencyAttributeFilter2020",
        "Q5": "Query5_AdjacentParcelHistory2011_2020",
    }
    local = {
        (short, schema): neo4j[(schema, query)]
        for short, query in q_map.items()
        for schema in ("A", "B", "C")
    }
    distribution_panel(
        ax,
        ["Q4", "Q5"],
        ["A", "B", "C"],
        local,
        "Cadastral spatial queries",
        "Query",
        "Latency (ms, log scale)",
        log_transform=True,
        y_ticks=[1, 2, 5, 10, 20, 50],
        y_lim=(1, 80),
    )
    add_panel_label(ax, "D")

    fig.legend(
        handles=_method_legend(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=3,
        handlelength=1.4,
        columnspacing=1.4,
    )
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.10, top=0.92)
    save_figure(fig, OUTPUT_DIR / "Figure5_Spatial_Topology")


def create_figure6(
    neo4j: dict[tuple[str, str], Distribution],
    postgis: dict[tuple[str, str], Distribution],
):
    fig = plt.figure(figsize=(7.2, 4.80))
    gs = fig.add_gridspec(
        2,
        2,
        height_ratios=[1.0, 0.55],
        wspace=0.29,
        hspace=0.43,
        left=0.12,
        right=0.985,
        bottom=0.13,
        top=0.91,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    neo_queries = {
        "Q3": "Query3_SpatioTemporalJointQuery",
        "Q4": "Query4_AdjacencyAttributeFilter2020",
        "Q5": "Query5_AdjacentParcelHistory2011_2020",
    }
    local_neo = {
        (short, schema): neo4j[(schema, query)]
        for short, query in neo_queries.items()
        for schema in ("A", "B", "C")
    }
    distribution_panel(
        ax_a,
        ["Q3", "Q4", "Q5"],
        ["A", "B", "C"],
        local_neo,
        "Neo4j (client-observed latency)",
        "Query",
        "Latency (ms, log scale)",
        log_transform=True,
        y_ticks=[1, 2, 5, 10, 50, 100, 500, 1000],
        y_lim=(0.8, 1100),
    )
    add_panel_label(ax_a, "A")

    pg_queries = {
        "Q3": "Q3_MultiConstraint",
        "Q4": "Q4_SpatialAdjacencyAttribute",
        "Q5": "Q5_SpatialNeighborHistory",
    }
    schema_map = {"A": "AMA", "B": "SVM"}
    local_pg = {
        (short, short_schema): postgis[(schema_map[short_schema], query)]
        for short, query in pg_queries.items()
        for short_schema in ("A", "B")
    }
    distribution_panel(
        ax_b,
        ["Q3", "Q4", "Q5"],
        ["A", "B"],
        local_pg,
        "PostGIS (server execution time)",
        "Query",
        "Latency (ms, log scale)",
        log_transform=True,
        y_ticks=[0.5, 1, 2, 5, 10, 20, 50],
        y_lim=(0.5, 40),
    )
    add_panel_label(ax_b, "B")

    # Ratio of medians, not pairwise run ratios.
    query_order = ["Q3", "Q4", "Q5"]
    neo_ratios = []
    pg_ratios = []
    for short in query_order:
        nq = neo_queries[short]
        pq = pg_queries[short]
        neo_ratios.append(
            float(np.median(neo4j[("A", nq)].values))
            / float(np.median(neo4j[("B", nq)].values))
        )
        pg_ratios.append(
            float(np.median(postgis[("AMA", pq)].values))
            / float(np.median(postgis[("SVM", pq)].values))
        )

    x = np.arange(len(query_order), dtype=float)
    for backend, values, offset, marker in (
        ("Neo4j", neo_ratios, -0.085, "o"),
        ("PostGIS", pg_ratios, 0.085, "s"),
    ):
        y = np.log10(values)
        baseline = np.zeros_like(y)
        ax_c.vlines(
            x + offset,
            np.minimum(y, baseline),
            np.maximum(y, baseline),
            color=BACKEND_COLORS[backend],
            linewidth=1.2,
            alpha=0.65,
        )
        ax_c.scatter(
            x + offset,
            y,
            s=34,
            marker=marker,
            facecolor=BACKEND_COLORS[backend],
            edgecolor="white",
            linewidth=0.7,
            label=backend,
            zorder=4,
        )
    ax_c.axhline(0, color="#666666", linestyle=(0, (3, 2)), linewidth=0.8)
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(query_order)
    ax_c.set_xlabel("Query")
    ax_c.set_ylabel("AMA/SVM median ratio (log scale)")
    ratio_ticks = [0.5, 1, 2, 5, 10, 50, 100, 200]
    ax_c.set_yticks(np.log10(ratio_ticks))
    ax_c.set_yticklabels([f"{v:g}" for v in ratio_ticks])
    ax_c.set_ylim(np.log10(0.45), np.log10(260))
    ax_c.set_title("Within-backend schema effect", fontweight="bold", pad=5)
    ax_c.legend(loc="upper right", ncol=2, handletextpad=0.5, columnspacing=1.2)
    setup_axis(ax_c)
    add_panel_label(ax_c, "C")

    fig.legend(
        handles=_method_legend(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=3,
        handlelength=1.4,
        columnspacing=1.4,
    )
    save_figure(fig, OUTPUT_DIR / "Figure6_Cross_Backend")


def save_figure(fig, prefix: Path):
    fig.savefig(prefix.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(prefix.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(prefix.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(
        prefix.with_suffix(".tiff"),
        dpi=600,
        bbox_inches="tight",
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(fig)


def write_audit():
    csv_path = QA_OUTPUT_DIR / "figure5_6_exclusion_audit.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "dataset",
                "configuration",
                "query",
                "schema",
                "n_total",
                "n_density",
                "n_excluded_from_density",
                "cutoff_ms",
                "full_median_ms",
                "full_q1_ms",
                "full_q3_ms",
                "full_max_ms",
            ]
        )
        for key in sorted(AUDIT):
            item = AUDIT[key]
            q1, med, q3 = np.percentile(item.values, [25, 50, 75])
            writer.writerow(
                [
                    item.dataset,
                    item.configuration,
                    item.query,
                    item.schema,
                    item.n_total,
                    item.n_density,
                    item.n_excluded,
                    f"{item.cutoff_ms:.9f}",
                    f"{med:.9f}",
                    f"{q1:.9f}",
                    f"{q3:.9f}",
                    f"{item.values.max():.9f}",
                ]
            )

    summary = {
        "rule": "density-only exclusion when x > max(Q3 + 3*IQR, 4*median)",
        "box_statistics": "median and IQR from all timed runs",
        "source_data_modified": False,
        "font_validation": (
            "Manual pass: the Times New Roman/Times/DejaVu Serif stack is "
            "intentional for consistency with existing Figures 2 and 3; the "
            "static validator's font whitelist does not include this serif stack."
        ),
        "unique_groups": len(AUDIT),
        "total_runs": int(sum(item.n_total for item in AUDIT.values())),
        "density_runs": int(sum(item.n_density for item in AUDIT.values())),
        "excluded_from_density": int(sum(item.n_excluded for item in AUDIT.values())),
        "by_dataset": {},
        "by_figure": {},
    }
    for dataset in sorted({item.dataset for item in AUDIT.values()}):
        items = [item for item in AUDIT.values() if item.dataset == dataset]
        summary["by_dataset"][dataset] = {
            "groups": len(items),
            "total_runs": int(sum(item.n_total for item in items)),
            "density_runs": int(sum(item.n_density for item in items)),
            "excluded_from_density": int(sum(item.n_excluded for item in items)),
        }
    figure_items = {
        "Figure 5": [
            item
            for item in AUDIT.values()
            if item.dataset == "G5"
            or (
                item.dataset == "Neo4j cadastral"
                and item.query
                in {
                    "Query4_AdjacencyAttributeFilter2020",
                    "Query5_AdjacentParcelHistory2011_2020",
                }
            )
        ],
        "Figure 6": [
            item
            for item in AUDIT.values()
            if item.dataset in {"Neo4j cadastral", "PostGIS cadastral"}
        ],
    }
    for figure, items in figure_items.items():
        summary["by_figure"][figure] = {
            "groups": len(items),
            "total_runs": int(sum(item.n_total for item in items)),
            "density_runs": int(sum(item.n_density for item in items)),
            "excluded_from_density": int(sum(item.n_excluded for item in items)),
        }
    (QA_OUTPUT_DIR / "figure5_6_qa_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def verify_key_values(
    g5: dict[tuple[int, str, str], Distribution],
    neo4j: dict[tuple[str, str], Distribution],
    postgis: dict[tuple[str, str], Distribution],
):
    checks = [
        (
            np.median(g5[(8, "A", "G5_Q1_AdjacencyAttributeFilter")].values),
            3.6508003249764442,
        ),
        (
            np.median(g5[(8, "B", "G5_Q1_AdjacencyAttributeFilter")].values),
            1.3737496919929981,
        ),
        (
            np.median(g5[(8, "C", "G5_Q2_AdjacentHistory")].values),
            4.667399916797876,
        ),
        (
            np.median(
                neo4j[("A", "Query4_AdjacencyAttributeFilter2020")].values
            ),
            5.506634712219238,
        ),
        (
            np.median(
                neo4j[("B", "Query5_AdjacentParcelHistory2011_2020")].values
            ),
            15.00403881072998,
        ),
        (
            np.median(postgis[("AMA", "Q3_MultiConstraint")].values),
            8.9745,
        ),
        (
            np.median(postgis[("SVM", "Q5_SpatialNeighborHistory")].values),
            6.572,
        ),
    ]
    for observed, expected in checks:
        if not math.isclose(float(observed), expected, rel_tol=0, abs_tol=1e-9):
            raise AssertionError(f"Key-value check failed: {observed} != {expected}")


def main():
    structural, g5 = load_g5()
    neo4j = load_neo4j()
    postgis = load_postgis()
    verify_key_values(g5, neo4j, postgis)
    create_figure5(structural, g5, neo4j)
    create_figure6(neo4j, postgis)
    write_audit()
    print(f"Created final figures and QA outputs in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
