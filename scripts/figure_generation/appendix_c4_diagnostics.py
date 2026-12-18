#!/usr/bin/env python3
"""Generate Appendix Figure C4 from the retained diagnostic measurements."""

from __future__ import annotations

import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MPL_CACHE = PROJECT_ROOT / ".mpl_cache"
MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_ROOT = (
    PROJECT_ROOT / "experiments" / "postgis" / "diagnostics" / "results"
)
PROFILE_FILE = RESULTS_ROOT / "neo4j_query_profiles.json"
HISTORY_FILE = RESULTS_ROOT / "ama_property_history_stats.json"
OUTPUT_PREFIX = (
    PROJECT_ROOT
    / "figures"
    / "appendix"
    / "Figure_C4_Mechanism_Diagnostics"
)

SCHEMAS = ("A", "B", "C")
SCHEMA_LABELS = {"A": "AMA", "B": "SVM", "C": "PAM"}
COLORS = {"A": "#2E86AB", "B": "#F18F01", "C": "#C73E1D"}

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 8.5,
        "axes.labelsize": 9,
        "axes.titlesize": 9.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "pdf.fonttype": 42,
    }
)


def _read_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Required evidence file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _db_hits(profiles: dict, query_name: str) -> list[float]:
    return [
        float(
            profiles["models"][schema]["query_results"][query_name][
                "profile_plan_summary"
            ]["total_db_hits"]
        )
        for schema in SCHEMAS
    ]


def _profile_panel(ax, values: list[float], title: str, panel: str) -> None:
    x = np.arange(len(SCHEMAS))
    ax.bar(
        x,
        values,
        color=[COLORS[schema] for schema in SCHEMAS],
        edgecolor="black",
        linewidth=0.6,
    )
    ax.set_yscale("log")
    ax.set_xticks(x, [SCHEMA_LABELS[schema] for schema in SCHEMAS])
    ax.set_ylabel("Total database hits")
    ax.set_title(title)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.text(-0.16, 1.06, panel, transform=ax.transAxes, fontweight="bold", fontsize=11)
    for xpos, value in zip(x, values):
        ax.text(xpos, value * 1.18, f"{int(value):,}", ha="center", va="bottom")


def create_figure() -> None:
    profiles = _read_json(PROFILE_FILE)
    history = _read_json(HISTORY_FILE)["cadastral_enhanced"]

    fig = plt.figure(figsize=(7.2, 5.2))
    grid = fig.add_gridspec(
        2,
        2,
        height_ratios=(1, 1.15),
        left=0.09,
        right=0.98,
        bottom=0.11,
        top=0.95,
        hspace=0.42,
        wspace=0.30,
    )
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, :])

    _profile_panel(
        ax_a,
        _db_hits(profiles, "Query3_SpatioTemporalJointQuery"),
        "Cadastral Q3 profile cost",
        "A",
    )
    _profile_panel(
        ax_b,
        _db_hits(profiles, "Query4_AdjacencyAttributeFilter2020"),
        "Cadastral Q4 profile cost",
        "B",
    )

    categories = ("Entity history", "Entity-attribute array")
    series = {
        "Median": (
            history["history_items_per_entity"]["p50"],
            history["history_items_per_entity_attribute"]["p50"],
        ),
        "P95": (
            history["history_items_per_entity"]["p95"],
            history["history_items_per_entity_attribute"]["p95"],
        ),
        "P99": (
            history["history_items_per_entity"]["p99"],
            history["history_items_per_entity_attribute"]["p99"],
        ),
        "Maximum": (
            history["history_items_per_entity"]["max"],
            history["history_items_per_entity_attribute"]["max"],
        ),
    }
    x = np.arange(len(categories))
    width = 0.19
    palette = ("#A8DADC", "#8D99AE", "#6C757D", "#343A40")
    for index, ((label, values), color) in enumerate(zip(series.items(), palette)):
        offset = (index - 1.5) * width
        bars = ax_c.bar(
            x + offset,
            values,
            width,
            label=label,
            color=color,
            edgecolor="black",
            linewidth=0.5,
        )
        ax_c.bar_label(bars, fmt="%.0f", padding=2, fontsize=7)

    ax_c.set_xticks(x, categories)
    ax_c.set_ylabel("History items")
    ax_c.set_title("AMA property-history structure")
    ax_c.grid(axis="y", linestyle="--", alpha=0.35)
    ax_c.legend(ncol=4, loc="upper right")
    ax_c.text(-0.08, 1.04, "C", transform=ax_c.transAxes, fontweight="bold", fontsize=11)

    OUTPUT_PREFIX.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PREFIX.with_suffix(".pdf"), dpi=600, bbox_inches="tight")
    fig.savefig(OUTPUT_PREFIX.with_suffix(".png"), dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"Created {OUTPUT_PREFIX.with_suffix('.pdf')}")
    print(f"Created {OUTPUT_PREFIX.with_suffix('.png')}")


if __name__ == "__main__":
    create_figure()
