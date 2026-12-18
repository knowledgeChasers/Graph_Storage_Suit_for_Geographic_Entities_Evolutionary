#!/usr/bin/env python3
"""Generate Appendix Figure B2 from processed cadastral facts and derived map data."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MPL_CACHE = PROJECT_ROOT / ".mpl_cache"
MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

DATA_ROOT = PROJECT_ROOT / "case_study" / "cadastral" / "data"
DEFAULT_FACTS = DATA_ROOT / "final_manhattan_facts.csv"
DEFAULT_SPATIAL = (
    DATA_ROOT / "derived" / "parcel_centroids_with_change_count.shp"
)
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "figures"
    / "appendix"
    / "Figure_B2_Cadastral_Data_Characteristics"
)

ATTRIBUTE_GROUPS = {
    "Economic": ("AssessTot", "OwnerName"),
    "Physical": (
        "LotArea",
        "BldgArea",
        "NumFloors",
        "BldgFront",
        "BldgDepth",
        "LotFront",
        "LotDepth",
        "YearBuilt",
        "BldgClass",
    ),
    "Planning": ("LandUse",),
    "Subdivision": (
        "ComArea",
        "ResArea",
        "OfficeArea",
        "RetailArea",
        "GarageArea",
        "FactryArea",
    ),
}
GROUP_COLORS = {
    "Economic": "#F57C00",
    "Physical": "#7B1FA2",
    "Planning": "#00897B",
    "Subdivision": "#E64A19",
}
EVENT_COLORS = {
    "SPLIT_INTO": "#C62828",
    "MERGED_INTO": "#1565C0",
    "REID_AS": "#2E7D32",
}

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 8.5,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "pdf.fonttype": 42,
    }
)


def _panel_label(ax, label: str) -> None:
    ax.text(
        -0.10,
        1.04,
        label,
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        va="bottom",
    )


def _load_facts(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    columns = ["EntityID", "Attribute", "Type", "Start"]
    frame = pd.read_csv(path, usecols=columns)
    frame["Start"] = pd.to_numeric(frame["Start"], errors="coerce")
    frame = frame.dropna(subset=["Start"])
    frame["Year"] = frame["Start"].astype(int)
    attributes = frame[(frame["Type"] == 0) & (frame["Year"] > 2011)].copy()
    relations = frame[(frame["Type"] == 1) & (frame["Year"] > 2011)].copy()
    return attributes, relations


def _load_spatial_data(path: Path) -> gpd.GeoDataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Derived spatial evidence not found: {path}. "
            "The large raw MapPLUTO archives are intentionally not required."
        )
    frame = gpd.read_file(path)
    if "ChgCount" not in frame.columns:
        raise ValueError(f"{path} does not contain the required ChgCount field.")
    if frame.crs is None:
        frame = frame.set_crs(2263)
    return frame


def _plot_spatial_panel(
    fig: plt.Figure, slot, spatial: gpd.GeoDataFrame
) -> None:
    subgrid = slot.subgridspec(1, 2, wspace=0.05)
    ax_left = fig.add_subplot(subgrid[0, 0])
    ax_right = fig.add_subplot(subgrid[0, 1])

    spatial.plot(ax=ax_left, color="#55B5EA", markersize=0.35, alpha=0.9)
    ax_left.set_title("Parcel Distribution")
    ax_left.set_axis_off()

    values = pd.to_numeric(spatial["ChgCount"], errors="coerce").fillna(0)
    upper = max(float(values.quantile(0.99)), 1.0)
    normalized = np.clip(values.to_numpy(dtype=float) / upper, 0, 1)
    spatial.assign(_density=normalized).plot(
        ax=ax_right,
        column="_density",
        cmap="RdYlGn_r",
        markersize=0.55,
        vmin=0,
        vmax=1,
        legend=True,
        legend_kwds={"label": "Change density (normalized)", "shrink": 0.70},
    )
    ax_right.set_title("Change Density")
    ax_right.set_axis_off()
    _panel_label(ax_left, "A")


def create_figure(facts_path: Path, spatial_path: Path, output: Path) -> None:
    attributes, relations = _load_facts(facts_path)
    spatial = _load_spatial_data(spatial_path)

    fig = plt.figure(figsize=(12, 7.2))
    grid = fig.add_gridspec(
        2,
        2,
        left=0.055,
        right=0.985,
        bottom=0.09,
        top=0.95,
        hspace=0.32,
        wspace=0.18,
    )
    _plot_spatial_panel(fig, grid[0, 0], spatial)

    ax_b = fig.add_subplot(grid[0, 1])
    counts = attributes.groupby("Attribute").size().sort_values()
    colors = []
    for attribute in counts.index:
        group = next(
            (
                name
                for name, members in ATTRIBUTE_GROUPS.items()
                if attribute in members
            ),
            None,
        )
        colors.append(GROUP_COLORS.get(group, "#999999"))
    bars = ax_b.barh(counts.index, counts.values, color=colors, alpha=0.82)
    ax_b.set_xscale("log")
    ax_b.set_xlabel("Number of changes (log scale)")
    ax_b.set_title("Attribute Change Frequency")
    ax_b.grid(axis="x", linestyle="--", alpha=0.30, which="both")
    for bar, value in zip(bars, counts.values):
        ax_b.text(
            value,
            bar.get_y() + bar.get_height() / 2,
            f"{int(value):,}",
            va="center",
            ha="left",
            fontsize=7,
        )
    ax_b.legend(
        handles=[
            Patch(facecolor=color, label=label)
            for label, color in GROUP_COLORS.items()
        ],
        loc="lower right",
    )
    _panel_label(ax_b, "B")

    ax_c = fig.add_subplot(grid[1, 0])
    years = list(range(2012, 2021))
    x = np.arange(len(years))
    width = 0.25
    for index, event in enumerate(EVENT_COLORS):
        yearly = (
            relations[relations["Attribute"] == event]
            .groupby("Year")
            .size()
            .reindex(years, fill_value=0)
        )
        ax_c.bar(
            x + (index - 1) * width,
            yearly.values,
            width,
            label=event.replace("_", " "),
            color=EVENT_COLORS[event],
            alpha=0.80,
        )
    ax_c.set_xticks(x, years, rotation=45, ha="right")
    ax_c.set_xlabel("Year")
    ax_c.set_ylabel("Number of restructuring events")
    ax_c.set_title("Restructuring Events Over Time")
    ax_c.grid(axis="y", linestyle="--", alpha=0.30)
    ax_c.legend(loc="upper left")
    _panel_label(ax_c, "C")

    ax_d = fig.add_subplot(grid[1, 1])
    category_series = []
    for group, members in ATTRIBUTE_GROUPS.items():
        series = (
            attributes[attributes["Attribute"].isin(members)]
            .groupby("Year")
            .size()
            .reindex(years, fill_value=0)
        )
        category_series.append(series.values)
    ax_d.stackplot(
        years,
        *category_series,
        labels=list(ATTRIBUTE_GROUPS),
        colors=[GROUP_COLORS[group] for group in ATTRIBUTE_GROUPS],
        alpha=0.75,
    )
    ax_d.set_xlabel("Year")
    ax_d.set_ylabel("Number of attribute changes")
    ax_d.set_title("Attribute Changes Over Time")
    ax_d.grid(linestyle="--", alpha=0.30)
    ax_d.legend(loc="upper left")
    _panel_label(ax_d, "D")

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".pdf"), dpi=600, bbox_inches="tight")
    fig.savefig(output.with_suffix(".jpg"), dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"Created {output.with_suffix('.pdf')}")
    print(f"Created {output.with_suffix('.jpg')}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--facts", type=Path, default=DEFAULT_FACTS)
    parser.add_argument("--spatial-data", type=Path, default=DEFAULT_SPATIAL)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output path without an extension.",
    )
    args = parser.parse_args()
    create_figure(args.facts, args.spatial_data, args.output)


if __name__ == "__main__":
    main()
