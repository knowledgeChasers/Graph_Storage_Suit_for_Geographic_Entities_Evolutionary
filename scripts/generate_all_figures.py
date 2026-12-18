#!/usr/bin/env python3
"""Regenerate every data-driven figure cited in the manuscript and appendices."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_ROOT = PROJECT_ROOT / "scripts" / "figure_generation"

MAIN_SCRIPTS = (
    "figure2_materialization_costs.py",
    "figure3_entity_scoped_retrieval.py",
    "figure4_multiconstraint_retrieval.py",
    "figures5_6_spatial_and_cross_backend.py",
)
APPENDIX_SCRIPTS = (
    "appendix_b1_epidemic_data.py",
    "appendix_b2_cadastral_data.py",
    "appendix_c4_diagnostics.py",
)


def _run(script_name: str) -> None:
    script = SCRIPT_ROOT / script_name
    if not script.exists():
        raise FileNotFoundError(f"Figure script not found: {script}")
    print(f"\n=== {script_name} ===")
    subprocess.run([sys.executable, str(script)], cwd=PROJECT_ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--main-only", action="store_true")
    group.add_argument("--appendix-only", action="store_true")
    args = parser.parse_args()

    if not args.appendix_only:
        for script in MAIN_SCRIPTS:
            _run(script)
    if not args.main_only:
        for script in APPENDIX_SCRIPTS:
            _run(script)

    print("\nFigure generation completed.")
    print("Main outputs: figures/main/")
    print("Appendix outputs: figures/appendix/")
    print(
        "Figure 1 is a conceptual schematic and is supplied as the final static "
        "asset figures/main/Figure1_Graph_Realizations.jpg."
    )


if __name__ == "__main__":
    main()
