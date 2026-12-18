# Project instructions

## 1. Reproducibility levels

The repository supports two complementary levels of reproduction.

1. **Figure reproduction (recommended first check).** Uses the included
   run-level measurements and processed case-study data. No database server or
   raw MapPLUTO archive is required.
2. **Experiment reproduction.** Rebuilds the representations, loads Neo4j or
   PostGIS, executes the query workloads, and replaces result files. This level
   requires local database services and credentials.

Run all commands from the repository root unless a command explicitly states
otherwise. The maintained scripts resolve input and output paths from the
repository root, so the workflow no longer depends on a developer-specific
working directory.

## 2. Environment setup

Python 3.12 was used for the revision workflow; Python 3.10 or newer is
supported.

```bash
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS/Linux
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The main packages are the Neo4j driver, NumPy, pandas, matplotlib, NetworkX,
GeoPandas, and Shapely.

## 3. Regenerate the submitted figures

```bash
python scripts/generate_all_figures.py
```

Optional subsets:

```bash
python scripts/generate_all_figures.py --main-only
python scripts/generate_all_figures.py --appendix-only
```

The orchestrator runs these maintained generators:

| Script | Output |
|---|---|
| `figure2_materialization_costs.py` | Figure 2 |
| `figure3_entity_scoped_retrieval.py` | Figure 3 and Figures C1--C3 |
| `figure4_multiconstraint_retrieval.py` | Figure 4 |
| `figures5_6_spatial_and_cross_backend.py` | Figures 5--6 and their QA audit |
| `appendix_b1_epidemic_data.py` | Figure B1 |
| `appendix_b2_cadastral_data.py` | Figure B2 |
| `appendix_c4_diagnostics.py` | Figure C4 |

Figure 1 is the final conceptual diagram and is intentionally not regenerated
from numerical data.

The plotting code for Figures 5--6 does not display every raw point. It uses the
stored independent measurements to show distributional summaries and removes
only identified machine/disk-spike observations according to the code-visible
rule. Every exclusion is written to
`experiments/revision/diagnostics/results/figure5_6_exclusion_audit.csv`, and
the figure-level checks are written to `figure5_6_qa_summary.json`.

## 4. Database configuration

The shareable template is `config/experiment_config.json`. It contains no
working password and no local Neo4j store path.

For Neo4j, the preferred variables are:

```powershell
$env:NEO4J_URI = "bolt://localhost:7687"
$env:NEO4J_USER = "neo4j"
$env:NEO4J_PASSWORD = "<your-password>"
$env:NEO4J_DATABASE = "bench-db"
# Optional, only when measuring physical store size:
$env:NEO4J_DB_PARENT = "<path-to-Neo4j-databases-directory>"
```

For PostGIS:

```powershell
$env:POSTGIS_HOST = "localhost"
$env:POSTGIS_PORT = "5432"
$env:POSTGIS_DB = "postgis"
$env:POSTGIS_USER = "postgres"
$env:POSTGIS_PASSWORD = "<your-password>"
```

Equivalent environment-variable syntax may be used on macOS/Linux. Command-line
options override defaults. Do not commit a local password; if a persistent
configuration is needed, copy the template to
`config/experiment_config.local.json`, which is ignored by Git.

### Database isolation and storage measurement

The graph experiments can measure physical Neo4j store growth when
`NEO4J_DB_PARENT`/`--db-parent` identifies the local database-store parent. The
path is installation-specific and therefore is not included in this
repository. Query-latency and graph-size measurements can still run when that
optional physical-store path is omitted.

## 5. Baseline synthetic experiments (G1--G4)

The original benchmark varies entity scale (G1), attribute volatility (G2),
relationship volatility (G3), and dynamic-property density (G4). Its
configuration, workload, runner, and result file are colocated:

```text
experiments/baseline/
  run_synthetic_g1_g4.py
  queries.json
  results/synthetic_g1_g4_results.json
  profiles/
```

Run the complete configured workload:

```bash
python experiments/baseline/run_synthetic_g1_g4.py
```

Useful options:

```bash
python experiments/baseline/run_synthetic_g1_g4.py \
  --config config/experiment_config.json \
  --output experiments/baseline/results/synthetic_g1_g4_results.json
```

The committed configuration records 500 sampled tuples per query, one warm-up,
and five measured query executions. The result file retains the independent
latency samples used by Figures 2--4 and C1--C3.

## 6. Revision experiment: controlled spatial topology (G5)

G5 holds the synthetic entity population and change process constant while
varying the spatial neighborhood structure (degree 2, 4, and 8).

```bash
python experiments/postgis/synthetic_g5/run.py
```

The default run uses a 100-by-100 grid, seed 42, one warm-up, and 30 measured
executions per query:

```bash
python experiments/postgis/synthetic_g5/run.py \
  --topologies degree2 degree4 degree8 \
  --runs 30 \
  --warmups 1
```

Outputs:

- `experiments/revision/synthetic_g5/results/synthetic_g5_results.json`
- `experiments/revision/synthetic_g5/results/synthetic_g5_summary.csv`
- `experiments/revision/synthetic_g5/results/resolved_queries/`

## 7. Case studies

### 7.1 Epidemic-contact case

Analysis-ready facts and queries are included:

```bash
python case_study/infection/scripts/run_experiment.py
```

The archived result file is:

`case_study/infection/results/experiment_results.json`

To load one representation without running the full benchmark:

```bash
python case_study/infection/scripts/import_infection_data.py --model A
```

Replace `A` with `B` or `C` for SVM or PAM.

### 7.2 Baseline cadastral case

```bash
python case_study/cadastral/scripts/run_experiment.py
```

The archived result file is:

`case_study/cadastral/results/experiment_results.json`

To load one representation only:

```bash
python case_study/cadastral/scripts/import_cadastral_data.py --model A
```

### 7.3 Enhanced cadastral adjacency experiment

The enhanced facts, adjacency edges, validation summary, resolved queries, and
measured Neo4j results are included. Therefore, reviewers do not need raw
MapPLUTO to inspect or plot the reported result.

To rebuild the 2020 adjacency artifacts from the raw 2020 shapefile:

```bash
python experiments/postgis/cadastral_neo4j/generate_adjacency.py
```

Then run enhanced Q3--Q5:

```bash
python experiments/postgis/cadastral_neo4j/run.py
```

Outputs:

- `experiments/revision/cadastral_neo4j/resolved_queries.json`
- `experiments/revision/cadastral_neo4j/results/neo4j_cadastral_results.json`
- `experiments/revision/cadastral_neo4j/results/run_metadata.json`

## 8. Revision experiment: independent PostGIS control

This experiment builds an AMA-like table with JSONB histories, an SVM-like
annual-snapshot table, and a 2020 PostGIS geometry table. It measures
server-side execution time using `EXPLAIN ANALYZE` JSON.

Requirements:

- PostgreSQL with the PostGIS extension;
- `psql` and `shp2pgsql` available on `PATH`, or supplied with `--psql` and
  `--shp2pgsql`;
- the local 2020 MapPLUTO shapefile for a full geometry import.

Full preparation and measurement:

```bash
python experiments/postgis/postgis/run.py
```

If the tables have already been prepared:

```bash
python experiments/postgis/postgis/run.py \
  --skip-prepare \
  --runs 30 \
  --warmups 1
```

The maintained SQL definitions are under `experiments/revision/postgis/sql/`.
The archived measurement is
`experiments/revision/postgis/results/postgis_results.json`.

## 9. Diagnostic evidence

Property-history statistics can be rebuilt without Neo4j:

```bash
python experiments/postgis/diagnostics/run.py --skip-neo4j
```

To also regenerate Neo4j query-profile/count evidence, supply Neo4j credentials
and omit `--skip-neo4j`:

```bash
python experiments/postgis/diagnostics/run.py
```

Diagnostic outputs are stored only under
`experiments/revision/diagnostics/results/`. These files support Figure C4 and
the mechanism interpretation; they are not alternative manuscript figures.

## 10. Cadastral data and MapPLUTO

The complete 2011--2020 MapPLUTO source collection is intentionally excluded
from Git because of its size. The following compact or processed artifacts are
included:

- `final_manhattan_facts.csv`;
- `final_manhattan_facts_with_adjacency_2020.csv`;
- `adjacency_2020_edges.csv`;
- `results/adjacency_2020_summary.json`;
- `data/derived/parcel_centroids_with_change_count.*`.

These files are sufficient to inspect the transformation, rerun the enhanced
Neo4j workload, and regenerate Figure B2. A full raw-data rebuild expects annual
releases under:

```text
case_study/cadastral/data/MapPLUTO_Data/<year>/
```

See `case_study/cadastral/data/MapPLUTO_Data/README.md`. Removing local annual
directories does not remove any precomputed experimental evidence.

## 11. Result semantics and overwrite policy

- JSON result files retain raw independent latency measurements together with
  median and tail summaries where recorded by the runner.
- The manuscript emphasizes medians for the comparative claims; retaining P95,
  P99, and maximum values in data files or distribution panels does not change
  that reporting choice.
- All intervals follow the temporal semantics implemented in the query
  definitions. Consult the stored query JSON/SQL rather than reconstructing a
  query from a figure label.
- Database runners overwrite their default output files. Copy the included
  result file before rerunning if the archived measurements must be preserved.
- Figure scripts overwrite matching figure files but do not modify measurement
  inputs.

## 12. Troubleshooting

- **`python` is not found:** install Python 3.10+ and reopen the terminal, or
  invoke the platform-specific Python launcher.
- **Neo4j authentication fails:** set `NEO4J_PASSWORD`; the checked-in
  `change-me` value is deliberately nonfunctional.
- **Storage is reported as unavailable:** provide the installation-specific
  Neo4j database parent path. This affects physical-store measurement, not
  query execution.
- **`psql`/`shp2pgsql` is not found:** add the PostgreSQL binary directory to
  `PATH` or pass explicit executable paths.
- **Raw MapPLUTO is absent:** use the included processed evidence for figures
  and Neo4j experiments, or download only the annual release required by the
  raw-data step being rerun.
