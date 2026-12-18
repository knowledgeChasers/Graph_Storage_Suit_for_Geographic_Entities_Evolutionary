# MapPLUTO source data

The annual MapPLUTO source archives used to construct the cadastral case study
are not distributed through this repository because the complete collection is
too large for GitHub.

The repository instead includes the processed, analysis-ready files required
to reproduce the reported database experiments and figures:

- `../final_manhattan_facts.csv`
- `../final_manhattan_facts_with_adjacency_2020.csv`
- `../adjacency_2020_edges.csv`
- `../derived/parcel_centroids_with_change_count.*`

The year-specific subdirectories under this directory are local source-data
locations used by the cadastral ETL and adjacency-generation scripts. Download
the corresponding annual Manhattan MapPLUTO releases from NYC Department of
City Planning only when rerunning the complete raw-data preparation workflow.
Keep each release in a directory named by year (`2011`, ..., `2020`).

These raw directories are intentionally ignored by Git. Removing local annual
directories therefore does not affect the precomputed reproducibility package.
