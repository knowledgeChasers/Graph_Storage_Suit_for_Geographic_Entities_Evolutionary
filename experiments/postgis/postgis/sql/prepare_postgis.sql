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

\copy cad_ama (bbl, assess_tot_hist, landuse_hist) FROM 'experiments/postgis/postgis/data/cad_ama.csv' WITH (FORMAT csv, HEADER true)
\copy cad_svm (bbl, year, assess_tot, landuse) FROM 'experiments/postgis/postgis/data/cad_svm.csv' WITH (FORMAT csv, HEADER true)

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
