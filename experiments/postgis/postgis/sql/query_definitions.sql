-- Q3_MultiConstraint / AMA
SELECT a.bbl
            FROM cad_ama a
            WHERE EXISTS (
                SELECT 1 FROM jsonb_array_elements(a.assess_tot_hist) h
                WHERE (h->>'start')::int <= 2020
                  AND COALESCE(h->>'end', '9999')::int >= 2020
                  AND (h->>'value')::numeric > 3284099
            )
            AND EXISTS (
                SELECT 1 FROM jsonb_array_elements(a.landuse_hist) h
                WHERE (h->>'start')::int <= 2020
                  AND COALESCE(h->>'end', '9999')::int >= 2020
                  AND h->>'value' = '4'
            )
            LIMIT 100;

-- Q3_MultiConstraint / SVM
SELECT bbl
            FROM cad_svm
            WHERE year = 2020
              AND assess_tot > 3284099
              AND landuse = '4'
            LIMIT 100;

-- Q4_SpatialAdjacencyAttribute / AMA
WITH target AS (
                SELECT geom FROM parcel_geom_2020 WHERE bbl = '1000160003'
            )
            SELECT a.bbl
            FROM target t
            JOIN parcel_geom_2020 g ON ST_Touches(g.geom, t.geom)
            JOIN cad_ama a ON a.bbl = g.bbl
            WHERE EXISTS (
                SELECT 1 FROM jsonb_array_elements(a.assess_tot_hist) h
                WHERE (h->>'start')::int <= 2020
                  AND COALESCE(h->>'end', '9999')::int >= 2020
                  AND (h->>'value')::numeric > 3284099
            )
            AND EXISTS (
                SELECT 1 FROM jsonb_array_elements(a.landuse_hist) h
                WHERE (h->>'start')::int <= 2020
                  AND COALESCE(h->>'end', '9999')::int >= 2020
                  AND h->>'value' = '4'
            )
            LIMIT 100;

-- Q4_SpatialAdjacencyAttribute / SVM
WITH target AS (
                SELECT geom FROM parcel_geom_2020 WHERE bbl = '1000160003'
            )
            SELECT s.bbl
            FROM target t
            JOIN parcel_geom_2020 g ON ST_Touches(g.geom, t.geom)
            JOIN cad_svm s ON s.bbl = g.bbl
            WHERE s.year = 2020
              AND s.assess_tot > 3284099
              AND s.landuse = '4'
            LIMIT 100;

-- Q5_SpatialNeighborHistory / AMA
WITH target AS (
                SELECT geom FROM parcel_geom_2020 WHERE bbl = '1000160003'
            ),
            neighbors AS (
                SELECT g.bbl
                FROM target t
                JOIN parcel_geom_2020 g ON ST_Touches(g.geom, t.geom)
            )
            SELECT a.bbl, h->>'value' AS assess_tot, (h->>'start')::int AS start_year
            FROM neighbors n
            JOIN cad_ama a ON a.bbl = n.bbl
            CROSS JOIN LATERAL jsonb_array_elements(a.assess_tot_hist) h
            WHERE (h->>'start')::int BETWEEN 2011 AND 2020
            ORDER BY a.bbl, start_year
            LIMIT 500;

-- Q5_SpatialNeighborHistory / SVM
WITH target AS (
                SELECT geom FROM parcel_geom_2020 WHERE bbl = '1000160003'
            ),
            neighbors AS (
                SELECT g.bbl
                FROM target t
                JOIN parcel_geom_2020 g ON ST_Touches(g.geom, t.geom)
            )
            SELECT s.bbl, s.assess_tot, s.year AS start_year
            FROM neighbors n
            JOIN cad_svm s ON s.bbl = n.bbl
            WHERE s.year BETWEEN 2011 AND 2020
              AND s.assess_tot IS NOT NULL
            ORDER BY s.bbl, s.year
            LIMIT 500;
