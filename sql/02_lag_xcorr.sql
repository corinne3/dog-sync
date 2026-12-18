-- Brique 3 — Corrélation croisée en SQL : de combien le chien est-il en retard sur l'humain ?
-- Pour chaque décalage k (0 à 16 pas de 0,25 s = 0 à 4 s), on corrèle la vitesse de
-- l'humain à l'instant i avec celle du chien à l'instant i + k. Le meilleur k = le retard.
CREATE OR REPLACE TABLE `{ds}.lag_xcorr` AS
WITH ts AS (
  SELECT dog_uid, partner,
         CAST(ROUND(t_s * 4) AS INT64) AS i,          -- index entier du pas de temps
         partner_speed, dog_speed
  FROM `{ds}.gps_timeseries`
  WHERE partner_speed IS NOT NULL AND dog_speed IS NOT NULL
),
pairs AS (
  SELECT h.dog_uid, h.partner, k, h.partner_speed AS x, d.dog_speed AS y
  FROM ts AS h
  CROSS JOIN UNNEST(GENERATE_ARRAY(0, 16)) AS k
  JOIN ts AS d
    ON d.dog_uid = h.dog_uid AND d.partner = h.partner AND d.i = h.i + k
),
corr AS (
  SELECT dog_uid, partner, k, k * 0.25 AS lag_s, CORR(x, y) AS r, COUNT(*) AS n_pairs
  FROM pairs
  GROUP BY dog_uid, partner, k
)
SELECT *,
  ROW_NUMBER() OVER (PARTITION BY dog_uid, partner ORDER BY r DESC) = 1 AS is_best
FROM corr;
