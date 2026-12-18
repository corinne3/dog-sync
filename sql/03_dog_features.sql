-- Brique 3 — Une ligne par chien (études 2023 et 2024 : même protocole arrêt / lente / rapide)
CREATE OR REPLACE TABLE `{ds}.dog_features` AS
WITH seg AS (
  SELECT * FROM `{ds}.segment_features` WHERE study IN (2023, 2024)
),
walk AS (
  SELECT dog_uid,
    AVG(IF(speed_cond IN ('slow', 'fast'), dist_median_m, NULL))          AS dist_walk_m,
    MAX(IF(speed_cond = 'static', dist_median_m, NULL))                   AS dist_static_m,
    AVG(IF(speed_cond IN ('slow', 'fast'), share_within_1m_gps, NULL))    AS share_1m_walk,
    MAX(IF(speed_cond = 'fast',
           SAFE_DIVIDE(dog_speed_mean, partner_speed_mean), NULL))        AS speed_ratio_fast
  FROM seg
  GROUP BY dog_uid
),
lag AS (
  SELECT dog_uid, lag_s AS best_lag_s, r AS best_corr
  FROM `{ds}.lag_xcorr`
  WHERE is_best AND partner = 'owner'
),
gaze AS (   -- part du temps passé à regarder l'humain (segments de 15 s)
  SELECT dog_uid, AVG(gaze_partner_s) / 15 AS gaze_share
  FROM `{ds}.behaviour`
  WHERE judge = 1 AND study IN (2023, 2024)
  GROUP BY dog_uid
),
lat AS (
  SELECT dog_uid,
    AVG(IF(latency_observed, 1, 0)) AS latency_observed_rate,
    AVG(latency_s)                  AS latency_mean_s
  FROM `{ds}.latency`
  WHERE judge = 1
  GROUP BY dog_uid
)
SELECT
  d.study, d.dog_uid, d.setting, d.sex, d.age_years, d.breed_group,
  w.dist_walk_m, w.dist_static_m, w.share_1m_walk, w.speed_ratio_fast,
  l.best_lag_s, l.best_corr, g.gaze_share,
  t.latency_observed_rate, t.latency_mean_s
FROM `{ds}.dogs` AS d
JOIN walk AS w USING (dog_uid)
LEFT JOIN lag  AS l USING (dog_uid)
LEFT JOIN gaze AS g USING (dog_uid)
LEFT JOIN lat  AS t USING (dog_uid)
WHERE d.study IN (2023, 2024);
