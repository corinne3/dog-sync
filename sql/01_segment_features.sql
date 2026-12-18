-- Brique 3 — Indicateurs par segment (chien x partenaire x condition de vitesse)
CREATE OR REPLACE TABLE `{ds}.segment_features` AS
SELECT
  study, dog_uid, partner, speed_cond,
  COUNT(*)                                      AS n_points,
  APPROX_QUANTILES(distance_m, 2)[OFFSET(1)]    AS dist_median_m,
  STDDEV(distance_m)                            AS dist_sd_m,
  AVG(IF(distance_m < 1, 1, 0))                 AS share_within_1m_gps,
  AVG(dog_speed)                                AS dog_speed_mean,
  AVG(partner_speed)                            AS partner_speed_mean,
  AVG(speed_diff)                               AS speed_diff_mean
FROM `{ds}.gps_timeseries`
GROUP BY study, dog_uid, partner, speed_cond;
