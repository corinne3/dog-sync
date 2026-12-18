-- Brique 4 — Profils de chiens : k-means dans BigQuery ML
-- TRANSFORM : le prétraitement est enregistré DANS le modèle (log des distances).
-- BigQuery ML standardise ensuite chaque variable (moyenne 0, écart-type 1).
CREATE OR REPLACE MODEL `{ds}.kmeans_k{k}`
TRANSFORM (
  LN(dist_walk_m + 0.1)   AS log_dist_walk,
  LN(dist_static_m + 0.1) AS log_dist_static,
  share_1m_walk,
  speed_ratio_fast,
  best_lag_s,
  best_corr,
  gaze_share,
  latency_observed_rate
)
OPTIONS (
  model_type = 'KMEANS',
  num_clusters = {k},
  kmeans_init_method = 'KMEANS++',
  standardize_features = TRUE
) AS
SELECT dist_walk_m, dist_static_m, share_1m_walk, speed_ratio_fast,
       best_lag_s, best_corr, gaze_share, latency_observed_rate
FROM `{ds}.dog_features`;
