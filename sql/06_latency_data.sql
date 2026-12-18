-- Brique 4 — Le chien réagit-il de façon détectable à un changement de vitesse ?
-- Régression logistique BigQuery ML, avec VALIDATION PAR CHIEN :
-- un chien entier (ses 2 transitions) est soit dans l'apprentissage, soit dans le test,
-- grâce à un hachage de son identifiant (≈ 20 % des chiens en test).
CREATE OR REPLACE TABLE `{ds}.latency_model_data` AS
SELECT
  l.dog_uid,
  CAST(l.study AS STRING) AS study,
  l.transition_type,
  l.change_index,
  d.setting,
  f.dist_walk_m, f.dist_static_m, f.best_lag_s, f.best_corr, f.gaze_share,
  l.latency_observed,
  MOD(ABS(FARM_FINGERPRINT(l.dog_uid)), 5) = 0 AS is_eval
FROM `{ds}.latency` AS l
JOIN `{ds}.dog_features` AS f USING (dog_uid)
JOIN `{ds}.dogs` AS d USING (dog_uid)
WHERE l.judge = 1;
