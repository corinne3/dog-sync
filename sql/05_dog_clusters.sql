-- Brique 4 — Profil attribué à chaque chien avec le modèle retenu
CREATE OR REPLACE TABLE `{ds}.dog_clusters` AS
SELECT dog_uid, study, setting, CENTROID_ID AS cluster,
       NEAREST_CENTROIDS_DISTANCE[OFFSET(0)].DISTANCE AS dist_to_centroid
FROM ML.PREDICT(MODEL `{ds}.kmeans_k{k}`, (SELECT * FROM `{ds}.dog_features`));
