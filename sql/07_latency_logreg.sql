-- Brique 4 — Régression logistique (données préparées par 06_latency_data.sql)
CREATE OR REPLACE MODEL `{ds}.latency_logreg`
OPTIONS (
  model_type = 'LOGISTIC_REG',
  input_label_cols = ['latency_observed'],
  data_split_method = 'CUSTOM',
  data_split_col = 'is_eval',
  auto_class_weights = TRUE,
  enable_global_explain = TRUE
) AS
SELECT * EXCEPT (dog_uid)
FROM `{ds}.latency_model_data`;
