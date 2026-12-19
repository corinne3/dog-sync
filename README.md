# Dog-Sync — how does your dog walk with you?

**Live app:** https://dog-sync-518117.web.app/ · Independent analysis of published GPS data from **120 dogs** (Lamontagne et al.)

Dogs adjust their walking to their human: they speed up, slow down and stop with them. Angélique Lamontagne and colleagues measured this *locomotor synchronization* with GPS (4 samples per second) in three studies. This project re-analyses their data with time-series and machine-learning methods on **Google Cloud (BigQuery, BigQuery ML)**, and turns the results into a tool: owners answer 8 questions and see where their dog stands among the dogs studied — no sensor needed.

![Pipeline](docs/pipeline.svg)

## What came out of it

| Finding | Method | Result |
|---|---|---|
| Dogs follow their partner with a lag of about one second | Speed cross-correlation, in SQL (BigQuery) | median 1.25 s (2023) · 1.38 s (2024) · 0.5 s with a familiar dog vs 0.75 s with a familiar human (2025, not significant) |
| The same dog stays ~3× closer to a familiar dog than to a familiar human | Paired Wilcoxon test, 20 dogs compared with themselves | 1.5 m vs 4.6 m, p = 0.002 |
| Three ways of walking, hidden in the GPS signal | Gaussian HMM (written from scratch in NumPy) on 5-min walks | “walking, close” 54% of the time with a dog vs ~32% with a human; “stopped, far” (sniffing) 27% vs 44% |
| No dog “types”, rather loose patterns | k-means in BigQuery ML | Davies-Bouldin ≈ 1.6 (vs ≈ 1.0 on synthetic data with real profiles); 3 patterns + 1 atypical dog |
| Detecting the dog's reaction from GPS speed alone is not yet at human level | Change detection vs two human observers | Cohen's κ = 0.24–0.60 vs 1.0 between the observers (who also used video) |
| What makes a reaction detectable | Gradient boosting + exact SHAP, dog-level cross-validation | AUC ≈ 0.6 only; distance at the moment of the change ranks first |

Every method was **first validated on synthetic dogs** whose hidden profiles and states are known (the HMM recovers the true state 85% of the time; the cross-correlation recovers the exact lag for 74% of dogs).

## Architecture

| Layer | What | Where |
|---|---|---|
| Ingestion & quality | Harmonize 3 studies (CSV/Excel) into 6 tables, quality report | `src/harmonize.py` |
| Synthetic data | 120 simulated dogs with known hidden truth, same schema | `src/make_synthetic.py` |
| Warehouse & features | BigQuery tables, SQL features incl. cross-correlation | `src/bq_pipeline.py`, `sql/01–03` |
| In-warehouse ML | BigQuery ML k-means (with `TRANSFORM`), logistic regression with dog-level split and `ML.GLOBAL_EXPLAIN` | `sql/04–07` |
| Advanced analytics | HMM, automatic lag detection, paired tests, exact SHAP | `src/analysis.py` |
| Owner questionnaire | Percentiles, closest pattern, limits | `src/questionnaire.py` |
| Static app (deployed) | HTML/JS on **Firebase Hosting**, aggregated statistics only | `web/` |
| Dynamic app (ready) | **Streamlit**, containerised for **Cloud Run** | `app/`, `Dockerfile` |

Full design notes: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (French: [docs/ARCHITECTURE.fr.md](docs/ARCHITECTURE.fr.md)).

## Run it yourself (on synthetic data)

The research data are not redistributed here (see *Data* below). Everything runs end to end on synthetic data:

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/make_synthetic.py                             # 120 synthetic dogs → data/synthetic/
python src/analysis.py --source synthetic                # HMM, lags, SHAP (~20 s, CPU)
python src/questionnaire.py --source synthetic --build --tobie
```

BigQuery (free sandbox, no credit card): `gcloud auth application-default login`, set your project ID in `src/bq_pipeline.py`, then `python src/bq_pipeline.py --source synthetic --step all`.

Apps: `python src/build_web.py --source synthetic` then `python -m http.server 8000 -d web` (static) or `streamlit run app/streamlit_app.py` (dynamic). Deploy: `firebase deploy --only hosting` (Spark plan) or `gcloud run deploy dog-sync --source . --region europe-west1` (needs billing).

## Before a live demo: recreate the BigQuery tables

The BigQuery **sandbox deletes tables 60 days after they are created**. The deployed app does not depend on them (it reads `web/data.json`), but the BigQuery datasets do. Before showing BigQuery or BigQuery ML live, recreate everything (2–4 minutes, free):

```bash
gcloud auth application-default login          # only if the login has expired
python src/bq_pipeline.py --source clean --step all
```

## Data

The GPS and behaviour data come from the OSF projects linked in the data-availability statements of the articles below. They are **not included** in this repository; only code, synthetic data generators and aggregated statistics (percentiles, shares, medians) are published.

- Lamontagne A., Legou T., Rauchbauer B., Grosbras M.-H., Fabre F., Gaunet F. (2023). Behavioural synchronization and social referencing of dogs and humans: walking in dyad vs in group. *Animal Cognition*, 26(3), 1021–1034. [doi:10.1007/s10071-023-01750-9](https://doi.org/10.1007/s10071-023-01750-9)
- Lamontagne A., Legou T., Bedossa T., Gaunet F. (2025). Social modulation of dogs' behavioural synchronization with humans: effect of number of people and owner's presence. *Animal Behaviour*, 219, 123019. [doi:10.1016/j.anbehav.2024.10.033](https://doi.org/10.1016/j.anbehav.2024.10.033)
- Lamontagne A. et al. (2025). Familiar Dog or Familiar Person: Who Do Pet Dogs Best Synchronize with? *Animals*, 15, 505. [doi:10.3390/ani15040505](https://doi.org/10.3390/ani15040505)
- Lamontagne A. (2021). *Étude expérimentale de la synchronisation locomotrice du chien sur l'homme.* Veterinary thesis, Toulouse. [dumas-04050785](https://dumas.ccsd.cnrs.fr/dumas-04050785v1)

This is an independent analysis by Corinne Bergès, not affiliated with the authors or their institutions; interpretations are my own.

## Limits

- 120 dogs in total, and short walks (15 s per condition in 2023/2024): results are exploratory.
- The questionnaire places an owner's *impression*, not a measurement, and measures neither attachment nor the quality of the relationship.
- Dogs were tested either alone with their owner or in a group, never both: group effects within the same dog cannot be estimated.

## Licence

Code: MIT (see `LICENSE`). The research data belong to their authors and are not covered by this licence.
