# Dog-Sync — Architecture dossier

*Author: Corinne Bergès · December 2026 · French version: [ARCHITECTURE.fr.md](ARCHITECTURE.fr.md)*

## 1. Purpose and constraints

**Goal.** Re-analyse published GPS data on dog–human locomotor synchronization (Lamontagne et al., 120 dogs) with time-series and ML methods, and turn the results into an owner-facing tool that needs no sensor.

**Two objectives, one pipeline.**
1. Learning: cross-correlation, hidden Markov models, clustering, dog-level validation, explainability.
2. A real, honest *deployed on Google Cloud* project.

**Constraints that shaped every decision.**

| Constraint | Consequence |
|---|---|
| Zero budget, no credit card | BigQuery **sandbox**; **Firebase Hosting** (Spark plan) instead of Cloud Run |
| Windows laptop, 8 GB RAM, CPU only | Small data, runs of seconds; HMM and SHAP written in NumPy, no heavy dependency |
| Research data without an explicit licence (private OSF projects) | Raw data never published; synthetic twin data for the public repo; apps read aggregated statistics only |
| Results must be trustworthy on 120 dogs | Every method validated on synthetic data with known truth; dog-level validation; effect sizes and limits stated |

## 2. Data

| Study | Dogs | Design | Series | Extra |
|---|---|---|---|---|
| 2023 (*Animal Cognition*) | 60 (30 shepherds, 30 molossoids) | owner alone **or** owner + 2 people (between dogs) | 3 × 15 s (static / slow / fast) | gaze, time within 1 m, latencies |
| 2024 (*Animal Behaviour*) | 40 | owner alone **or** owner + 4 people | 3 × 15 s | group surface, group separation, second observer |
| 2025 (*Animals*) | 20 | familiar dog **and** familiar human (within dog) | ~5 min free walk each | partner's gaze, body alignment, second observer |

GPS at 4 Hz: partner speed, dog speed, distance (no x/y coordinates, so “ahead / behind” is not observable).

## 3. Pipeline

![Pipeline](pipeline.svg)

### 3.1 Harmonization and quality (`src/harmonize.py`)
- Three formats (semicolon CSV with decimal commas; Excel with GPS clock times `hhmmss.ss`) → **6 tables with one schema**: `dogs`, `gps_timeseries`, `behaviour`, `latency`, `group_surface_2024`, `group_separation_2024`.
- Unique key `dog_uid = <study>_<id>` (otherwise “Dog1” collides across studies).
- Condition order is recovered from GPS time; check: the 120 transitions of the 2023 latency file match the GPS order exactly.
- Missing latencies are **kept as information** (“no detectable reaction”), never imputed.
- Automatic quality report: segment lengths, time step (100% at 0.25 s), speeds > 10 m/s, unusual segments (e.g. one dog with 27 s static and 2 s fast) — flagged, not deleted.

### 3.2 Synthetic twin data (`src/make_synthetic.py`)
- 120 simulated dogs, **same tables and columns** as the real ones (checked automatically).
- Hidden truth: 3 profiles (close & synchronous / distant & synchronous / explorer) with known lag; a 2-state Markov chain (follow / explore) at each time step.
- Hand-set parameters tuned only to global orders of magnitude (median distances), never to individual values.
- Two uses: a public repo that runs end to end, and **validation of every method against known truth**.

### 3.3 Warehouse and SQL features (`src/bq_pipeline.py`, `sql/01–03`)
- Load with `load_table_from_dataframe` (`WRITE_TRUNCATE`), location EU; two datasets: `dog_sync` (real, private) and `dog_sync_synth`.
- Sandbox limits respected: no DML, only load jobs and `CREATE OR REPLACE TABLE … AS SELECT`.
- **Cross-correlation in SQL**: integer time index, self-join on `i + k` for k = 0…16 (0–4 s), `CORR()` per dog and lag, `ROW_NUMBER()` to keep the best lag.
- `dog_features`: one row per dog (walking/static distance, share within 1 m, speed ratio, lag, correlation, gaze share, share of observed latencies).
- Cost: ~8 MB processed per run.

### 3.4 In-warehouse ML (`sql/04–07`)
- **k-means** for k = 2…5 with `TRANSFORM` (log distances stored in the model) and standardization; k chosen by the **Davies-Bouldin index**.
- **Logistic regression** “is the dog's reaction detectable?” with a **custom dog-level split** (`MOD(ABS(FARM_FINGERPRINT(dog_uid)), 5) = 0` → ~20% of dogs in test), `auto_class_weights`, and `ML.GLOBAL_EXPLAIN`.
- Why in BigQuery ML: no data movement, SQL-only, reproducible; the same pattern scales to millions of rows.

### 3.5 Advanced analytics in Python (`src/analysis.py`, ~20 s on CPU)
- **Automatic lag detection**: speed levels before/after each imposed change, mid-level crossing time of human and dog; compared with both human observers (agreement, Cohen's κ, bias, Spearman).
- **Gaussian HMM** (diagonal covariances, scaled forward–backward, Baum–Welch, Viterbi) written in NumPy; features: dog speed, log distance, speed difference; k by BIC, capped at 3 for interpretability; states **named from their own medians** (not pre-labelled).
- **Within-dog comparisons** (2025): paired Wilcoxon tests, familiar dog vs familiar human.
- **Detectability model**: gradient boosting with **GroupKFold by dog** (10 folds), compared with a transition-type-only baseline; **exact Shapley values** over feature groups (all 2⁹ coalitions, interventional, additivity checked to 1e-15).

### 3.6 Owner questionnaire (`src/questionnaire.py`)
- `reference.json` (6 KB): percentile grids, answer shares, pattern centres — **no per-dog rows**.
- Each answer is placed on the distribution of studied dogs (ties resolved at the middle of the tied block, identical rule in Python and JavaScript).
- Closest pattern uses only what an owner can estimate (walking distance, stopping distance, reaction time) in standardized space; patterns with fewer than 3 dogs are excluded; clear differences are shown.

### 3.7 Delivery
- **Static app on Firebase Hosting (deployed):** `web/index.html` + `web/app.js` + `web/data.json` (7 KB). No server, no cookie, no data collected. https://dog-sync-518117.web.app/
- **Dynamic app (ready for Cloud Run):** `app/engine.py` (pure Python, tested against the JS output) + `app/streamlit_app.py`; `Dockerfile`; `.gcloudignore` / `.dockerignore` exclude `data/` and `results/` from any cloud build.

## 4. Key decisions and alternatives

| Decision | Alternative considered | Why |
|---|---|---|
| Firebase Hosting (static) | Cloud Run (Streamlit) | Cloud Run requires a billing account; the questionnaire logic is light enough to run in the browser. Streamlit + Docker kept, ready to deploy. |
| HMM and SHAP in NumPy | `hmmlearn`, `shap` | No extra dependency, transparent maths, fast on this volume; SHAP exact rather than approximate. |
| Synthetic twin data | Publishing the raw data | No licence on the source projects; synthetic data make the repo runnable and validate the methods. |
| Dog-level splits everywhere | Random row splits | Two transitions of the same dog in train and test would leak. |
| States/patterns named from data | Fixed labels | A fixed label (“stopped, close”) was wrong on real data (state at 8 m): names are now derived from medians. |
| k capped at 3 (HMM) and atypical patterns removed | BIC / Davies-Bouldin optimum | Interpretability with 20 and 100 dogs; a 1-dog cluster is an outlier, not a profile. |

## 5. Validation strategy

| Method | Check on synthetic data (known truth) | Check on real data |
|---|---|---|
| Cross-correlation (SQL) | exact lag for 74% of dogs; exact median per profile | identical results in SQL and Python |
| k-means (BQML) | k = 3 found; ARI = 0.51 (explorers recovered, close/distant mixed) | weak separation → reported as patterns, not types |
| Logistic regression (BQML) | top driver = transition type (the simulated rule); spurious “study” importance revealed | AUC 0.68 on 17 unseen dogs |
| Lag detection | mean error 0.5 s vs true lag | κ 0.24–0.60 vs observers (κ = 1.0 between observers) |
| HMM | 85% of time steps in the right hidden state | states interpretable; within-dog differences tested |
| SHAP | additivity exact | read as leads (AUC ≈ 0.6) |

## 6. Security, privacy, cost

- Raw data stay on the laptop and in the private BigQuery dataset; `.gitignore`, `.gcloudignore`, `.dockerignore` exclude `data/` and `results/`.
- Published artefacts: code, synthetic generator, aggregated statistics with full citation of the source articles.
- Cost: **0 €** (BigQuery sandbox: 10 GB storage, 1 TB query/month; Firebase Spark). Sandbox tables expire after 60 days: re-run `bq_pipeline.py` to recreate them.

## 7. Limits

- 120 dogs; 15-second walks in 2023/2024; one study per design.
- Group vs alone is a between-dog comparison: no within-dog group effect.
- No x/y coordinates: walking ahead vs behind cannot be measured.
- The questionnaire places an impression from memory, not a measurement; it does not measure attachment.

## 8. Next steps

- Measure one dog (Tobie) with two low-cost RTK GNSS receivers (Centipede network) and a collar accelerometer: compare owner answers with measurements; add x/y and gaits.
- Deploy the Streamlit version on Cloud Run when a billing account is available.
- Add the 2024 group-separation data (who the dog follows) to the questionnaire.

## 9. Runbook

```bash
python src/harmonize.py                                   # data/raw → data/clean (+ quality report)
python src/make_synthetic.py                              # data/synthetic
python src/bq_pipeline.py --source clean --step all       # BigQuery + BigQuery ML (2–4 min)
python src/analysis.py --source clean                     # HMM, lags, SHAP (~20 s)
python src/questionnaire.py --source clean --build --tobie
python src/build_web.py --source clean                    # web/data.json (aggregated)
firebase deploy --only hosting                            # https://dog-sync-518117.web.app/
```
