"""
Briques 3 et 4 — Pipeline BigQuery + BigQuery ML

Étapes :
  load      charge les 6 tables CSV dans BigQuery (+ la « vérité » si données synthétiques)
  features  indicateurs SQL : par segment, corrélation croisée (retard), par chien
  models    BigQuery ML : k-means pour k = 2..5, profil de chaque chien, régression logistique
  all       les trois à la suite

Exemples (depuis la racine du projet) :
    python src/bq_pipeline.py --source synthetic --step all      # d'abord sur les synthétiques
    python src/bq_pipeline.py --source clean --step all          # puis sur les vraies données
    python src/bq_pipeline.py --source clean --step all --dry-run  # vérifie le SQL sans rien exécuter

Prérequis (une seule fois) :
    gcloud auth application-default login
"""

import argparse
import sys
import warnings
from pathlib import Path

import pandas as pd
from google.api_core.exceptions import BadRequest, Forbidden
from google.cloud import bigquery

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message="BigQuery Storage module not found")

ROOT = Path(__file__).resolve().parents[1]
SQL = ROOT / "sql"

PROJECT = "dog-sync-518117"
LOCATION = "EU"
TABLES = ["dogs", "gps_timeseries", "behaviour", "latency",
          "group_surface_2024", "group_separation_2024"]
K_RANGE = range(2, 6)


# ---------------------------------------------------------------------------
# Outils
# ---------------------------------------------------------------------------

def sql(name: str, **kw) -> str:
    return (SQL / name).read_text(encoding="utf-8").format(**kw)


def run(client: bigquery.Client, query: str, label: str, dry: bool) -> None:
    cfg = bigquery.QueryJobConfig(dry_run=dry, use_query_cache=False)
    try:
        job = client.query(query, job_config=cfg, location=LOCATION)
        if dry:
            print(f"  [dry-run OK] {label}  ({job.total_bytes_processed / 1e6:.2f} Mo à traiter)")
        else:
            job.result()
            mb = (job.total_bytes_processed or 0) / 1e6
            print(f"  ✔ {label}  ({mb:.2f} Mo traités)")
    except (BadRequest, Forbidden) as e:
        msg = str(e)
        if "billingNotEnabled" in msg or "billing" in msg.lower():
            sys.exit(f"\n✘ {label} : fonction non autorisée dans le bac à sable "
                     f"(facturation requise).\n  Détail : {msg[:300]}\n"
                     "  → Il faudra lier un compte de facturation (prévu pour Cloud Run).")
        if dry and "Not found" in msg:
            print(f"  [dry-run] {label} : table pas encore créée (normal avant la 1re exécution)")
            return
        sys.exit(f"\n✘ {label}\n{msg[:800]}")


def to_df(client: bigquery.Client, query: str) -> pd.DataFrame:
    return client.query(query, location=LOCATION).to_dataframe()


# ---------------------------------------------------------------------------
# Étape 1 : chargement
# ---------------------------------------------------------------------------

def step_load(client: bigquery.Client, ds: str, data_dir: Path, synthetic: bool, dry: bool) -> None:
    print(f"\n== Chargement de {data_dir.relative_to(ROOT)} → {ds}")
    if dry:
        print("  [dry-run] chargement ignoré")
        return
    dataset = bigquery.Dataset(ds)
    dataset.location = LOCATION
    dataset.description = ("Synchronisation chien-humain (Lamontagne et al.) — "
                           + ("données SYNTHÉTIQUES" if synthetic else "données de recherche privées"))
    client.create_dataset(dataset, exists_ok=True)

    names = TABLES + (["truth_dogs"] if synthetic else [])
    for name in names:
        df = pd.read_csv(data_dir / f"{name}.csv")
        cfg = bigquery.LoadJobConfig(write_disposition="WRITE_TRUNCATE")
        client.load_table_from_dataframe(df, f"{ds}.{name}", job_config=cfg).result()
        print(f"  ✔ {name:24s} {len(df):>7d} lignes")


# ---------------------------------------------------------------------------
# Étape 2 : indicateurs SQL
# ---------------------------------------------------------------------------

def step_features(client, ds, out: Path, dry: bool) -> None:
    print("\n== Indicateurs SQL (brique 3)")
    for f in ["01_segment_features.sql", "02_lag_xcorr.sql", "03_dog_features.sql"]:
        run(client, sql(f, ds=ds), f, dry)
    if dry:
        return
    feats = to_df(client, f"SELECT * FROM `{ds}.dog_features` ORDER BY dog_uid")
    feats.to_csv(out / "dog_features.csv", index=False)
    lags = to_df(client, f"SELECT * FROM `{ds}.lag_xcorr` WHERE is_best ORDER BY dog_uid, partner")
    lags.to_csv(out / "best_lags.csv", index=False)
    print(f"\n  {len(feats)} chiens avec indicateurs. Médianes :")
    print("    " + feats.drop(columns=["study", "age_years"]).median(numeric_only=True)
               .round(2).to_string().replace("\n", "\n    "))
    print("\n  Retard médian du chien (corrélation croisée), par étude et partenaire :")
    lags["study"] = lags["dog_uid"].str[:4]
    print(lags.groupby(["study", "partner"])["lag_s"].median().to_string().replace("\n", "\n    "))


# ---------------------------------------------------------------------------
# Étape 3 : BigQuery ML
# ---------------------------------------------------------------------------

def step_models(client, ds, out: Path, synthetic: bool, dry: bool, k_chosen: int | None) -> None:
    print("\n== BigQuery ML (brique 4)")

    # --- k-means : plusieurs k, on compare l'indice de Davies-Bouldin (plus bas = mieux) ---
    for k in K_RANGE:
        run(client, sql("04_kmeans.sql", ds=ds, k=k), f"k-means k={k}", dry)
    if not dry:
        rows = []
        for k in K_RANGE:
            ev = to_df(client, f"SELECT * FROM ML.EVALUATE(MODEL `{ds}.kmeans_k{k}`)")
            ev.insert(0, "k", k)
            rows.append(ev)
        evals = pd.concat(rows, ignore_index=True)
        evals.to_csv(out / "kmeans_eval.csv", index=False)
        print("\n  Qualité des partitions (Davies-Bouldin : plus bas = groupes mieux séparés) :")
        print("    " + evals.round(3).to_string(index=False).replace("\n", "\n    "))
        best = int(evals.loc[evals["davies_bouldin_index"].idxmin(), "k"])
        k_chosen = k_chosen or best
        print(f"  → k retenu : {k_chosen} (meilleur Davies-Bouldin : k={best})")
    else:
        k_chosen = k_chosen or 3

    run(client, sql("05_dog_clusters.sql", ds=ds, k=k_chosen), f"profils (k={k_chosen})", dry)
    if not dry:
        cl = to_df(client, f"SELECT * FROM `{ds}.dog_clusters` ORDER BY dog_uid")
        cl.to_csv(out / "dog_clusters.csv", index=False)
        cent = to_df(client, f"SELECT * FROM ML.CENTROIDS(MODEL `{ds}.kmeans_k{k_chosen}`) "
                             "ORDER BY centroid_id, feature")
        cent.to_csv(out / "kmeans_centroids.csv", index=False)
        wide = cent.pivot(index="feature", columns="centroid_id", values="numerical_value")
        n = cl["cluster"].value_counts().sort_index()
        print("\n  Profils : nombre de chiens par groupe")
        print("    " + n.to_string().replace("\n", "\n    "))
        print("\n  Centres des groupes (variables après TRANSFORM, avant standardisation) :")
        print("    " + wide.round(2).to_string().replace("\n", "\n    "))
        print("\n  Profils x condition (seul / en groupe) :")
        print("    " + pd.crosstab(cl["cluster"], cl["setting"]).to_string().replace("\n", "\n    "))

        if synthetic:   # on connaît la vérité : les groupes retrouvent-ils les vrais profils ?
            truth = to_df(client, f"SELECT * FROM `{ds}.truth_dogs`")
            m = cl.merge(truth, on="dog_uid")
            print("\n  VALIDATION sur synthétiques — groupe trouvé x vrai profil :")
            print("    " + pd.crosstab(m["cluster"], m["true_profile"]).to_string()
                  .replace("\n", "\n    "))
            try:
                from sklearn.metrics import adjusted_rand_score
                ari = adjusted_rand_score(m["true_profile"], m["cluster"])
                print(f"  Indice de Rand ajusté : {ari:.2f} (1 = parfait, 0 = hasard)")
            except ImportError:
                pass

    # --- régression logistique « latence détectable » ---
    run(client, sql("06_latency_data.sql", ds=ds), "données latence", dry)
    run(client, sql("07_latency_logreg.sql", ds=ds), "régression logistique", dry)
    if dry:
        return
    ev = to_df(client, f"SELECT * FROM ML.EVALUATE(MODEL `{ds}.latency_logreg`)")
    ev.to_csv(out / "logreg_eval.csv", index=False)
    ex = to_df(client, f"SELECT * FROM ML.GLOBAL_EXPLAIN(MODEL `{ds}.latency_logreg`) "
                       "ORDER BY attribution DESC")
    ex.to_csv(out / "logreg_global_explain.csv", index=False)
    base = to_df(client, f"""
        SELECT COUNTIF(is_eval) AS n_test,
               COUNT(DISTINCT IF(is_eval, dog_uid, NULL)) AS dogs_test,
               AVG(IF(is_eval, IF(latency_observed, 1, 0), NULL)) AS share_observed_test
        FROM `{ds}.latency_model_data`""")
    b = base.iloc[0]
    print(f"\n  Test : {int(b.n_test)} transitions de {int(b.dogs_test)} chiens jamais vus à "
          f"l'apprentissage ; {b.share_observed_test:.0%} ont une latence observée "
          "(référence « toujours oui »).")
    print("  Évaluation sur ces chiens :")
    print("    " + ev.round(3).T.to_string(header=False).replace("\n", "\n    "))
    print("\n  Explicabilité (importance globale des variables) :")
    print("    " + ex.round(3).to_string(index=False).replace("\n", "\n    "))


# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--source", choices=["clean", "synthetic"], default="synthetic")
    p.add_argument("--step", choices=["load", "features", "models", "all"], default="all")
    p.add_argument("--project", default=PROJECT)
    p.add_argument("--k", type=int, default=None, help="forcer le nombre de profils")
    p.add_argument("--dry-run", action="store_true", help="vérifier le SQL sans l'exécuter")
    a = p.parse_args()

    synthetic = a.source == "synthetic"
    ds = f"{a.project}.dog_sync" + ("_synth" if synthetic else "")
    out = ROOT / "results" / a.source
    out.mkdir(parents=True, exist_ok=True)
    client = bigquery.Client(project=a.project, location=LOCATION)
    print(f"Projet {a.project} — dataset {ds} — résultats dans {out.relative_to(ROOT)}")

    if a.step in ("load", "all"):
        step_load(client, ds, ROOT / "data" / a.source, synthetic, a.dry_run)
    if a.step in ("features", "all"):
        step_features(client, ds, out, a.dry_run)
    if a.step in ("models", "all"):
        step_models(client, ds, out, synthetic, a.dry_run, a.k)
    print("\nTerminé.")


if __name__ == "__main__":
    main()
