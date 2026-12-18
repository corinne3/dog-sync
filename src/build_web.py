"""
Brique 7 — Prépare la page web (Firebase Hosting) : web/data.json

Rassemble UNIQUEMENT des statistiques agrégées, déjà calculées par les briques 4 à 6 :
percentiles, parts de chiens, centres des tendances, médianes, tests.
Aucune série brute, aucune ligne par chien.

Lancement :
    python src/build_web.py --source clean
Puis test local :
    python -m http.server 8000 -d web      → ouvrir http://localhost:8000
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"


# --- Traduction en anglais des libellés produits par les briques 4 à 6 (la page est en anglais) ---
EN = {
    # réponses
    "jamais": "never", "parfois": "sometimes", "souvent": "often", "toujours": "always",
    "il ne réagit pas": "doesn't react",
    # états HMM (noms déduits des valeurs : vitesse, distance)
    "arrêté": "stopped", "marche": "walking", "court": "running",
    "proche": "close", "à mi-distance": "mid-distance", "loin": "far",
    # descriptions des tendances
    "reste proche": "stays close", "marche à distance": "walks at a distance",
    "reste tout près à l'arrêt": "stays right by you when you stop",
    "se rapproche nettement à l'arrêt": "comes much closer when you stop",
    "garde sa distance à l'arrêt": "keeps its distance when you stop",
    "suit vite les changements de rythme": "follows pace changes quickly",
    "met du temps à suivre les changements de rythme": "is slow to follow pace changes",
    "va plus vite que l'humain quand il accélère (devance)": "goes faster than the human when speeding up (walks ahead)",
    "regarde souvent l'humain": "often looks at the human",
    "Tendance": "Pattern",
    # comparaisons et variables
    "automatique vs observateur 1": "automatic vs observer 1",
    "observateur 1 vs observateur 2 (référence humaine)": "observer 1 vs observer 2 (human reference)",
    "automatique vs observateur 2": "automatic vs observer 2",
    "distance au changement": "distance at the change", "en groupe": "walking in a group",
    "âge": "age", "retard habituel du chien": "dog's usual lag", "distance habituelle": "usual distance",
    "étude 2024": "study 2024", "vitesse du chien avant": "dog's speed before",
    "saut de vitesse humain": "human's speed jump", "type de transition": "type of transition",
}


def en(text: str) -> str:
    """Traduit un libellé : d'abord en entier, sinon morceau par morceau (plus long d'abord)."""
    if text in EN:
        return EN[text]
    for fr in sorted(EN, key=len, reverse=True):
        text = text.replace(fr, EN[fr])
    return text


def translate_reference(ref: dict) -> dict:
    ref = json.loads(json.dumps(ref))
    for k in ("close_when_stop", "reaction"):
        ref["shares"][k] = {en(c): v for c, v in ref["shares"][k].items()}
    for p in ref["profiles"]:
        p["label"] = en(p["label"])
        p["description"] = [en(d) for d in p["description"]]
    return ref


def best_lags(src: str) -> pd.DataFrame:
    f = ROOT / "results" / src / "best_lags.csv"            # écrit par bq_pipeline.py
    if f.exists():
        d = pd.read_csv(f)
        d["study"] = d["dog_uid"].str[:4].astype(int)
        return d.rename(columns={"lag_s": "lag"})[["study", "partner", "lag"]]
    # repli : même calcul qu'en SQL (corrélation croisée 0–4 s)
    ts = pd.read_csv(ROOT / "data" / src / "gps_timeseries.csv")
    rows = []
    for (uid, p), g in ts.dropna(subset=["partner_speed", "dog_speed"]).groupby(["dog_uid", "partner"]):
        x, y = g["partner_speed"].to_numpy(), g["dog_speed"].to_numpy()
        r = [np.corrcoef(x[: len(x) - k], y[k:])[0, 1] for k in range(17)]
        rows.append({"study": int(uid[:4]), "partner": p, "lag": int(np.nanargmax(r)) * 0.25})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["clean", "synthetic"], default="clean")
    a = ap.parse_args()
    res = ROOT / "results" / a.source
    ref = translate_reference(json.loads((res / "reference.json").read_text(encoding="utf-8")))

    lags = (best_lags(a.source).groupby(["study", "partner"])["lag"]
            .agg(["median", "count"]).reset_index())
    occ = pd.read_csv(res / "brick5_hmm_occupancy.csv")
    occ_m = occ.groupby(["state", "partner"])[["share", "mean_dwell_s"]].mean().reset_index()
    states = pd.read_csv(res / "brick5_hmm_states.csv")
    within = pd.read_csv(res / "brick5_within_dog_tests.csv").rename(columns={
        "chiens": "dogs", "médiane avec chien": "median_with_dog",
        "médiane avec humain": "median_with_human", "p (Wilcoxon apparié)": "p_wilcoxon"})
    agree = pd.read_csv(res / "brick5_latency_agreement.csv")
    shap = pd.read_csv(res / "brick5_shap_importance.csv")
    occ_m["state"] = occ_m["state"].map(en)
    states["state"] = states["state"].map(en)
    agree["comparaison"] = agree["comparaison"].map(en)
    shap["variable"] = shap["variable"].map(en)

    data = {
        "source": a.source,
        "reference": ref,
        "findings": {
            "lags": lags.round(3).to_dict(orient="records"),
            "hmm_states": states.round(2).to_dict(orient="records"),
            "hmm_occupancy": occ_m.round(3).to_dict(orient="records"),
            "within_dog": within.round(4).to_dict(orient="records"),
            "latency_agreement": agree.round(3).to_dict(orient="records"),
            "shap": shap.round(3).to_dict(orient="records"),
        },
    }
    WEB.mkdir(exist_ok=True)
    (WEB / "data.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    kb = (WEB / "data.json").stat().st_size / 1024
    print(f"web/data.json écrit ({kb:.1f} Ko, statistiques agrégées uniquement)")


if __name__ == "__main__":
    main()
