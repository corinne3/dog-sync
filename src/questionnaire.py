"""
Brique 6 — Questionnaire propriétaire : situer son chien parmi ceux des études

  1. build_reference() : résume les données en STATISTIQUES AGRÉGÉES (percentiles, parts,
     centres de profils) → results/<source>/reference.json
     L'app publique n'embarquera que ce fichier : aucune série brute, aucun chien individuel.
  2. evaluate(answers, ref) : pour chaque réponse, position parmi les chiens étudiés,
     profil le plus proche, ce que dit la recherche, limites.

Lancement :
    python src/questionnaire.py --source clean --build        # construit reference.json
    python src/questionnaire.py --source clean --tobie        # évalue Tobie
    python src/questionnaire.py --source clean --answers mon_chien.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STEP = 0.25
GRID = list(range(0, 101))          # percentiles stockés : 0, 1, …, 100

QUESTIONS = {
    "q1_dist_walk_m": "À quelle distance de toi est-il quand tu marches tranquillement, seul(e) ? (m)",
    "q2_dist_stop_m": "Et quand tu t'arrêtes ? (m)",
    "q3_close_when_stop": "Quand tu t'arrêtes, reste-t-il collé à toi (< 1 m) ?",
    "q4_reaction": "Quand tu accélères, il suit en…",
    "q5_gazes_per_min": "Combien de fois te regarde-t-il par minute en marchant ?",
    "q6_with_people": "Avec d'autres personnes, est-il plus près / pareil / plus loin ?",
    "q7_familiar_dog": ("Quand il se promène avec un chien qu'il connaît bien, reste-t-il plus près "
                        "de ce chien qu'il ne reste près de toi en promenade ?"),
    "q8_context": "Âge, sexe, type de race",
}
CLOSE_LEVELS = ["jamais", "parfois", "souvent", "toujours"]          # q3
REACTION_LEVELS = ["< 1 s", "1–2 s", "2–4 s", "il ne réagit pas"]      # q4
REACTION_TO_LAG = {"< 1 s": 0.75, "1–2 s": 1.5, "2–4 s": 3.0, "il ne réagit pas": 4.0}
COMPARE_LEVELS = ["plus près", "pareil", "plus loin"]                  # q6, q7

TOBIE = {
    "name": "Tobie",
    "q1_dist_walk_m": 5, "q2_dist_stop_m": 1, "q3_close_when_stop": "toujours",
    "q4_reaction": "< 1 s", "q5_gazes_per_min": 2, "q6_with_people": "plus près",
    "q7_familiar_dog": "plus loin",
    "q8_context": {"age_years": 4, "sex": "F", "breed_group": "shepherd",
                   "breed": "berger des Pyrénées à poil long"},
}


# ===========================================================================
# 1. Construction des références (statistiques agrégées)
# ===========================================================================

def close_category(share: float) -> str:
    """Part du temps à < 1 m à l'arrêt → catégorie comprise par un propriétaire."""
    return ("jamais" if share < 0.1 else "parfois" if share < 0.4
            else "souvent" if share < 0.8 else "toujours")


def reaction_category(lats: pd.Series) -> str:
    obs = lats.dropna()
    if obs.empty:
        return "il ne réagit pas"
    m = obs.median()
    return "< 1 s" if m < 1 else "1–2 s" if m < 2 else "2–4 s" if m < 4 else "il ne réagit pas"


def best_lag(g: pd.DataFrame, max_k: int = 16) -> float:
    g = g.dropna(subset=["partner_speed", "dog_speed"])
    x, y = g["partner_speed"].to_numpy(), g["dog_speed"].to_numpy()
    rs = [np.corrcoef(x[: len(x) - k], y[k:])[0, 1] for k in range(max_k + 1)]
    return int(np.nanargmax(rs)) * STEP


def per_dog_metrics(data: Path) -> pd.DataFrame:
    """Une ligne par chien des études 2023/2024 (même protocole). Reste en mémoire, jamais exporté."""
    ts = pd.read_csv(data / "gps_timeseries.csv")
    beh = pd.read_csv(data / "behaviour.csv")
    lat = pd.read_csv(data / "latency.csv")
    dogs = pd.read_csv(data / "dogs.csv")
    s = ts[ts["study"].isin([2023, 2024])]
    seg = s.groupby(["dog_uid", "speed_cond"])["distance_m"]
    med = seg.median().unstack()
    close = s[s["speed_cond"] == "static"].groupby("dog_uid")["distance_m"].apply(
        lambda d: (d < 1).mean())
    acc = lat[(lat["judge"] == 1) & lat["transition"].isin(
        ["static->slow", "static->fast", "slow->fast"])]
    react = acc.groupby("dog_uid")["latency_s"].apply(reaction_category)
    gz = beh[(beh["study"] == 2023) & (beh["judge"] == 1) & (beh["speed_cond"] != "static")]
    gpm = gz.groupby("dog_uid")["gaze_alternations"].mean() * 4      # par 15 s → par minute
    lag = s.groupby("dog_uid").apply(best_lag, include_groups=False)
    m = pd.DataFrame({
        "dist_slow_m": med["slow"], "dist_walk_m": med[["slow", "fast"]].mean(axis=1),
        "dist_static_m": med["static"], "close_share": close, "reaction": react,
        "gazes_per_min": gpm, "best_lag_s": lag,
    }).join(dogs.set_index("dog_uid")[["study", "setting", "breed_group"]])
    return m


def quantiles(x: pd.Series) -> list[float]:
    return [round(float(v), 3) for v in np.nanpercentile(x.dropna(), GRID)]


def build_profiles(m: pd.DataFrame, out: Path) -> list[dict]:
    """
    Profils = centres du k-means BigQuery ML (results/<source>/kmeans_centroids.csv).
    On n'utilise que les variables qu'un propriétaire peut estimer : distances et retard.
    Les groupes de moins de 3 chiens (chiens atypiques) sont écartés.
    S'il n'y a pas de résultats BigQuery, repli : k-means local (scikit-learn), même logique.
    """
    feats = ["log_dist_walk", "log_dist_static", "best_lag_s"]
    X = pd.DataFrame({"log_dist_walk": np.log(m["dist_walk_m"] + 0.1),
                      "log_dist_static": np.log(m["dist_static_m"] + 0.1),
                      "best_lag_s": m["best_lag_s"]})
    mu, sd = X.mean(), X.std()
    cfile, kfile = out / "kmeans_centroids.csv", out / "dog_clusters.csv"
    if cfile.exists() and kfile.exists():
        c = pd.read_csv(cfile)
        cent = c.pivot(index="centroid_id", columns="feature", values="numerical_value")
        sizes = pd.read_csv(kfile)["cluster"].value_counts()
        cent = cent.assign(n=sizes.reindex(cent.index).fillna(0).astype(int))
        origin = "BigQuery ML (k-means)"
    else:
        from sklearn.cluster import KMeans
        Z = ((X - mu) / sd).fillna(0)
        km = KMeans(4, n_init=10, random_state=0).fit(Z)
        cent = pd.DataFrame(km.cluster_centers_ * sd.to_numpy() + mu.to_numpy(), columns=feats)
        cent["n"] = np.bincount(km.labels_)
        cent.index = cent.index + 1
        origin = "k-means local (repli, pas de résultats BigQuery trouvés)"
    profiles = []
    for cid, r in cent.iterrows():
        if r["n"] < 3:
            continue
        walk = float(np.exp(r["log_dist_walk"]) - 0.1)
        stop = float(np.exp(r["log_dist_static"]) - 0.1)
        lag = float(r["best_lag_s"])
        desc = [("reste proche" if walk < 2.5 else "marche à distance") + f" (~{walk:.1f} m)",
                ("reste tout près à l'arrêt" if stop < 1.5 else
                 "se rapproche nettement à l'arrêt" if stop < walk * 0.6 else
                 "garde sa distance à l'arrêt") + f" (~{stop:.1f} m)",
                ("suit vite les changements de rythme" if lag < 1.5 else
                 "met du temps à suivre les changements de rythme") + f" (~{lag:.1f} s)"]
        if "speed_ratio_fast" in r and r["speed_ratio_fast"] > 1.3:
            desc.append("va plus vite que l'humain quand il accélère (devance)")
        if "gaze_share" in r and r["gaze_share"] > 0.4:
            desc.append("regarde souvent l'humain")
        profiles.append({"id": int(cid), "n_dogs": int(r["n"]),
                         "center": {f: round(float(r[f]), 3) for f in feats},
                         "description": desc})
    profiles.sort(key=lambda p: p["center"]["log_dist_walk"])
    for i, p in enumerate(profiles, 1):
        p["label"] = f"Tendance {i}"
    return profiles, {"origin": origin, "features": feats,
                      "mean": mu.round(4).to_dict(), "sd": sd.round(4).to_dict(),
                      "n_atypical": int(len(m) - sum(p["n_dogs"] for p in profiles))}


def build_reference(source: str) -> dict:
    data = ROOT / "data" / source
    out = ROOT / "results" / source
    out.mkdir(parents=True, exist_ok=True)
    m = per_dog_metrics(data)

    ts = pd.read_csv(data / "gps_timeseries.csv")
    f25 = ts[ts["study"] == 2025].groupby(["dog_uid", "partner"])["distance_m"].median().unstack()
    closer_to_dog = (f25["familiar_dog"] < f25["familiar_human"] * 0.8).mean()
    farther_from_dog = (f25["familiar_dog"] > f25["familiar_human"] * 1.25).mean()

    alone = m[m["setting"] == "owner_alone"]["dist_walk_m"]
    group = m[m["setting"] != "owner_alone"]["dist_walk_m"]
    profiles, prof_meta = build_profiles(m, out)

    ref = {
        "source": source,
        "n_dogs": {"protocole_marche": int(len(m)), "regards": int(m["gazes_per_min"].notna().sum()),
                   "partenaires_2025": int(len(f25))},
        "quantiles": {
            "dist_slow_m": quantiles(m["dist_slow_m"]),
            "dist_static_m": quantiles(m["dist_static_m"]),
            "gazes_per_min": quantiles(m["gazes_per_min"]),
            "dist_slow_m_shepherd": quantiles(m.loc[m["breed_group"] == "shepherd", "dist_slow_m"]),
        },
        "shares": {
            "close_when_stop": m["close_share"].map(close_category).value_counts(normalize=True)
                                .reindex(CLOSE_LEVELS).fillna(0).round(3).to_dict(),
            "reaction": m["reaction"].value_counts(normalize=True)
                         .reindex(REACTION_LEVELS).fillna(0).round(3).to_dict(),
        },
        "group_vs_alone": {"median_alone_m": round(float(alone.median()), 2),
                           "median_group_m": round(float(group.median()), 2),
                           "n_alone": int(alone.size), "n_group": int(group.size)},
        "familiar_dog_2025": {"share_closer_to_dog": round(float(closer_to_dog), 3),
                              "share_farther_from_dog": round(float(farther_from_dog), 3),
                              "median_dist_dog_m": round(float(f25["familiar_dog"].median()), 2),
                              "median_dist_human_m": round(float(f25["familiar_human"].median()), 2)},
        "profiles": profiles,
        "profiles_meta": prof_meta,
        "n_shepherds": int((m["breed_group"] == "shepherd").sum()),
    }
    (out / "reference.json").write_text(json.dumps(ref, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
    return ref


# ===========================================================================
# 2. Évaluation d'un chien
# ===========================================================================

def percentile_of(value: float, q: list[float]) -> int:
    """Part (en %) des chiens étudiés sous `value`, lue sur la grille des percentiles.
    Ex æquo (plusieurs percentiles égaux à value) : milieu du bloc (même règle que web/app.js)."""
    if value < q[0]:
        return 0
    if value > q[-1]:
        return 100
    lo = next(i for i, t in enumerate(q) if t >= value)
    if q[lo] == value:
        hi = lo
        while hi + 1 < len(q) and q[hi + 1] == value:
            hi += 1
        return round((lo + hi) / 2)
    return round((lo - 1) + (value - q[lo - 1]) / (q[lo] - q[lo - 1]))


def rank_text(p: int, more: str, less: str, who: str) -> str:
    """p = % des chiens en dessous. Formule toujours du côté le plus parlant."""
    return f"{more} que {p} % {who}." if p >= 50 else f"{less} que {100 - p} % {who}."


def evaluate(a: dict, ref: dict) -> dict:
    Q = ref["quantiles"]
    res = {"name": a.get("name", "ton chien"), "items": [], "profile": None, "limits": []}

    def item(qid, answer, position, research):
        res["items"].append({"question": QUESTIONS[qid], "answer": answer,
                             "position": position, "research": research})

    n = ref["n_dogs"]["protocole_marche"]
    p = percentile_of(a["q1_dist_walk_m"], Q["dist_slow_m"])
    extra = ""
    if a.get("q8_context", {}).get("breed_group") == "shepherd":
        ps = percentile_of(a["q1_dist_walk_m"], Q["dist_slow_m_shepherd"])
        extra = " Parmi les bergers : " + rank_text(ps, "plus loin", "plus près",
                                                     f"des {ref['n_shepherds']} bergers étudiés")
    item("q1_dist_walk_m", f"{a['q1_dist_walk_m']} m",
         rank_text(p, "Plus loin", "Plus près", f"des {n} chiens étudiés en marche lente") + extra,
         f"Distance médiane des chiens étudiés : {Q['dist_slow_m'][50]:.1f} m.")

    p = percentile_of(a["q2_dist_stop_m"], Q["dist_static_m"])
    item("q2_dist_stop_m", f"{a['q2_dist_stop_m']} m",
         rank_text(p, "Plus loin", "Plus près", "des chiens étudiés, à l'arrêt"),
         f"À l'arrêt, les chiens se rapprochent : médiane {Q['dist_static_m'][50]:.1f} m "
         f"contre {Q['dist_slow_m'][50]:.1f} m en marche.")

    sh = ref["shares"]["close_when_stop"]
    ans = a["q3_close_when_stop"]
    item("q3_close_when_stop", ans,
         f"« {ans} » : c'est le cas de {sh.get(ans, 0):.0%} des chiens étudiés.",
         "Répartition : " + ", ".join(f"{k} {v:.0%}" for k, v in sh.items()) + ".")

    sh = ref["shares"]["reaction"]
    ans = a["q4_reaction"]
    item("q4_reaction", ans,
         f"« {ans} » : c'est le cas de {sh.get(ans, 0):.0%} des chiens étudiés.",
         "Dans les études, un chien ajuste sa vitesse en ~1 à 1,5 s en moyenne ; "
         "la réaction n'est pas toujours détectable.")

    p = percentile_of(a["q5_gazes_per_min"], Q["gazes_per_min"])
    item("q5_gazes_per_min", f"{a['q5_gazes_per_min']} / min",
         rank_text(p, "Regarde plus souvent", "Regarde moins souvent",
                   f"des {ref['n_dogs']['regards']} chiens observés"),
         f"Médiane : {Q['gazes_per_min'][50]:.1f} alternances de regard / min. Attention : comptées "
         "sur des marches de 15 s, sur un terrain que le chien ne connaissait pas toujours — "
         "en promenade habituelle, un chien regarde sans doute moins souvent.")

    g = ref["group_vs_alone"]
    item("q6_with_people", a["q6_with_people"],
         "Non mesurable chez un même chien dans ces études (chiens différents seuls / en groupe).",
         f"Chiens testés seuls avec leur propriétaire : {g['median_alone_m']} m ; testés en groupe "
         f"de 3 ou 5 personnes : {g['median_group_m']} m (médianes).")

    f = ref["familiar_dog_2025"]
    ans = a["q7_familiar_dog"]
    share = (f["share_closer_to_dog"] if ans == "plus près" else f["share_farther_from_dog"]
             if ans == "plus loin" else 1 - f["share_closer_to_dog"] - f["share_farther_from_dog"])
    item("q7_familiar_dog", ans,
         f"« {ans} » : c'est le cas de {share:.0%} des {ref['n_dogs']['partenaires_2025']} chiens "
         "comparés à eux-mêmes.",
         f"Médianes : {f['median_dist_dog_m']} m d'un chien familier contre "
         f"{f['median_dist_human_m']} m d'un humain familier.")

    # Profil le plus proche (distances + retard), dans l'espace standardisé
    meta = ref["profiles_meta"]
    x = {"log_dist_walk": np.log(a["q1_dist_walk_m"] + 0.1),
         "log_dist_static": np.log(a["q2_dist_stop_m"] + 0.1),
         "best_lag_s": REACTION_TO_LAG[a["q4_reaction"]]}
    d = []
    for pr in ref["profiles"]:
        z = [(x[k] - pr["center"][k]) / meta["sd"][k] for k in meta["features"]]
        d.append(float(np.sqrt(np.sum(np.square(z)))))
    best = int(np.argmin(d))
    pr = ref["profiles"][best]
    labels = {"log_dist_walk": ("en marche", lambda v: np.exp(v) - 0.1, "m"),
              "log_dist_static": ("à l'arrêt", lambda v: np.exp(v) - 0.1, "m"),
              "best_lag_s": ("temps de réaction", lambda v: v, "s")}
    diffs = []
    for k in meta["features"]:
        z = (x[k] - pr["center"][k]) / meta["sd"][k]
        if abs(z) > 1:
            name, inv, unit = labels[k]
            diffs.append(f"{name} : {res['name']} {inv(x[k]):.1f} {unit} contre "
                         f"~{inv(pr['center'][k]):.1f} {unit} pour cette tendance")
    res["profile"] = {**pr, "distance": round(d[best], 2), "differences": diffs,
                      "others": [{"label": p_["label"], "distance": round(v, 2)}
                                 for p_, v in zip(ref["profiles"], d)]}

    res["limits"] = [
        "Une estimation de mémoire n'est pas une mesure GPS : les chiffres ci-dessus situent "
        "une impression, pas une mesure.",
        "Les études ont été faites sur des marches courtes (15 s) en ligne droite, sur un terrain "
        "de test, chien sans laisse.",
        "Les « tendances » sont des repères flous : les chiens étudiés forment un continuum, "
        f"et {meta['n_atypical']} chien(s) atypique(s) n'entrent dans aucune.",
        "Rien ici ne mesure l'attachement ni la qualité de la relation.",
    ]
    return res


def to_markdown(r: dict) -> str:
    L = [f"# Résultats pour {r['name']}", ""]
    for it in r["items"]:
        L += [f"**{it['question']}** — {it['answer']}", f"- {it['position']}",
              f"- Recherche : {it['research']}", ""]
    p = r["profile"]
    L += [f"## Tendance la plus proche : {p['label']} ({p['n_dogs']} chiens)", ""]
    L += [f"- {d}" for d in p["description"]]
    if p["differences"]:
        L += ["", "Ce qui diffère nettement :"] + [f"- {d}" for d in p["differences"]]
    L += ["", "Distances aux tendances (plus petit = plus ressemblant) : "
          + ", ".join(f"{o['label']} {o['distance']}" for o in p["others"]), "", "## Limites", ""]
    L += [f"- {x}" for x in r["limits"]]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["clean", "synthetic"], default="synthetic")
    ap.add_argument("--build", action="store_true", help="(re)construire reference.json")
    ap.add_argument("--tobie", action="store_true")
    ap.add_argument("--answers", type=Path)
    a = ap.parse_args()

    ref_file = ROOT / "results" / a.source / "reference.json"
    if a.build or not ref_file.exists():
        ref = build_reference(a.source)
        print(f"Références construites : {ref_file}  ({ref['profiles_meta']['origin']})")
    else:
        ref = json.loads(ref_file.read_text(encoding="utf-8"))
    answers = TOBIE if a.tobie else (json.loads(a.answers.read_text(encoding="utf-8"))
                                     if a.answers else None)
    if answers:
        md = to_markdown(evaluate(answers, ref))
        print("\n" + md)
        name = answers.get("name", "chien").lower()
        (ROOT / "results" / a.source / f"questionnaire_{name}.md").write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
