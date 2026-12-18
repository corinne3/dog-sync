"""
Brique 1 — Harmonisation des 3 jeux de données OSF (Lamontagne et al.)

Entrée  : data/raw/  (fichiers OSF, noms d'origine, jamais modifiés)
Sortie  : data/clean/ (tables au même format pour les 3 études)
          + data/clean/quality_report.md (contrôles qualité)

Les 3 études :
  2023  osf bv7ts  Animal Cognition 2023  60 chiens  propriétaire seul / + 2 personnes
  2024  osf fts7w  Animal Behaviour 2024  40 chiens  propriétaire seul / + 4 personnes
  2025  osf naxyp  Animals 2025           20 chiens  chien familier / humain familier

Lancement (depuis la racine du projet) :
    python src/harmonize.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "clean"

STEP = 0.25  # pas de temps du GPS : 4 mesures par seconde

# Notes ajoutées au rapport qualité au fil du traitement
NOTES: list[str] = []


def note(msg: str) -> None:
    NOTES.append(msg)


# ---------------------------------------------------------------------------
# Outils communs
# ---------------------------------------------------------------------------

def hhmmss_to_seconds(x: pd.Series) -> pd.Series:
    """2024 : le temps est une heure GPS écrite hhmmss.ss (142908.50 = 14:29:08.50)."""
    h = (x // 10000).astype(int)
    m = ((x % 10000) // 100).astype(int)
    s = x % 100
    return h * 3600 + m * 60 + s


def condition_order(ts: pd.DataFrame) -> pd.DataFrame:
    """Ordre réel des conditions de vitesse pour chaque chien, déduit du temps GPS."""
    first = (ts.groupby(["dog_uid", "speed_cond"])["t_s"].min()
               .reset_index().sort_values(["dog_uid", "t_s"]))
    first["cond_order"] = first.groupby("dog_uid").cumcount() + 1
    return first[["dog_uid", "speed_cond", "cond_order"]]


def transitions_from_order(order: pd.DataFrame) -> pd.DataFrame:
    """Changement 1 = condition 1 -> 2 ; changement 2 = condition 2 -> 3."""
    rows = []
    for uid, g in order.sort_values("cond_order").groupby("dog_uid"):
        conds = g["speed_cond"].tolist()
        for i in range(len(conds) - 1):
            rows.append({"dog_uid": uid, "change_index": i + 1,
                         "transition": f"{conds[i]}->{conds[i + 1]}"})
    return pd.DataFrame(rows)


def transition_type(tr: str) -> str:
    """Même typologie que la thèse : arrêt->marche, marche->arrêt, marche->marche."""
    a, b = tr.split("->")
    if a == "static":
        return "still-move"
    if b == "static":
        return "move-still"
    return "move-move"


def add_time_in_condition(ts: pd.DataFrame) -> pd.DataFrame:
    ts["t_in_cond_s"] = ts["t_s"] - ts.groupby(["dog_uid", "speed_cond"])["t_s"].transform("min")
    return ts


# ---------------------------------------------------------------------------
# Étude 2023 (CSV, séparateur ';', virgule décimale)
# ---------------------------------------------------------------------------

def load_2023():
    d = RAW / "2023_bv7ts"
    read = dict(sep=";", decimal=",")
    gps = pd.read_csv(d / "stat_gps.csv", **read)
    lat = pd.read_csv(d / "stat_latency.csv", **read)
    beh = pd.read_csv(d / "stat_loc&regard.csv", **read)

    uid = lambda s: "2023_" + s  # noqa: E731
    setting = {"owner": "owner_alone", "group": "owner_plus2"}

    # --- chiens (une ligne par chien) ---
    dogs = (gps.drop_duplicates("Subject_ID")
               .rename(columns={"Subject_ID": "dog_id_orig", "Breed": "breed",
                                "age (yo)": "age_years", "education_level": "education_level",
                                "familiar_test_place": "familiar_test_place",
                                "owner_age (yo)": "owner_age_years", "owner_sex": "owner_sex"}))
    dogs["study"] = 2023
    dogs["dog_uid"] = uid(dogs["dog_id_orig"])
    dogs["breed_group"] = dogs["breed"]            # shepherd / molossoid
    dogs["setting"] = dogs["HP"].map(setting)
    adopt = lat.drop_duplicates("Subject_ID").set_index("Subject_ID")["adoption_age (months)"]
    dogs["adoption_age_months"] = dogs["dog_id_orig"].map(adopt)

    # --- séries temporelles GPS ---
    ts = pd.DataFrame({
        "study": 2023,
        "dog_uid": uid(gps["Subject_ID"]),
        "partner": "owner",
        "setting": gps["HP"].map(setting),
        "speed_cond": gps["walk_condition"],
        "t_s": gps["time"],
        "partner_speed": gps["model_speed"],
        "dog_speed": gps["subject_speed"],
        "distance_m": gps["distance"],
    })
    ts["speed_diff"] = (ts["dog_speed"] - ts["partner_speed"]).abs()
    note("2023 : `speed_diff` recalculée (|vitesse chien - vitesse humain|), absente du fichier d'origine.")
    note("2023 : `model_speed` est interprété comme la vitesse du propriétaire (le « modèle »), "
         "y compris en condition groupe — hypothèse à confirmer.")

    # --- comportement (1 ligne par chien x condition) ---
    behv = pd.DataFrame({
        "study": 2023, "dog_uid": uid(beh["Subject_ID"]), "partner": "owner",
        "speed_cond": beh["walk_cond"], "judge": 1,
        "time_within_1m_s": beh["time1m"],
        "gaze_partner_s": beh["time_gazing_model"],
        "gaze_alternations": beh["number_gazes_alt"],
    })

    # --- latences : on retrouve l'ordre des changements à partir du GPS ---
    order = condition_order(ts)
    trans = transitions_from_order(order)
    lt = pd.DataFrame({
        "dog_uid": uid(lat["Subject_ID"]),
        "transition": lat["cond_change"].str.replace("-", "->", regex=False),
        "latency_s": lat["latency"],
    })
    latv = trans.merge(lt, on=["dog_uid", "transition"], how="outer", indicator=True)
    bad = latv[latv["_merge"] != "both"]
    if len(bad):
        note(f"2023 : {len(bad)} transition(s) du fichier latence ne correspondent pas à l'ordre GPS.")
    else:
        note("2023 : les 120 transitions du fichier latence correspondent exactement à l'ordre "
             "des conditions retrouvé dans le GPS. ✔")
    latv = latv.drop(columns="_merge")
    latv["study"] = 2023
    latv["judge"] = 1

    return dogs, ts, behv, latv, order


# ---------------------------------------------------------------------------
# Étude 2024 (Excel)
# ---------------------------------------------------------------------------

def load_2024():
    d = RAW / "2024_fts7w"
    gps = pd.read_excel(d / "straight-line walk-location and activity sync.xlsx", sheet_name="GPS data")
    surf = pd.read_excel(d / "straight-line walk-group surface.xlsx", sheet_name="walk group GPS data")
    gfile = d / "straight-line walk-gaze, time close, latency.xlsx"
    sfile = d / "group separation.xlsx"

    uid = lambda s: "2024_" + s.astype(str)  # noqa: E731
    setting = {"alone": "owner_alone", "group": "owner_plus4"}

    # --- séries temporelles GPS ---
    sec = hhmmss_to_seconds(gps["Time"])
    ts = pd.DataFrame({
        "study": 2024, "dog_uid": uid(gps["Dog ID"]), "partner": "owner",
        "setting": gps["Exp group"].map(setting), "speed_cond": gps["Speed cond"],
        "t_abs_s": sec, "partner_speed": gps["Owner speed"], "dog_speed": gps["Dog speed"],
        "distance_m": gps["Distance"], "speed_diff": gps["Speed diff"],
    })
    ts["t_s"] = ts["t_abs_s"] - ts.groupby("dog_uid")["t_abs_s"].transform("min")
    ts = ts.drop(columns="t_abs_s")
    note("2024 : le temps d'origine est une heure GPS (hhmmss.ss) ; convertie en secondes depuis "
         "le début de la marche de chaque chien.")

    # --- comportement + latences (juges 1 et 2) ---
    behs, lats = [], []
    order = condition_order(ts)
    trans = transitions_from_order(order)
    for sheet, judge in [("Judge 1", 1), ("Judge 2", 2)]:
        b = pd.read_excel(gfile, sheet_name=sheet)
        extra = [c for c in b.columns if str(c).startswith("Unnamed")]
        if extra and b[extra].notna().any().any():
            note(f"2024 / {sheet} : colonnes sans nom ignorées ({b[extra].notna().sum().sum()} "
                 "valeur(s) isolée(s), probablement un calcul de travail).")
        behs.append(pd.DataFrame({
            "study": 2024, "dog_uid": uid(b["Dog ID"]), "partner": "owner",
            "speed_cond": b["Speed cond"], "judge": judge,
            "time_within_1m_s": b["Time 1metre"], "gaze_partner_s": b["Time gazing"],
        }))
        # Les 2 latences sont sur une seule ligne par chien : on les remet en format long
        l = (b.groupby("Dog ID")[["Latency 1", "Latency 2"]].max().reset_index()
               .melt(id_vars="Dog ID", var_name="change", value_name="latency_s"))
        l["dog_uid"] = uid(l["Dog ID"])
        l["change_index"] = l["change"].str[-1].astype(int)
        l = trans.merge(l[["dog_uid", "change_index", "latency_s"]],
                        on=["dog_uid", "change_index"], how="inner")
        l["study"], l["judge"] = 2024, judge
        lats.append(l)
    behv = pd.concat(behs, ignore_index=True)
    latv = pd.concat(lats, ignore_index=True)

    # --- chiens ---
    b1 = pd.read_excel(gfile, sheet_name="Judge 1").drop_duplicates("Dog ID")
    dogs = pd.DataFrame({
        "study": 2024, "dog_id_orig": b1["Dog ID"].astype(str), "dog_uid": uid(b1["Dog ID"]),
        "breed": b1["Breed"], "age_years": b1["Dog age"], "sex": b1["Dog sex"],
        "setting": b1["Exp group"].map(setting),
    })

    # --- surface du groupe (5 personnes) ---
    gs = pd.DataFrame({
        "study": 2024, "dog_uid": uid(surf["DogID"]),
        "t_abs_s": hhmmss_to_seconds(surf["Time"]),
        "walk_period": surf["Walk period"], "group_surface_m2": surf["Surface"],
    })
    gs["t_s"] = gs["t_abs_s"] - gs.groupby("dog_uid")["t_abs_s"].transform("min")
    gs = gs.drop(columns="t_abs_s")

    # --- séparation du groupe (juges 1 et 2) ---
    seps = []
    for sheet, judge in [("Judge 1", 1), ("Judge 2", 2)]:
        s = pd.read_excel(sfile, sheet_name=sheet)
        seps.append(pd.DataFrame({
            "study": 2024, "dog_uid": uid(s["Dog ID"]), "judge": judge,
            "closest_before_separation": s["Proximity before separation"],
            "side": s["Side towards which dog went"],
            "first_followed": s["First-followed person"],
            "following_duration_s": s["Duration of dog’s following"],
            "behaviour_after": s["Dog's behaviour after first following"],
            "gaze_owner_s": s["Time gazing owner"],
            "gaze_other_s": s["Time gazing relative"],
        }))
    sep = pd.concat(seps, ignore_index=True)

    return dogs, ts, behv, latv, order, gs, sep


# ---------------------------------------------------------------------------
# Étude 2025 (Excel) — chaque chien vu avec un chien familier ET un humain familier
# ---------------------------------------------------------------------------

def load_2025():
    d = RAW / "2025_naxyp"
    gps = pd.read_excel(d / "GPS_data.xlsx", sheet_name="GPS_data")
    bfile = d / "behaviour_data.xlsx"
    b = pd.read_excel(bfile, sheet_name="Behaviour_data")
    bj2 = pd.read_excel(bfile, sheet_name="double judge")

    uid = lambda s: "2025_" + s.astype(str)  # noqa: E731
    partner = {"dog": "familiar_dog", "human": "familiar_human"}

    ts = pd.DataFrame({
        "study": 2025, "dog_uid": uid(gps["DogID"]), "partner": gps["Agent"].map(partner),
        "setting": "within_dog", "speed_cond": "free_walk", "t_s": gps["Time"],
        "partner_speed": gps["Agent speed"], "dog_speed": gps["Dog speed"],
        "distance_m": gps["Distance"], "speed_diff": gps["Speed difference"],
    })
    note("2025 : marche libre d'environ 5 min par partenaire ; pas de conditions de vitesse "
         "imposées (`speed_cond` = free_walk), donc pas de latences.")

    first = b.drop_duplicates("DogID")
    dogs = pd.DataFrame({
        "study": 2025, "dog_id_orig": first["DogID"].astype(str), "dog_uid": uid(first["DogID"]),
        "breed": first["Dog's breed"], "age_years": first["Dog's age (yo)"],
        "sex": first["Dog's sex"].map({"male": "M", "female": "F"}),
        "setting": "within_dog", "neutered": first["Neutered status"],
        "order_of_condition": first["Order of condition"],
        "years_knowing_partners": first["Dog duration knowning models"],
        "partner_meetings_per_month": first["Frequency interactions with models"],
        "cohabitant_dog": first["Cohabitant dog"],
        "n_cohabitant_dogs": first["Number cohabitants"],
    })

    def behaviour(df, judge):
        return pd.DataFrame({
            "study": 2025, "dog_uid": uid(df["DogID"]), "partner": df["Agent"].map(partner),
            "speed_cond": "free_walk", "judge": judge,
            "gaze_partner_s": df["Time dog gazing agent"],
            "partner_gaze_dog_s": df["Time agent gazing dog"],
            "body_alignment_s": df["Body alignment"],
            "greeting_s": df["Greeting phase"] if "Greeting phase" in df else np.nan,
        })

    behv = pd.concat([behaviour(b, 1), behaviour(bj2, 2)], ignore_index=True)
    return dogs, ts, behv


# ---------------------------------------------------------------------------
# Contrôles qualité
# ---------------------------------------------------------------------------

def quality_report(dogs, ts, behv, latv, gs, sep) -> str:
    L = ["# Rapport qualité — brique 1 (harmonisation)", ""]

    L += ["## Volumes", "", "| Étude | Chiens | Lignes GPS | Lignes comportement | Latences |",
          "|---|---|---|---|---|"]
    for s in sorted(dogs["study"].unique()):
        L.append(f"| {s} | {dogs.query('study==@s').shape[0]} | {ts.query('study==@s').shape[0]} | "
                 f"{behv.query('study==@s').shape[0]} | {latv.query('study==@s').shape[0]} |")
    L.append("")

    L += ["## Séries temporelles", ""]
    seg = ts.groupby(["study", "dog_uid", "partner", "speed_cond"])
    n = seg.size()
    L += ["Points par segment (chien x partenaire x condition) :", "",
          "| Étude | min | médiane | max |", "|---|---|---|---|"]
    for s, v in n.groupby(level=0):
        L.append(f"| {s} | {v.min()} | {int(v.median())} | {v.max()} |")
    L.append("")

    dt = seg["t_s"].diff().dropna().round(2)
    pct = (dt == STEP).mean() * 100
    L.append(f"- Pas de temps égal à 0,25 s : **{pct:.1f} %** des intervalles. "
             f"Trous (> 0,25 s) : {(dt > STEP).sum()} ; doublons (0 s) : {(dt == 0).sum()}.")
    for col in ["partner_speed", "dog_speed", "distance_m"]:
        L.append(f"- `{col}` : {ts[col].isna().sum()} valeur(s) manquante(s), "
                 f"min {ts[col].min():.2f}, max {ts[col].max():.2f}.")
    fast = ts[ts["dog_speed"] > 10]
    L.append(f"- Vitesses du chien > 10 m/s (36 km/h) : {len(fast)} point(s) — gardés, à surveiller "
             "(sprint réel ou saut du GPS).")
    for _, r in fast.iterrows():
        L.append(f"  - {r['dog_uid']} à t = {r['t_s']} s : {r['dog_speed']:.1f} m/s")
    L.append("")

    # Segments dont la durée s'écarte de plus de 10 % de la durée habituelle de l'étude
    L += ["### Segments de durée inhabituelle (gardés tels quels)", ""]
    med = n.groupby(level=0).transform("median")
    odd = n[(n - med).abs() > 0.1 * med]
    if odd.empty:
        L.append("Aucun.")
    for (s, u, p, c), v in odd.items():
        L.append(f"- {u} / {p} / {c} : {v} points ({v * STEP:.1f} s) au lieu de "
                 f"{int(med[(s, u, p, c)])} ({med[(s, u, p, c)] * STEP:.0f} s)")
    L.append("")

    L += ["## Latences", "", "| Étude | Juge | Transitions | Latence mesurée | Manquante |",
          "|---|---|---|---|---|"]
    for (s, j), g in latv.groupby(["study", "judge"]):
        L.append(f"| {s} | {j} | {len(g)} | {g['latency_s'].notna().sum()} | "
                 f"{g['latency_s'].isna().sum()} |")
    L += ["", "Une latence manquante = critère non rempli (pas de changement de vitesse net "
          "et/ou pas de changement d'allure à la vidéo, cf. thèse p. 58-60). "
          "On la garde comme information (`latency_observed`), on ne l'impute pas.", ""]

    L += ["## Double codage (fiabilité)", ""]
    L.append(f"- Comportement : {behv.query('judge==2')['dog_uid'].nunique()} chiens codés par un "
             "2e observateur (2024 et 2025).")
    L.append(f"- Séparation du groupe 2024 : {sep.query('judge==2')['dog_uid'].nunique()} chiens.")
    L.append("")

    L += ["## Notes et hypothèses", ""] + [f"- {m}" for m in NOTES] + [""]
    return "\n".join(L)


# ---------------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------------

def main() -> None:
    CLEAN.mkdir(parents=True, exist_ok=True)

    d23, t23, b23, l23, o23 = load_2023()
    d24, t24, b24, l24, o24, gs, sep = load_2024()
    d25, t25, b25 = load_2025()

    dogs = pd.concat([d23, d24, d25], ignore_index=True)
    ts = pd.concat([t23, t24, t25], ignore_index=True)
    order = pd.concat([o23, o24], ignore_index=True)
    ts = ts.merge(order, on=["dog_uid", "speed_cond"], how="left")
    ts = add_time_in_condition(ts)
    behv = pd.concat([b23, b24, b25], ignore_index=True)
    latv = pd.concat([l23, l24], ignore_index=True)
    latv["transition_type"] = latv["transition"].map(transition_type)
    latv["latency_observed"] = latv["latency_s"].notna()

    # Colonnes dans un ordre lisible
    dog_cols = ["study", "dog_uid", "dog_id_orig", "breed", "breed_group", "sex", "age_years",
                "setting", "adoption_age_months", "education_level", "familiar_test_place",
                "owner_age_years", "owner_sex", "neutered", "order_of_condition",
                "years_knowing_partners", "partner_meetings_per_month", "cohabitant_dog",
                "n_cohabitant_dogs"]
    dogs = dogs.reindex(columns=dog_cols)
    ts = ts[["study", "dog_uid", "partner", "setting", "speed_cond", "cond_order", "t_s",
             "t_in_cond_s", "partner_speed", "dog_speed", "speed_diff", "distance_m"]]
    ts = ts.sort_values(["study", "dog_uid", "partner", "t_s"])
    latv = latv[["study", "dog_uid", "judge", "change_index", "transition", "transition_type",
                 "latency_s", "latency_observed"]].sort_values(["study", "dog_uid", "judge",
                                                                 "change_index"])

    out = {"dogs": dogs, "gps_timeseries": ts, "behaviour": behv, "latency": latv,
           "group_surface_2024": gs, "group_separation_2024": sep}
    for name, df in out.items():
        df.to_csv(CLEAN / f"{name}.csv", index=False)
        print(f"{name:24s} {df.shape[0]:>7d} lignes  {df.shape[1]:>3d} colonnes")

    (CLEAN / "quality_report.md").write_text(
        quality_report(dogs, ts, behv, latv, gs, sep), encoding="utf-8")
    print(f"\nRapport qualité : {CLEAN / 'quality_report.md'}")


if __name__ == "__main__":
    main()
