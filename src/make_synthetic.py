"""
Brique 2 — Données synthétiques (publiables sur GitHub)

Pourquoi :
  1. Les vraies données sont privées (projets OSF sans licence).
     Les données synthétiques permettent de publier un dépôt qui tourne de bout en bout.
  2. On connaît la « vérité » cachée (profil de chaque chien, état à chaque instant,
     décalage de réaction). On pourra donc vérifier que nos méthodes (clustering, HMM,
     corrélation croisée, détection de latence) retrouvent bien ce qu'on a mis dedans.

Règle : AUCUNE valeur individuelle n'est copiée des vraies données. Les paramètres
ci-dessous sont choisis à la main, pour retrouver des ordres de grandeur globaux
(distance médiane de quelques mètres, chien plus proche à l'arrêt, adaptation de la
vitesse en 1 à 2 s).

Sortie : data/synthetic/  (mêmes 6 fichiers et mêmes colonnes que data/clean/)
         + 2 fichiers de vérité : truth_dogs.csv, truth_states.csv

Lancement :
    python src/make_synthetic.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "synthetic"
CLEAN = ROOT / "data" / "clean"

SEED = 2026
STEP = 0.25
rng = np.random.default_rng(SEED)

# ---------------------------------------------------------------------------
# Les 3 profils cachés (la « vérité » que les méthodes devront retrouver)
# ---------------------------------------------------------------------------
PROFILES = {
    #                   distance médiane (m), décalage de réaction (s),
    #                   proba de passer en exploration / de revenir en suivi (par pas de 0,25 s)
    "proche_synchrone":  dict(dist=1.2, lag=0.75, p_explore=0.005, p_return=0.20, gaze=0.45),
    "distant_synchrone": dict(dist=3.5, lag=1.25, p_explore=0.010, p_return=0.15, gaze=0.25),
    "explorateur":       dict(dist=6.0, lag=2.50, p_explore=0.040, p_return=0.05, gaze=0.10),
}
SPEED_TARGET = {"static": 0.0, "slow": 1.0, "fast": 1.5}   # m/s, vitesse de l'humain


def pick_profile() -> str:
    return rng.choice(list(PROFILES))


# ---------------------------------------------------------------------------
# Simulation d'une marche
# ---------------------------------------------------------------------------

def partner_speed_scripted(order: list[str], n_per_cond: int = 60) -> tuple[np.ndarray, list[str]]:
    """Protocole 2023/2024 : 3 conditions de 15 s, avec une rampe d'environ 1 s aux changements."""
    target = np.concatenate([np.full(n_per_cond, SPEED_TARGET[c]) for c in order])
    labels = sum([[c] * n_per_cond for c in order], [])
    speed = np.zeros_like(target)
    for t in range(1, len(target)):                     # lissage = rampe progressive
        speed[t] = speed[t - 1] + 0.3 * (target[t] - speed[t - 1])
    speed = np.clip(speed + rng.normal(0, 0.05, len(speed)), 0, None)
    return speed, labels


def partner_speed_free(n: int = 1199) -> np.ndarray:
    """Protocole 2025 : marche libre, l'humain (ou le chien partenaire) change de rythme au hasard."""
    speed = np.zeros(n)
    target = 1.0
    for t in range(1, n):
        if rng.random() < 0.02:                          # nouveau rythme toutes les ~12 s
            target = rng.choice([0.0, 0.3, 0.8, 1.3], p=[0.35, 0.3, 0.25, 0.1])
        speed[t] = speed[t - 1] + 0.3 * (target - speed[t - 1])
    return np.clip(speed + rng.normal(0, 0.05, n), 0, None)


def simulate_dog(partner: np.ndarray, prof: dict, dist_factor: float = 1.0):
    """
    Le chien alterne entre 2 états cachés (modèle de Markov) :
      - « suivi »       : il copie la vitesse de l'humain avec un décalage `lag`
      - « exploration » : sa vitesse ne dépend plus de l'humain, et il s'éloigne
    Retourne vitesse du chien, distance, et état caché à chaque instant.
    """
    n = len(partner)
    lag_steps = int(round(prof["lag"] / STEP))
    state = np.zeros(n, dtype=int)                       # 0 = suivi, 1 = exploration
    for t in range(1, n):
        p = prof["p_explore"] if state[t - 1] == 0 else 1 - prof["p_return"]
        state[t] = int(rng.random() < p)

    lagged = np.concatenate([np.full(lag_steps, partner[0]), partner[:n - lag_steps]])
    gain = rng.normal(1.05, 0.08)                        # certains chiens vont un peu plus vite
    explore_speed = np.abs(rng.normal(1.2, 0.7, n))
    dog = np.where(state == 0, gain * lagged, explore_speed) + rng.normal(0, 0.08, n)
    dog = np.clip(dog, 0, None)

    # Distance : processus autorégressif autour d'une moyenne propre au chien,
    # qui augmente pendant l'exploration
    base = prof["dist"] * dist_factor * np.exp(rng.normal(0, 0.25))
    # le chien se rapproche quand l'humain est arrêté
    stopped = partner < 0.2
    log_d = np.zeros(n)
    log_d[0] = np.log(base)
    for t in range(1, n):
        mean = np.log(base * (2.0 if state[t] else 1.0) * (0.6 if stopped[t] else 1.0))
        log_d[t] = log_d[t - 1] + 0.1 * (mean - log_d[t - 1]) + rng.normal(0, 0.08)
    return dog, np.exp(log_d), state


# ---------------------------------------------------------------------------
# Études scriptées (2023, 2024) : arrêt / marche lente / marche rapide
# ---------------------------------------------------------------------------

def scripted_study(study: int, n_dogs: int, settings: list[str]):
    dogs, ts, beh, lat, truth, states = [], [], [], [], [], []
    for i in range(1, n_dogs + 1):
        uid = f"{study}_syn{i:02d}"
        pname = pick_profile()
        prof = PROFILES[pname]
        setting = settings[(i - 1) % len(settings)]
        order = list(rng.permutation(["static", "slow", "fast"]))

        partner, labels = partner_speed_scripted(order)
        dog, dist, state = simulate_dog(partner, prof)
        t = np.arange(len(partner)) * STEP

        seg = pd.DataFrame({
            "study": study, "dog_uid": uid, "partner": "owner", "setting": setting,
            "speed_cond": labels, "t_s": t, "partner_speed": partner, "dog_speed": dog,
            "distance_m": dist,
        })
        seg["cond_order"] = seg["speed_cond"].map({c: k + 1 for k, c in enumerate(order)})
        seg["t_in_cond_s"] = seg["t_s"] - seg.groupby("speed_cond")["t_s"].transform("min")
        seg["speed_diff"] = (seg["dog_speed"] - seg["partner_speed"]).abs()
        ts.append(seg)
        states.append(pd.DataFrame({"dog_uid": uid, "partner": "owner", "t_s": t,
                                    "true_state": np.where(state == 0, "suivi", "exploration")}))

        # Comportement : temps à moins d'1 m CALCULÉ sur la distance simulée (cohérent)
        for c in order:
            m = seg["speed_cond"] == c
            beh.append({
                "study": study, "dog_uid": uid, "partner": "owner", "speed_cond": c, "judge": 1,
                "time_within_1m_s": (seg.loc[m, "distance_m"] < 1).sum() * STEP,
                "gaze_partner_s": round(float(np.clip(rng.normal(prof["gaze"], 0.1), 0, 1)) * 15, 1),
                "gaze_alternations": int(rng.poisson(1 + 3 * prof["gaze"])),
            })

        # Latences : le vrai décalage + un peu de bruit ; parfois pas de réaction détectable
        for k in range(2):
            tr = f"{order[k]}->{order[k + 1]}"
            move_move = "static" not in tr
            p_obs = 0.85 - (0.25 if move_move else 0) - (0.2 if pname == "explorateur" else 0)
            observed = rng.random() < p_obs
            lat.append({
                "study": study, "dog_uid": uid, "judge": 1, "change_index": k + 1,
                "transition": tr,
                "latency_s": round(prof["lag"] + rng.gamma(2, 0.25), 1) if observed else np.nan,
            })

        sex = rng.choice(["F", "M"])
        dogs.append({"study": study, "dog_uid": uid, "dog_id_orig": f"syn{i:02d}",
                     "breed": "synthetic", "breed_group": rng.choice(["shepherd", "molossoid"])
                     if study == 2023 else np.nan, "sex": sex,
                     "age_years": round(float(rng.uniform(1.5, 9)), 1), "setting": setting})
        truth.append({"dog_uid": uid, "true_profile": pname, "true_lag_s": prof["lag"]})

    return dogs, ts, beh, lat, truth, states


# ---------------------------------------------------------------------------
# Étude 2025 : marche libre avec chien familier ET humain familier
# ---------------------------------------------------------------------------

def free_walk_study(n_dogs: int = 20):
    dogs, ts, beh, truth, states = [], [], [], [], []
    for i in range(1, n_dogs + 1):
        uid = f"2025_syn{i:02d}"
        pname = pick_profile()
        prof = PROFILES[pname]
        for partner_name, dist_factor in [("familiar_dog", 0.6), ("familiar_human", 1.0)]:
            partner = partner_speed_free()
            dog, dist, state = simulate_dog(partner, prof, dist_factor)
            t = np.arange(1, len(partner) + 1) * STEP
            ts.append(pd.DataFrame({
                "study": 2025, "dog_uid": uid, "partner": partner_name, "setting": "within_dog",
                "speed_cond": "free_walk", "cond_order": np.nan, "t_s": t, "t_in_cond_s": t,
                "partner_speed": partner, "dog_speed": dog,
                "speed_diff": np.abs(dog - partner), "distance_m": dist,
            }))
            states.append(pd.DataFrame({"dog_uid": uid, "partner": partner_name, "t_s": t,
                                        "true_state": np.where(state == 0, "suivi", "exploration")}))
            beh.append({
                "study": 2025, "dog_uid": uid, "partner": partner_name, "speed_cond": "free_walk",
                "judge": 1, "gaze_partner_s": round(float(rng.uniform(80, 240)) * prof["gaze"] * 2, 1),
                "partner_gaze_dog_s": round(float(rng.uniform(60, 140)), 1),
                "body_alignment_s": round(float(rng.uniform(30, 100)), 1),
                "greeting_s": round(float(rng.uniform(10, 45)), 1),
            })
        dogs.append({"study": 2025, "dog_uid": uid, "dog_id_orig": f"syn{i:02d}",
                     "breed": "synthetic", "sex": rng.choice(["F", "M"]),
                     "age_years": round(float(rng.uniform(1, 9)), 1), "setting": "within_dog",
                     "neutered": rng.choice(["yes", "no"]),
                     "cohabitant_dog": rng.choice(["yes", "no"])})
        truth.append({"dog_uid": uid, "true_profile": pname, "true_lag_s": prof["lag"]})
    return dogs, ts, beh, truth, states


# ---------------------------------------------------------------------------
# Tables annexes 2024
# ---------------------------------------------------------------------------

def group_tables_2024(dog_uids: list[str], settings: dict):
    group_dogs = [u for u in dog_uids if settings[u] == "owner_plus4"]
    surf = []
    for u in group_dogs:
        t = np.arange(180) * STEP
        area = np.clip(8 + np.cumsum(rng.normal(0, 0.3, 180)), 2, None)
        period = np.repeat(["first_period", "second_period", "third_period"], 60)
        surf.append(pd.DataFrame({"study": 2024, "dog_uid": u, "walk_period": period,
                                  "group_surface_m2": area, "t_s": t}))
    sep = [{"study": 2024, "dog_uid": u, "judge": 1,
            "closest_before_separation": rng.choice(["Owner", "Group"]),
            "side": rng.choice(["Left", "Right"]),
            "first_followed": rng.choice(["Group", "Owner"], p=[0.75, 0.25]),
            "following_duration_s": round(float(rng.uniform(3, 35)), 2),
            "behaviour_after": "Went back to owner",
            "gaze_owner_s": round(float(rng.uniform(0, 20)), 1),
            "gaze_other_s": round(float(rng.uniform(0, 30)), 1)} for u in group_dogs]
    return pd.concat(surf, ignore_index=True), pd.DataFrame(sep)


def transition_type(tr: str) -> str:
    a, b = tr.split("->")
    return "still-move" if a == "static" else "move-still" if b == "static" else "move-move"


# ---------------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------------

def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    d23, t23, b23, l23, tr23, s23 = scripted_study(2023, 60, ["owner_alone", "owner_plus2"])
    d24, t24, b24, l24, tr24, s24 = scripted_study(2024, 40, ["owner_alone", "owner_plus4"])
    d25, t25, b25, tr25, s25 = free_walk_study(20)

    # Les colonnes et leur ordre sont repris des vraies tables quand elles existent
    ref = {}
    for name in ["dogs", "gps_timeseries", "behaviour", "latency",
                 "group_surface_2024", "group_separation_2024"]:
        f = CLEAN / f"{name}.csv"
        ref[name] = list(pd.read_csv(f, nrows=0).columns) if f.exists() else None

    dogs = pd.DataFrame(d23 + d24 + d25)
    ts = pd.concat(t23 + t24 + t25, ignore_index=True)
    beh = pd.DataFrame(b23 + b24 + b25)
    lat = pd.DataFrame(l23 + l24)
    lat["transition_type"] = lat["transition"].map(transition_type)
    lat["latency_observed"] = lat["latency_s"].notna()
    settings = dogs.set_index("dog_uid")["setting"].to_dict()
    surf, sep = group_tables_2024([d["dog_uid"] for d in d24], settings)

    out = {"dogs": dogs, "gps_timeseries": ts, "behaviour": beh, "latency": lat,
           "group_surface_2024": surf, "group_separation_2024": sep}
    for name, df in out.items():
        if ref[name] is not None:
            df = df.reindex(columns=ref[name])           # même schéma que les vraies données
        df.to_csv(OUT / f"{name}.csv", index=False)
        print(f"{name:24s} {df.shape[0]:>7d} lignes  {df.shape[1]:>3d} colonnes")

    pd.DataFrame(tr23 + tr24 + tr25).to_csv(OUT / "truth_dogs.csv", index=False)
    pd.concat(s23 + s24 + s25, ignore_index=True).to_csv(OUT / "truth_states.csv", index=False)
    print("truth_dogs.csv / truth_states.csv : la vérité cachée, pour valider les méthodes")

    if all(v is not None for v in ref.values()):
        print("\nSchéma identique à data/clean/ ✔ (colonnes alignées sur les vraies tables)")
    else:
        print("\n(data/clean/ absent : colonnes non vérifiées contre les vraies tables)")


if __name__ == "__main__":
    main()
