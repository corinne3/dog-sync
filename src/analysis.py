"""
Brique 5 — Analyses Python (en local, quelques dizaines de secondes)

  A. Détection AUTOMATIQUE des latences sur les vitesses GPS, comparée aux observateurs
     humains (et, en 2024, à l'accord entre les deux observateurs = la référence humaine)
  B. HMM (modèle de Markov caché) sur les marches longues de 2025 : états du chien
     (ex. « suit de près », « s'éloigne / explore »), comparés selon le partenaire
  C. Comparaisons au sein d'un même chien (2025) : chien familier vs humain familier
  D. Modèle « latence détectable ? » avec VALIDATION PAR CHIEN (aucun chien à la fois
     en apprentissage et en test) + explicabilité SHAP calculée exactement

Le HMM et SHAP sont codés ici en numpy (pas de dépendance supplémentaire) : c'est plus
transparent, et ça reste rapide sur ces volumes.

Lancement :
    python src/analysis.py --source synthetic     # valider les méthodes (vérité connue)
    python src/analysis.py --source clean         # vraies données
Sorties : results/<source>/brick5_*.csv, results/<source>/figures/*.png, brick5_report.md
"""

import argparse
import itertools
import math
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr, wilcoxon  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import cohen_kappa_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
ROOT = Path(__file__).resolve().parents[1]
STEP = 0.25
SEED = 0

# Couleurs (palette catégorielle validée, 3 premiers emplacements) et encres de texte
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 10, "figure.dpi": 130})

REPORT: list[str] = []


def say(line: str = "") -> None:
    print(line)
    REPORT.append(line)


# ===========================================================================
# A. Détection automatique des latences
# ===========================================================================

def detect_latency(seg: pd.DataFrame, tb: float, min_jump: float = 0.3, max_lat: float = 5.0):
    """
    seg : série d'un chien (t_s, partner_speed, dog_speed) ; tb : instant du changement imposé.
    1. Niveau de vitesse de l'humain avant / après ; instant où il franchit le milieu = tp
    2. Même chose pour le chien ; s'il ne change pas d'au moins `min_jump` m/s, ou s'il
       franchit le milieu plus de `max_lat` s après tp → « pas de réaction détectable »
    Retourne (latence en s ou NaN, saut de vitesse du chien, saut de vitesse de l'humain).
    """
    t = seg["t_s"].to_numpy()
    p = seg["partner_speed"].to_numpy()
    d = seg["dog_speed"].to_numpy()

    def level(x, a, b):
        m = (t >= tb + a) & (t < tb + b)
        return np.nanmedian(x[m]) if m.sum() >= 3 else np.nan

    p0, p1 = level(p, -3, -0.5), level(p, 2, 5)
    d0, d1 = level(d, -3, -0.5), level(d, 2.5, 6)
    if np.isnan([p0, p1, d0, d1]).any():
        return np.nan, np.nan, np.nan

    def crossing(x, lo, hi, start):
        mid, sign = (lo + hi) / 2, np.sign(hi - lo)
        idx = np.where((t >= start) & (sign * (x - mid) >= 0))[0]
        return t[idx[0]] if len(idx) else np.nan

    tp = crossing(p, p0, p1, tb - 1)
    if np.isnan(tp):
        tp = tb
    jump = abs(d1 - d0)
    if jump < min_jump:
        return np.nan, jump, abs(p1 - p0)
    td = crossing(d, d0, d1, tp - 0.5)
    lat = td - tp
    if np.isnan(lat) or lat > max_lat:
        return np.nan, jump, abs(p1 - p0)
    return max(lat, 0.0), jump, abs(p1 - p0)


def transitions_table(ts: pd.DataFrame, lat: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par transition, avec latence automatique et caractéristiques locales."""
    rows = []
    scripted = ts[ts["study"].isin([2023, 2024])]
    for uid, seg in scripted.groupby("dog_uid"):
        seg = seg.sort_values("t_s")
        starts = seg.groupby("cond_order")["t_s"].min().sort_index()
        for k in (1, 2):
            if k + 1 not in starts.index:
                continue
            tb = starts[k + 1]
            auto, jump, pjump = detect_latency(seg, tb)
            pre = seg[(seg["t_s"] >= tb - 1) & (seg["t_s"] < tb)]
            rows.append({"dog_uid": uid, "change_index": k, "auto_latency_s": auto,
                         "auto_observed": not np.isnan(auto), "dog_jump": jump,
                         "partner_jump": pjump,
                         "dog_speed_before": seg[(seg["t_s"] >= tb - 3) & (seg["t_s"] < tb)]
                         ["dog_speed"].median(),
                         "dist_at_change": pre["distance_m"].median()})
    tr = pd.DataFrame(rows)
    j1 = lat[lat["judge"] == 1][["study", "dog_uid", "change_index", "transition",
                                 "transition_type", "latency_s", "latency_observed"]]
    j2 = (lat[lat["judge"] == 2][["dog_uid", "change_index", "latency_s", "latency_observed"]]
          .rename(columns={"latency_s": "latency_j2_s", "latency_observed": "observed_j2"}))
    return j1.merge(tr, on=["dog_uid", "change_index"], how="left").merge(
        j2, on=["dog_uid", "change_index"], how="left")


def agreement(a_obs, b_obs, a_lat, b_lat, label: str) -> dict:
    a_obs, b_obs = np.asarray(a_obs, bool), np.asarray(b_obs, bool)
    both = a_obs & b_obs
    diff = np.asarray(a_lat)[both] - np.asarray(b_lat)[both]
    rho = spearmanr(np.asarray(a_lat)[both], np.asarray(b_lat)[both])[0] if both.sum() > 3 else np.nan
    return {"comparaison": label, "n": len(a_obs),
            "accord_detection": (a_obs == b_obs).mean(),
            "kappa_cohen": cohen_kappa_score(a_obs, b_obs),
            "n_latences_communes": int(both.sum()),
            "ecart_absolu_moyen_s": np.abs(diff).mean() if both.any() else np.nan,
            "biais_moyen_s": diff.mean() if both.any() else np.nan,
            "spearman": rho}


def part_a(ts, lat, out, fig, truth):
    say("\n## A. Détection automatique des latences\n")
    tr = transitions_table(ts, lat)
    tr.to_csv(out / "brick5_transitions.csv", index=False)

    res = [agreement(tr["auto_observed"], tr["latency_observed"], tr["auto_latency_s"],
                     tr["latency_s"], "automatique vs observateur 1")]
    j2 = tr.dropna(subset=["observed_j2"])
    if len(j2):
        o2 = j2["observed_j2"].astype(bool)
        res.append(agreement(j2["latency_observed"], o2, j2["latency_s"], j2["latency_j2_s"],
                             "observateur 1 vs observateur 2 (référence humaine)"))
        res.append(agreement(j2["auto_observed"], o2, j2["auto_latency_s"], j2["latency_j2_s"],
                             "automatique vs observateur 2"))
    res = pd.DataFrame(res)
    res.to_csv(out / "brick5_latency_agreement.csv", index=False)
    say(res.round(2).to_markdown(index=False))
    say("\n- kappa : 1 = accord parfait sur « réaction détectable ou non », 0 = pas mieux "
        "que le hasard. Le comparer à l'accord entre les 2 observateurs.")

    if truth is not None:
        m = tr.merge(truth, on="dog_uid")
        ok = m["auto_observed"]
        err = (m.loc[ok, "auto_latency_s"] - m.loc[ok, "true_lag_s"]).abs()
        say(f"- Synthétiques : écart moyen entre latence automatique et VRAI décalage : "
            f"{err.mean():.2f} s (sur {ok.sum()} transitions détectées).")

    both = tr["auto_observed"] & tr["latency_observed"]
    f, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.scatter(tr.loc[both, "latency_s"], tr.loc[both, "auto_latency_s"], s=36, color=C1,
               edgecolor="white", linewidth=1, zorder=3)
    lim = max(6, np.nanmax(tr.loc[both, ["latency_s", "auto_latency_s"]].to_numpy()) + 0.5)
    ax.plot([0, lim], [0, lim], color=INK2, lw=1, ls="--", zorder=2)
    ax.text(lim * 0.97, lim * 0.9, "égalité", color=INK2, ha="right", fontsize=9)
    ax.set(xlim=(0, lim), ylim=(0, lim), xlabel="Latence codée par l'observateur 1 (s)",
           ylabel="Latence détectée automatiquement (s)")
    ax.set_title(f"Latences : automatique vs humain ({both.sum()} transitions)",
                 color=INK, loc="left", fontsize=11)
    f.tight_layout()
    f.savefig(fig / "A_latency_auto_vs_human.png")
    plt.close(f)
    return tr


# ===========================================================================
# B. HMM gaussien (diagonal), plusieurs séquences — codé en numpy
# ===========================================================================

class GaussianHMM:
    def __init__(self, k: int, n_iter: int = 30, seed: int = SEED):
        self.k, self.n_iter, self.rng = k, n_iter, np.random.default_rng(seed)

    def _logb(self, X):
        v = self.var[None, :, :]
        return -0.5 * (np.log(2 * np.pi * v) + (X[:, None, :] - self.mu[None]) ** 2 / v).sum(-1)

    def _forward_backward(self, X):
        T, K = len(X), self.k
        lb = self._logb(X)
        mx = lb.max(1, keepdims=True)
        B = np.exp(lb - mx)
        a = np.zeros((T, K))
        c = np.zeros(T)
        a[0] = self.pi * B[0]
        c[0] = a[0].sum()
        a[0] /= c[0]
        for t in range(1, T):
            a[t] = (a[t - 1] @ self.A) * B[t]
            c[t] = a[t].sum()
            a[t] /= c[t]
        b = np.ones((T, K))
        for t in range(T - 2, -1, -1):
            b[t] = self.A @ (B[t + 1] * b[t + 1]) / c[t + 1]
        g = a * b
        g /= g.sum(1, keepdims=True)
        xi = ((a[:-1] / c[1:, None]).T @ (B[1:] * b[1:])) * self.A
        return g, xi, np.log(c).sum() + mx.sum()

    def fit(self, seqs: list[np.ndarray]):
        X = np.vstack(seqs)
        idx = self.rng.choice(len(X), self.k, replace=False)
        # initialisation : quantiles de la 1re variable pour des états bien ordonnés
        order = np.argsort(X[:, 0])
        self.mu = np.array([X[order[int((i + 0.5) / self.k * len(X))]] for i in range(self.k)])
        self.mu += 0.01 * self.rng.standard_normal(self.mu.shape) + 0 * idx[:, None]
        self.var = np.tile(X.var(0), (self.k, 1))
        self.A = np.full((self.k, self.k), 0.1 / (self.k - 1))
        np.fill_diagonal(self.A, 0.9)
        self.pi = np.full(self.k, 1 / self.k)
        prev = -np.inf
        for _ in range(self.n_iter):
            G, XI, PI, ll = [], np.zeros((self.k, self.k)), np.zeros(self.k), 0.0
            for s in seqs:
                g, xi, l_ = self._forward_backward(s)
                G.append(g)
                XI += xi
                PI += g[0]
                ll += l_
            g_all = np.vstack(G)
            w = g_all.sum(0)
            self.mu = (g_all.T @ X) / w[:, None]
            self.var = np.maximum((g_all.T @ X ** 2) / w[:, None] - self.mu ** 2, 1e-3)
            self.A = XI / XI.sum(1, keepdims=True)
            self.pi = PI / PI.sum()
            if ll - prev < 1e-3 * abs(ll):
                break
            prev = ll
        self.loglik = ll
        return self

    def n_params(self, d):
        return self.k * (self.k - 1) + (self.k - 1) + 2 * self.k * d

    def viterbi(self, X):
        lb, lA = self._logb(X), np.log(self.A)
        T = len(X)
        delta = np.log(self.pi) + lb[0]
        psi = np.zeros((T, self.k), dtype=int)
        for t in range(1, T):
            s = delta[:, None] + lA
            psi[t] = s.argmax(0)
            delta = s.max(0) + lb[t]
        path = np.zeros(T, dtype=int)
        path[-1] = delta.argmax()
        for t in range(T - 1, 0, -1):
            path[t - 1] = psi[t, path[t]]
        return path


def hmm_features(g: pd.DataFrame) -> np.ndarray:
    return np.column_stack([g["dog_speed"].to_numpy(), np.log(g["distance_m"].to_numpy() + 0.1),
                            g["speed_diff"].to_numpy()])


def part_b(ts, out, fig, truth_states):
    say("\n## B. HMM : états cachés du chien pendant les marches libres de 2025\n")
    free = ts[ts["study"] == 2025].dropna(subset=["dog_speed", "distance_m", "speed_diff"])
    keys, seqs = [], []
    for key, g in free.groupby(["dog_uid", "partner"]):
        g = g.sort_values("t_s")
        keys.append((key, g))
        seqs.append(hmm_features(g))
    allx = np.vstack(seqs)
    m_, s_ = allx.mean(0), allx.std(0)
    z = [(x - m_) / s_ for x in seqs]

    bic = []
    models = {}
    for k in (2, 3, 4):
        h = GaussianHMM(k).fit(z)
        models[k] = h
        bic.append({"k": k, "loglik": h.loglik,
                    "BIC": -2 * h.loglik + h.n_params(z[0].shape[1]) * math.log(len(allx))})
    bic = pd.DataFrame(bic)
    k_best = int(bic.loc[bic["BIC"].idxmin(), "k"])
    say(bic.round(0).to_markdown(index=False))
    # Le BIC choisit souvent le plus grand k sur des milliers de points : on garde au plus 3
    # états pour qu'ils restent interprétables, et on le dit.
    k_use = min(k_best, 3)
    say(f"\n- BIC le plus bas : k = {k_best} ; on retient **k = {k_use}** états "
        "(interprétabilité, 20 chiens seulement).")
    h = models[k_use]

    # 1) décodage (Viterbi) de chaque marche
    decoded = []
    for (key, g), x in zip(keys, z):
        decoded.append(g.assign(state=h.viterbi(x)))
    dec = pd.concat(decoded)

    # 2) chaque état est NOMMÉ d'après ses valeurs réelles (pas d'étiquettes fixées d'avance)
    prof = dec.groupby("state")[["dog_speed", "distance_m", "speed_diff"]].median()

    def describe(r):
        v = "arrêté" if r.dog_speed < 0.2 else "marche" if r.dog_speed < 1.0 else "court"
        dist = "proche" if r.distance_m < 2 else "à mi-distance" if r.distance_m < 5 else "loin"
        return f"{v}, {dist}"

    names = {s: describe(r) for s, r in prof.iterrows()}
    far_state = names[prof["distance_m"].idxmax()]
    prof.index = [names[i] for i in prof.index]
    prof.rename_axis("state").to_csv(out / "brick5_hmm_states.csv")

    # 3) part du temps et durée moyenne des épisodes, par chien et partenaire
    rows = []
    for g in decoded:
        path = g["state"].to_numpy()
        change = np.flatnonzero(np.diff(path)) + 1
        bounds = np.r_[0, change, len(path)]
        runs = pd.DataFrame({"state": path[bounds[:-1]], "n": np.diff(bounds)})
        for s_ in range(k_use):
            rows.append({"dog_uid": g["dog_uid"].iat[0], "partner": g["partner"].iat[0],
                         "state": names[s_], "share": (path == s_).mean(),
                         "mean_dwell_s": runs.loc[runs["state"] == s_, "n"].mean() * STEP})
    occ = pd.DataFrame(rows)
    occ.to_csv(out / "brick5_hmm_occupancy.csv", index=False)
    say("\n**Profil de chaque état (médianes ; nom déduit des valeurs)** :\n")
    say(prof.round(2).to_markdown())
    tab = occ.pivot_table(index="state", columns="partner", values=["share", "mean_dwell_s"],
                          aggfunc="mean")
    say("\n**Part du temps (%) dans chaque état, selon le partenaire (moyenne des chiens)** :\n")
    say((tab["share"] * 100).round(0).to_markdown())
    say("\n**Durée moyenne d'un épisode (s)** :\n")
    say(tab["mean_dwell_s"].round(1).to_markdown())

    if truth_states is not None and k_use >= 2:
        tsx = truth_states.merge(dec[["dog_uid", "partner", "t_s", "state"]],
                                 on=["dog_uid", "partner", "t_s"])
        h2 = models[2]
        dec2 = []
        for (key, g), x in zip(keys, z):
            p2 = h2.viterbi(x)
            hi = int(np.argmax(h2.mu[:, 1]))          # état à grande distance = exploration
            dec2.append(g.assign(pred=np.where(p2 == hi, "exploration", "suivi"))
                        [["dog_uid", "partner", "t_s", "pred"]])
        m2 = truth_states.merge(pd.concat(dec2), on=["dog_uid", "partner", "t_s"])
        acc = (m2["pred"] == m2["true_state"]).mean()
        say(f"\n- Synthétiques, HMM à 2 états : **{acc:.0%}** des instants retrouvent le vrai état "
            "caché (suivi / exploration).")

    # Figure : une marche décodée
    key, g = keys[0][0], decoded[0]
    f, axs = plt.subplots(2, 1, figsize=(8, 4.6), sharex=True)
    cols = [C1, C3, C2][:k_use]
    names = [names[i] for i in range(k_use)]
    for ax, var, lab in [(axs[0], "dog_speed", "Vitesse du chien (m/s)"),
                         (axs[1], "distance_m", "Distance au partenaire (m)")]:
        ax.plot(g["t_s"], g[var], color=INK2, lw=1, zorder=2)
        for s in range(k_use):
            mk = g["state"] == s
            ax.scatter(g.loc[mk, "t_s"], g.loc[mk, var], s=6, color=cols[s], zorder=3,
                       label=names[s])
        ax.set_ylabel(lab)
    axs[0].legend(frameon=False, ncol=k_use, loc="upper left", bbox_to_anchor=(0, 1.25))
    axs[1].set_xlabel("Temps (s)")
    fr = {"familiar_dog": "un chien familier", "familiar_human": "un humain familier"}
    f.suptitle(f"États cachés (HMM) — {key[0]}, avec {fr.get(key[1], key[1])}", x=0.01, ha="left",
               color=INK, fontsize=11)
    f.tight_layout()
    f.savefig(fig / "B_hmm_example.png")
    plt.close(f)
    return occ, far_state


# ===========================================================================
# C. Comparaisons au sein d'un même chien (2025)
# ===========================================================================

def best_lag(g: pd.DataFrame, max_k: int = 16) -> float:
    g = g.dropna(subset=["partner_speed", "dog_speed"])
    x, y = g["partner_speed"].to_numpy(), g["dog_speed"].to_numpy()
    rs = [np.corrcoef(x[: len(x) - k], y[k:])[0, 1] for k in range(max_k + 1)]
    return int(np.nanargmax(rs)) * STEP


def part_c(ts, occ, far_state, out, fig):
    say("\n## C. Même chien, deux partenaires (2025) : chien familier vs humain familier\n")
    free = ts[ts["study"] == 2025]
    per = free.groupby(["dog_uid", "partner"]).apply(
        lambda g: pd.Series({"retard_s": best_lag(g),
                             "distance_mediane_m": g["distance_m"].median(),
                             "ecart_vitesse_moyen": g["speed_diff"].mean()}),
        include_groups=False).reset_index()
    st_far = occ[occ["state"] == far_state][["dog_uid", "partner", "share"]]
    per = per.merge(st_far.rename(columns={"share": f"part_etat_{far_state}"}),
                    on=["dog_uid", "partner"], how="left")
    per.to_csv(out / "brick5_within_dog_2025.csv", index=False)
    wide = per.pivot(index="dog_uid", columns="partner")
    rows = []
    for var in [c for c in per.columns if c not in ("dog_uid", "partner")]:
        a, b = wide[(var, "familiar_dog")], wide[(var, "familiar_human")]
        ok = a.notna() & b.notna()
        p = wilcoxon(a[ok], b[ok]).pvalue if ok.sum() >= 6 and (a[ok] != b[ok]).any() else np.nan
        rows.append({"variable": var, "chiens": int(ok.sum()),
                     "médiane avec chien": a[ok].median(), "médiane avec humain": b[ok].median(),
                     "p (Wilcoxon apparié)": p})
    res = pd.DataFrame(rows)
    res.to_csv(out / "brick5_within_dog_tests.csv", index=False)
    say(res.round(3).to_markdown(index=False))
    say("\n- Test apparié : chaque chien est comparé à lui-même. Avec 20 chiens et plusieurs "
        "variables testées, un p < 0,05 isolé reste une piste, pas une preuve.")

    v = "distance_mediane_m"
    f, ax = plt.subplots(figsize=(4.6, 4.6))
    for _, r in wide[v].dropna().iterrows():
        ax.plot([0, 1], [r["familiar_dog"], r["familiar_human"]], color=GRID, lw=1.5, zorder=2)
    ax.scatter(np.zeros(len(wide)), wide[(v, "familiar_dog")], s=40, color=C1, zorder=3,
               edgecolor="white", linewidth=1)
    ax.scatter(np.ones(len(wide)), wide[(v, "familiar_human")], s=40, color=C2, zorder=3,
               edgecolor="white", linewidth=1)
    ax.set_xticks([0, 1], ["avec un chien\nfamilier", "avec un humain\nfamilier"])
    ax.set_xlim(-0.4, 1.4)
    ax.set_ylabel("Distance médiane au partenaire (m)")
    ax.set_title("Chaque ligne = un chien (2025)", color=INK, loc="left", fontsize=11)
    f.tight_layout()
    f.savefig(fig / "C_within_dog_distance.png")
    plt.close(f)


# ===========================================================================
# D. « Latence détectable ? » : validation par chien + SHAP exact
# ===========================================================================

def exact_shap(predict, X: np.ndarray, background: np.ndarray, groups: list[list[int]]):
    """
    Valeurs de Shapley EXACTES (version « interventionnelle », comme KernelSHAP) :
    pour chaque coalition S de groupes de variables, on remplace dans le fond (background)
    les variables de S par celles de l'individu, et on moyenne la prédiction.
    Avec ≤ 10 groupes, les 2^P coalitions sont énumérées : pas d'approximation.
    """
    P = len(groups)
    coalitions = list(itertools.product([0, 1], repeat=P))
    w = {s: math.factorial(s) * math.factorial(P - s - 1) / math.factorial(P) for s in range(P)}
    base = predict(background).mean()
    phi = np.zeros((len(X), P))
    nb = len(background)
    # masque (coalitions x variables) : 1 = la variable prend la valeur de l'individu
    mask = np.zeros((len(coalitions), X.shape[1]), dtype=bool)
    for ci, c in enumerate(coalitions):
        for g, on in zip(groups, c):
            if on:
                mask[ci, g] = True
    big_mask = np.repeat(mask, nb, axis=0)
    big_bg = np.tile(background, (len(coalitions), 1))
    for i, x in enumerate(X):
        Z = np.where(big_mask, x[None, :], big_bg)              # toutes les coalitions d'un coup
        means = predict(Z).reshape(len(coalitions), nb).mean(1)
        v = dict(zip(coalitions, means))
        for j in range(P):
            tot = 0.0
            for c in coalitions:
                if c[j] == 0:
                    c1 = c[:j] + (1,) + c[j + 1:]
                    tot += w[sum(c)] * (v[c1] - v[c])
            phi[i, j] = tot
    return phi, base


def part_d(tr, dogs, ts, out, fig):
    say("\n## D. « Réaction détectable ? » — validation par chien + SHAP\n")
    feats = []
    for uid, g in ts[ts["study"].isin([2023, 2024])].groupby("dog_uid"):
        walk = g[g["speed_cond"] != "static"]
        feats.append({"dog_uid": uid, "retard_chien_s": best_lag(g),
                      "distance_marche_m": walk.groupby("speed_cond")["distance_m"].median().mean()})
    df = tr.merge(pd.DataFrame(feats), on="dog_uid").merge(
        dogs[["dog_uid", "setting", "age_years"]], on="dog_uid")
    df["en_groupe"] = (df["setting"] != "owner_alone").astype(int)
    df["etude_2024"] = (df["study"] == 2024).astype(int)
    for t in ["still-move", "move-move", "move-still"]:
        df[f"tr_{t}"] = (df["transition_type"] == t).astype(int)
    groups_def = {
        "type de transition": ["tr_still-move", "tr_move-move", "tr_move-still"],
        "saut de vitesse humain": ["partner_jump"],
        "vitesse du chien avant": ["dog_speed_before"],
        "distance au changement": ["dist_at_change"],
        "retard habituel du chien": ["retard_chien_s"],
        "distance habituelle": ["distance_marche_m"],
        "âge": ["age_years"],
        "en groupe": ["en_groupe"],
        "étude 2024": ["etude_2024"],
    }
    cols = sum(groups_def.values(), [])
    df = df.dropna(subset=["latency_observed"])
    X = df[cols].fillna(df[cols].median()).to_numpy(float)
    y = df["latency_observed"].astype(int).to_numpy()
    grp = df["dog_uid"].to_numpy()

    # Validation croisée PAR CHIEN : 10 plis, un chien n'est jamais des deux côtés
    cv = GroupKFold(n_splits=10)
    oof_gb, oof_lr = np.zeros(len(y)), np.zeros(len(y))
    tcols = [cols.index(c) for c in groups_def["type de transition"]]
    for tr_i, te_i in cv.split(X, y, grp):
        gb = HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.05,
                                            l2_regularization=1.0, random_state=SEED)
        gb.fit(X[tr_i], y[tr_i])
        oof_gb[te_i] = gb.predict_proba(X[te_i])[:, 1]
        lr = LogisticRegression().fit(X[tr_i][:, tcols], y[tr_i])
        oof_lr[te_i] = lr.predict_proba(X[te_i][:, tcols])[:, 1]
    auc_gb, auc_lr = roc_auc_score(y, oof_gb), roc_auc_score(y, oof_lr)
    say(f"- {len(y)} transitions, {len(set(grp))} chiens, {y.mean():.0%} avec latence observée.")
    say(f"- AUC (chiens jamais vus) : **modèle complet {auc_gb:.2f}** vs **type de transition "
        f"seul {auc_lr:.2f}** (0,5 = hasard).")

    # SHAP exact sur le modèle complet (ajusté sur tout)
    gb = HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.05,
                                        l2_regularization=1.0, random_state=SEED).fit(X, y)
    rng = np.random.default_rng(SEED)
    bg = X[rng.choice(len(X), min(20, len(X)), replace=False)]
    groups = [[cols.index(c) for c in v] for v in groups_def.values()]
    phi, base = exact_shap(gb.decision_function, X, bg, groups)
    gap = np.abs(base + phi.sum(1) - gb.decision_function(X)).max()
    say(f"- Contrôle SHAP : somme des contributions + base = prédiction (écart max {gap:.1e}). ✔")
    imp = pd.DataFrame({"variable": list(groups_def), "importance_moyenne": np.abs(phi).mean(0)}
                       ).sort_values("importance_moyenne", ascending=False)
    imp.to_csv(out / "brick5_shap_importance.csv", index=False)
    pd.DataFrame(phi, columns=list(groups_def)).assign(dog_uid=grp).to_csv(
        out / "brick5_shap_values.csv", index=False)
    say("\n**Importance SHAP (moyenne des |contributions|, en log-odds)** :\n")
    say(imp.round(3).to_markdown(index=False))

    f, ax = plt.subplots(figsize=(6.4, 4.2))
    imp_r = imp.iloc[::-1]
    ax.barh(imp_r["variable"], imp_r["importance_moyenne"], color=C1, height=0.6, zorder=3)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Contribution moyenne à la prédiction (|SHAP|, log-odds)")
    ax.set_title("Qu'est-ce qui rend une réaction du chien détectable ?", color=INK,
                 loc="left", fontsize=11)
    f.tight_layout()
    f.savefig(fig / "D_shap_importance.png")
    plt.close(f)


# ===========================================================================

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=["clean", "synthetic"], default="synthetic")
    a = p.parse_args()
    data = ROOT / "data" / a.source
    out = ROOT / "results" / a.source
    fig = out / "figures"
    fig.mkdir(parents=True, exist_ok=True)

    ts = pd.read_csv(data / "gps_timeseries.csv")
    lat = pd.read_csv(data / "latency.csv")
    dogs = pd.read_csv(data / "dogs.csv")
    truth = pd.read_csv(data / "truth_dogs.csv") if a.source == "synthetic" else None
    truth_states = pd.read_csv(data / "truth_states.csv") if a.source == "synthetic" else None

    say(f"# Brique 5 — analyses Python ({a.source})")
    tr = part_a(ts, lat, out, fig, truth)
    occ, far_state = part_b(ts, out, fig, truth_states)
    part_c(ts, occ, far_state, out, fig)
    part_d(tr, dogs, ts, out, fig)
    (out / "brick5_report.md").write_text("\n".join(REPORT), encoding="utf-8")
    print(f"\nRapport : {out / 'brick5_report.md'} — figures : {fig}")


if __name__ == "__main__":
    main()
