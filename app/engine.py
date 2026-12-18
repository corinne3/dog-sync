"""
Dog-Sync — evaluation engine for the Streamlit app (same logic as web/app.js).

Reads web/data.json (aggregated statistics only) and evaluates a dog's answers.
Pure Python: testable without Streamlit.
"""

import json
import math
from pathlib import Path

DATA_FILE = Path(__file__).resolve().parents[1] / "web" / "data.json"

CHOICES = {
    "q3": ["never", "sometimes", "often", "always"],
    "q4": ["< 1 s", "1–2 s", "2–4 s", "doesn't react"],
    "q6": ["closer", "the same", "further away"],
    "q7": ["closer", "the same", "further away", "no dog friend"],
}
REACTION_TO_LAG = {"< 1 s": 0.75, "1–2 s": 1.5, "2–4 s": 3.0, "doesn't react": 4.0}

TOBIE = {"name": "Tobie", "q1": (3.0, 10.0), "ctx": "forest / countryside", "q2": (1.0, 1.0),
         "q3": "always", "q4": "< 1 s", "q5": 2.0, "q6": "closer", "q7": "further away",
         "age": 4, "sex": "F", "breed": "shepherd"}


def load_data(path: Path = DATA_FILE) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def percentile_of(v: float, q: list[float]) -> int:
    """Share (%) of studied dogs below v, read on the percentile grid (0..100).
    Ties: middle of the tied block (same rule as web/app.js and src/questionnaire.py)."""
    if v < q[0]:
        return 0
    if v > q[-1]:
        return 100
    lo = next(i for i, t in enumerate(q) if t >= v)
    if q[lo] == v:
        hi = lo
        while hi + 1 < len(q) and q[hi + 1] == v:
            hi += 1
        return round((lo + hi) / 2)
    return round((lo - 1) + (v - q[lo - 1]) / (q[lo] - q[lo - 1]))


def rank_text(p: int, more: str, less: str, who: str) -> str:
    return f"{more} than {p}% {who}" if p >= 50 else f"{less} than {100 - p}% {who}"


def range_text(pa: int, pb: int, more: str, less: str, who: str) -> str:
    if pa == pb:
        return rank_text(pa, more, less, who) + "."

    def side(p):
        return f"{more.lower()} than {p}%" if p >= 50 else f"{less.lower()} than {100 - p}%"
    return f"Depending on the walk: from {side(pa)} to {side(pb)} {who}."


def fmt_range(r) -> str:
    return f"{r[0]:.1f} m" if r[0] == r[1] else f"{r[0]:.1f}–{r[1]:.1f} m"


def evaluate(a: dict, data: dict) -> dict:
    R = data["reference"]
    Q = R["quantiles"]
    n = R["n_dogs"]["protocole_marche"]
    items = []

    pa, pb = percentile_of(a["q1"][0], Q["dist_slow_m"]), percentile_of(a["q1"][1], Q["dist_slow_m"])
    extra = ""
    if a.get("breed") == "shepherd":
        sa = percentile_of(a["q1"][0], Q["dist_slow_m_shepherd"])
        sb = percentile_of(a["q1"][1], Q["dist_slow_m_shepherd"])
        extra = (f" Among the {R['n_shepherds']} shepherds: "
                 + (rank_text(sa, "further", "closer", "of them") + "." if sa == sb else
                    f"from {rank_text(sa, 'further', 'closer', '').strip()} to "
                    f"{rank_text(sb, 'further', 'closer', '').strip()} of them."))
    items.append({"q": "Distance while walking", "ans": f"{fmt_range(a['q1'])} ({a.get('ctx', '')})",
                  "pos": range_text(pa, pb, "Further", "Closer",
                                    f"of the {n} studied dogs at a slow walk") + extra,
                  "research": f"Median distance of studied dogs: {Q['dist_slow_m'][50]:.1f} m "
                              "(15-second straight-line walks).",
                  "chart": ("strip", "dist_slow_m", a["q1"], "m")})

    pa, pb = percentile_of(a["q2"][0], Q["dist_static_m"]), percentile_of(a["q2"][1], Q["dist_static_m"])
    items.append({"q": "Distance when you stop", "ans": fmt_range(a["q2"]),
                  "pos": range_text(pa, pb, "Further", "Closer", "of studied dogs when standing still"),
                  "research": f"Dogs come closer when the human stops: median {Q['dist_static_m'][50]:.1f} m "
                              f"vs {Q['dist_slow_m'][50]:.1f} m while walking.",
                  "chart": ("strip", "dist_static_m", a["q2"], "m")})

    sh = R["shares"]["close_when_stop"]
    items.append({"q": "Right by you when you stop", "ans": a["q3"],
                  "pos": f"“{a['q3']}”: true for {round(sh.get(a['q3'], 0) * 100)}% of studied dogs.",
                  "research": "Share of time spent within 1 m during 15 s of standing still, measured by GPS.",
                  "chart": ("shares", "close_when_stop", a["q3"], "")})

    sh = R["shares"]["reaction"]
    items.append({"q": "Reaction time when you speed up", "ans": a["q4"],
                  "pos": f"“{a['q4']}”: true for {round(sh.get(a['q4'], 0) * 100)}% of studied dogs.",
                  "research": "Lag coded by the researchers (GPS + video). “Doesn't react” = no clear change detected.",
                  "chart": ("shares", "reaction", a["q4"], "")})

    p5 = percentile_of(a["q5"], Q["gazes_per_min"])
    items.append({"q": "Looks at you", "ans": f"{a['q5']:.1f} / min",
                  "pos": rank_text(p5, "Looks at you more often", "Looks at you less often",
                                   f"of the {R['n_dogs']['regards']} observed dogs") + ".",
                  "research": f"Median: {Q['gazes_per_min'][50]:.1f} gaze alternations / min, counted over "
                              "15-second walks on ground the dog did not always know. On a usual walk, "
                              "a dog probably looks less often.",
                  "chart": ("strip", "gazes_per_min", (a["q5"], a["q5"]), "/min")})

    g = R["group_vs_alone"]
    items.append({"q": "With other people", "ans": a["q6"],
                  "pos": "Not measurable within the same dog in these studies "
                         "(different dogs were tested alone or in a group).",
                  "research": f"Dogs tested with their owner alone: {g['median_alone_m']:.1f} m; in a group of "
                              f"3 or 5 people: {g['median_group_m']:.1f} m (medians).", "chart": None})

    f = R["familiar_dog_2025"]
    if a["q7"] != "no dog friend":
        s7 = (f["share_closer_to_dog"] if a["q7"] == "closer" else f["share_farther_from_dog"]
              if a["q7"] == "further away" else 1 - f["share_closer_to_dog"] - f["share_farther_from_dog"])
        items.append({"q": "With a familiar dog", "ans": a["q7"],
                      "pos": f"“{a['q7']}”: true for {round(s7 * 100)}% of the "
                             f"{R['n_dogs']['partenaires_2025']} dogs compared with themselves.",
                      "research": f"Medians: {f['median_dist_dog_m']:.1f} m from a familiar dog vs "
                                  f"{f['median_dist_human_m']:.1f} m from a familiar human.", "chart": None})

    # Closest pattern (standardized distance on what an owner can estimate)
    meta = R["profiles_meta"]

    def mid(r):
        return math.sqrt(r[0] * r[1]) if r[0] > 0 else (r[0] + r[1]) / 2
    x = {"log_dist_walk": math.log(mid(a["q1"]) + 0.1), "log_dist_static": math.log(mid(a["q2"]) + 0.1),
         "best_lag_s": REACTION_TO_LAG[a["q4"]]}
    d = [math.sqrt(sum(((x[k] - p["center"][k]) / meta["sd"][k]) ** 2 for k in meta["features"]))
         for p in R["profiles"]]
    best = R["profiles"][d.index(min(d))]
    names = {"log_dist_walk": ("while walking", lambda v: math.exp(v) - 0.1, "m"),
             "log_dist_static": ("when you stop", lambda v: math.exp(v) - 0.1, "m"),
             "best_lag_s": ("reaction time", lambda v: v, "s")}
    diffs = []
    for k in meta["features"]:
        if abs((x[k] - best["center"][k]) / meta["sd"][k]) > 1:
            nm, inv, u = names[k]
            diffs.append(f"{nm}: {a['name']} ~{inv(x[k]):.1f} {u} vs ~{inv(best['center'][k]):.1f} {u} "
                         "for this pattern")
    return {"items": items, "best": best, "diffs": diffs,
            "dists": {p["label"]: round(v, 2) for p, v in zip(R["profiles"], d)}}


if __name__ == "__main__":          # quick check: python app/engine.py
    r = evaluate(TOBIE, load_data())
    for it in r["items"]:
        print(f"- {it['q']} — {it['ans']}: {it['pos']}")
    print("Closest:", r["best"]["label"], r["dists"], r["diffs"])
