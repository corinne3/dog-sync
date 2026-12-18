"""
Dog-Sync — dynamic version (Streamlit), ready for Cloud Run.

Same content as the static page (web/), but the logic runs in Python on a server.
Reads web/data.json only (aggregated statistics).

Local run:      streamlit run app/streamlit_app.py
Cloud Run:      see README (gcloud run deploy --source .) — requires a billing account.
"""

import altair as alt
import pandas as pd
import streamlit as st

from engine import CHOICES, TOBIE, evaluate, load_data

st.set_page_config(page_title="Dog-Sync", page_icon="🐾", layout="centered")
DATA = load_data()
R, F = DATA["reference"], DATA["findings"]
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#d9d9d9"
PARTNER = {"familiar_dog": "familiar dog", "familiar_human": "familiar human", "owner": "owner"}

st.title("Dog-Sync")
st.write("How does your dog walk with you? Answer 8 questions and see where your dog stands among "
         "**120 dogs** tracked by GPS by Angélique Lamontagne and colleagues.")
tab_dog, tab_data, tab_how = st.tabs(["My dog", "What the data say", "How it's built"])


# ---------------------------------------------------------------- charts
def strip_chart(key: str, rng: tuple, unit: str) -> alt.LayerChart:
    q = R["quantiles"][key]
    band = pd.DataFrame([{"from": q[10], "to": q[90], "label": f"80% of studied dogs: {q[10]:.1f}–{q[90]:.1f} {unit}"}])
    med = pd.DataFrame([{"x": q[50], "label": f"Median: {q[50]:.1f} {unit}"}])
    dog = pd.DataFrame([{"from": rng[0], "to": max(rng[1], rng[0] + 0.05), "label": f"Your dog: {rng[0]:.1f}–{rng[1]:.1f} {unit}"}])
    xmax = max(q[95] * 1.15, rng[1] * 1.05, 1)
    x = alt.X("from:Q", scale=alt.Scale(domain=[0, xmax]), title=unit)
    a = alt.Chart(band).mark_bar(height=12, color=GREY, cornerRadius=4).encode(x=x, x2="to:Q", tooltip="label:N")
    b = alt.Chart(med).mark_tick(color="#666666", thickness=2, size=26).encode(
        x=alt.X("x:Q", scale=alt.Scale(domain=[0, xmax])), tooltip="label:N")
    c = alt.Chart(dog).mark_bar(height=18, color=BLUE, cornerRadius=9).encode(x=x, x2="to:Q", tooltip="label:N")
    return (a + b + c).properties(height=60)


def shares_chart(key: str, answer: str) -> alt.Chart:
    sh = R["shares"][key]
    df = pd.DataFrame({"answer": list(sh), "share": list(sh.values())})
    df["yours"] = df["answer"] == answer
    return alt.Chart(df).mark_bar(cornerRadiusEnd=4).encode(
        y=alt.Y("answer:N", sort=list(sh), title=None),
        x=alt.X("share:Q", axis=alt.Axis(format="%"), title="share of studied dogs"),
        color=alt.condition("datum.yours", alt.value(BLUE), alt.value(GREY)),
        tooltip=[alt.Tooltip("answer:N"), alt.Tooltip("share:Q", format=".0%")],
    ).properties(height=30 * len(sh))


# ---------------------------------------------------------------- tab 1: my dog
with tab_dog:
    if st.button("Example: Tobie"):
        st.session_state["answers"] = dict(TOBIE)
    d = st.session_state.get("answers", TOBIE)
    with st.form("questions"):
        name = st.text_input("Your dog's name", value=d["name"])
        q1 = st.slider("1. How far from you is your dog when you walk at a gentle pace, just the two of you? "
                       "(range, in metres)", 0.0, 30.0, tuple(d["q1"]), step=0.5)
        ctx = st.selectbox("Usual setting", ["forest / countryside", "park", "town"])
        q2 = st.slider("2. And when you stop? (metres)", 0.0, 30.0, tuple(d["q2"]), step=0.5)
        q3 = st.radio("3. When you stop, does your dog stay right by you (less than 1 m)?",
                      CHOICES["q3"], index=CHOICES["q3"].index(d["q3"]), horizontal=True)
        q4 = st.radio("4. When you speed up, your dog follows within…",
                      CHOICES["q4"], index=CHOICES["q4"].index(d["q4"]), horizontal=True)
        q5 = st.number_input("5. How many times a minute does your dog look at you while walking?",
                             0.0, 60.0, float(d["q5"]), step=0.5)
        q6 = st.radio("6. When other people walk with you, is your dog…",
                      CHOICES["q6"], index=CHOICES["q6"].index(d["q6"]), horizontal=True)
        q7 = st.radio("7. When your dog walks with a dog it knows well, does it stay closer to that dog "
                      "than it stays to you on a walk?",
                      CHOICES["q7"], index=CHOICES["q7"].index(d["q7"]), horizontal=True)
        c1, c2, c3 = st.columns(3)
        age = c1.number_input("Age (years)", 0.0, 25.0, float(d["age"]), step=0.5)
        sex = c2.selectbox("Sex", ["F", "M"], index=["F", "M"].index(d["sex"]))
        breed = c3.selectbox("Breed type", ["shepherd", "molossoid", "other"],
                             index=["shepherd", "molossoid", "other"].index(d["breed"]))
        submitted = st.form_submit_button("See results", type="primary")

    if submitted or "answers" in st.session_state:
        ans = {"name": name or "your dog", "q1": q1, "ctx": ctx, "q2": q2, "q3": q3, "q4": q4, "q5": q5,
               "q6": q6, "q7": q7, "age": age, "sex": sex, "breed": breed}
        res = evaluate(ans, DATA)
        st.header(f"Results for {ans['name']}")
        for it in res["items"]:
            with st.container(border=True):
                st.markdown(f"**{it['q']} — {it['ans']}**")
                st.write(it["pos"])
                if it["chart"]:
                    kind, key, val, unit = it["chart"]
                    chart = strip_chart(key, val, unit) if kind == "strip" else shares_chart(key, val)
                    st.altair_chart(chart, use_container_width=True)
                st.caption(it["research"])
        best = res["best"]
        with st.container(border=True):
            st.subheader(f"Closest pattern: {best['label']} ({best['n_dogs']} dogs)")
            st.markdown("\n".join(f"- {s}" for s in best["description"]))
            if res["diffs"]:
                st.markdown("**Where your dog clearly differs:**\n" + "\n".join(f"- {s}" for s in res["diffs"]))
            st.caption("Distance to each pattern (smaller = more similar): "
                       + " · ".join(f"{k} {v}" for k, v in res["dists"].items())
                       + f". Patterns come from a BigQuery ML k-means on 100 dogs; "
                         f"{R['profiles_meta']['n_atypical']} atypical dog(s) fit none of them.")
        st.info("**Limits** — An estimate from memory is not a GPS measurement. The studies used short (15 s) "
                "straight-line walks, off lead, on a test ground. Patterns are loose landmarks: dogs form a "
                "continuum. Nothing here measures attachment or the quality of your relationship.")


# ---------------------------------------------------------------- tab 2: findings
with tab_data:
    st.subheader("1. Dogs follow their partner with a lag of about one second")
    lags = pd.DataFrame(F["lags"]).assign(partner=lambda x: x["partner"].map(PARTNER))
    st.dataframe(lags.rename(columns={"study": "Study", "partner": "Partner", "median": "Median lag (s)",
                                      "count": "Dogs"}), hide_index=True, use_container_width=True)

    w = next(r for r in F["within_dog"] if r["variable"] == "distance_mediane_m")
    st.subheader("2. The same dog stays about 3 times closer to a familiar dog than to a familiar human")
    st.write(f"20 dogs, each compared with itself: median distance **{w['median_with_dog']:.1f} m** with a "
             f"familiar dog vs **{w['median_with_human']:.1f} m** with a familiar human "
             f"(paired Wilcoxon test, p = {w['p_wilcoxon']:.3f}).")

    st.subheader("3. A hidden Markov model reveals 3 ways of walking")
    occ = pd.DataFrame(F["hmm_occupancy"]).assign(partner=lambda x: x["partner"].map(PARTNER))
    st.altair_chart(alt.Chart(occ).mark_bar(cornerRadiusEnd=4).encode(
        y=alt.Y("partner:N", title=None), x=alt.X("share:Q", axis=alt.Axis(format="%"), title="share of time"),
        color=alt.Color("partner:N", scale=alt.Scale(range=[BLUE, ORANGE]), legend=alt.Legend(orient="top")),
        row=alt.Row("state:N", title=None), tooltip=["state", "partner", alt.Tooltip("share:Q", format=".0%")],
    ).properties(height=50), use_container_width=True)
    st.caption("With a human, dogs spend more time “stopped, far” (sniffing while the human walks on). "
               "Checked beforehand on synthetic data: the HMM recovers the true hidden state 85% of the time.")

    st.subheader("4. No dog “types” — rather loose patterns")
    for p in R["profiles"]:
        st.markdown(f"- **{p['label']}** ({p['n_dogs']} dogs): " + "; ".join(p["description"]))

    st.subheader("5. Detecting the dog's reaction automatically: not yet at human level")
    ag = pd.DataFrame(F["latency_agreement"])[["comparaison", "accord_detection", "kappa_cohen"]]
    st.dataframe(ag.rename(columns={"comparaison": "Comparison", "accord_detection": "Agreement",
                                    "kappa_cohen": "Cohen's kappa"}), hide_index=True, use_container_width=True)

    st.subheader("6. What makes a dog's reaction detectable? (SHAP)")
    sh = pd.DataFrame(F["shap"])
    st.altair_chart(alt.Chart(sh).mark_bar(color=BLUE, cornerRadiusEnd=4).encode(
        y=alt.Y("variable:N", sort="-x", title=None), x=alt.X("importance_moyenne:Q", title="mean |SHAP| (log-odds)"),
        tooltip=["variable", alt.Tooltip("importance_moyenne:Q", format=".2f")]), use_container_width=True)
    st.caption("Dog-level validated model: AUC ≈ 0.6 only — read these as leads, not conclusions.")


# ---------------------------------------------------------------- tab 3: how
with tab_how:
    st.markdown("""
**Pipeline** — OSF data (3 GPS studies, 120 dogs) → Python (harmonization, quality checks, synthetic data)
→ **BigQuery** (SQL features, speed cross-correlation) → **BigQuery ML** (k-means, logistic regression,
`ML.GLOBAL_EXPLAIN`) → Python (HMM, automatic lag detection, exact SHAP, paired tests)
→ this app (**Streamlit**, containerised for **Cloud Run**) and a static twin on **Firebase Hosting**.

- Every method was first validated on synthetic dogs with known hidden profiles and states.
- Dog-level validation: a dog is never in both training and test sets.
- Privacy: the app only reads aggregated statistics (percentiles, shares, medians).
""")

st.divider()
st.caption("Data and measurement methods: Lamontagne et al., *Animal Cognition* 2023 (doi:10.1007/s10071-023-01750-9); "
           "*Animal Behaviour* 2025 (doi:10.1016/j.anbehav.2024.10.033); *Animals* 2025 (doi:10.3390/ani15040505); "
           "Lamontagne, veterinary thesis, Toulouse 2021 (dumas-04050785). Independent analysis by Corinne Bergès, "
           "not affiliated with the authors. Only aggregated statistics are used.")
