"use strict";
// Dog-Sync — questionnaire logic (same logic as src/questionnaire.py) and findings page.
// Reads data.json: aggregated statistics only (percentiles, shares, medians, pattern centres).

const CHOICES = {
  q3: ["never", "sometimes", "often", "always"],
  q4: ["< 1 s", "1–2 s", "2–4 s", "doesn't react"],
  q6: ["closer", "the same", "further away"],
  q7: ["closer", "the same", "further away", "no dog friend"],
};
const REACTION_TO_LAG = {"< 1 s": 0.75, "1–2 s": 1.5, "2–4 s": 3.0, "doesn't react": 4.0};
const PARTNER = {familiar_dog: "familiar dog", familiar_human: "familiar human", owner: "owner"};
let DATA = null;

// ---------- helpers ----------
const $ = s => document.querySelector(s);
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
const fmt = (x, d = 1) => Number(x).toLocaleString("en-US", {maximumFractionDigits: d, minimumFractionDigits: d});
const pct = x => Math.round(x * 100) + "%";
const rng = r => r[0] === r[1] ? `${fmt(r[0])} m` : `${fmt(r[0])}–${fmt(r[1])} m`;

// Share (%) of studied dogs below v, read on the percentile grid (0..100).
// Ties (several percentiles equal to v): middle of the tied block, so equal values are not over- or under-ranked.
function percentileOf(v, q) {
  if (v < q[0]) return 0;
  if (v > q[q.length - 1]) return 100;
  const lo = q.findIndex(t => t >= v);
  if (q[lo] === v) {
    let hi = lo;
    while (hi + 1 < q.length && q[hi + 1] === v) hi++;
    return Math.round((lo + hi) / 2);
  }
  return Math.round((lo - 1) + (v - q[lo - 1]) / (q[lo] - q[lo - 1]));
}
// p = % of studied dogs below the value; always phrased from the more telling side
function rankText(p, more, less, who) {
  return p >= 50 ? `${more} than ${p}% ${who}` : `${less} than ${100 - p}% ${who}`;
}
function rangeText(pa, pb, more, less, who) {
  if (pa === pb) return rankText(pa, more, less, who) + ".";
  const side = p => p >= 50 ? `${more.toLowerCase()} than ${p}%` : `${less.toLowerCase()} than ${100 - p}%`;
  return `Depending on the walk: from ${side(pa)} to ${side(pb)} ${who}.`;
}

// ---------- hover tooltip ----------
const tip = $("#tip");
document.addEventListener("pointermove", e => {
  const t = e.target.closest("[data-tip]");
  if (!t) { tip.style.opacity = 0; return; }
  tip.textContent = t.dataset.tip;
  tip.style.left = Math.min(e.clientX + 12, innerWidth - tip.offsetWidth - 8) + "px";
  tip.style.top = (e.clientY + 14) + "px";
  tip.style.opacity = 1;
});

// ---------- charts ----------
// Distribution strip: 10th–90th percentile in grey, median tick, your dog's range in colour
function strip(q, a, b, unit) {
  const max = Math.max(q[95] * 1.15, b * 1.05, 1), W = 600, x = v => 10 + (W - 20) * Math.min(v, max) / max;
  const ticks = [];
  for (let t = 0; t <= max; t += max > 20 ? 5 : max > 8 ? 2 : 1)
    ticks.push(`<text x="${x(t)}" y="44" text-anchor="middle" font-size="11" fill="var(--ink-2)">${t}</text>`);
  return `<div class="strip"><svg viewBox="0 0 ${W} 48" role="img"
      aria-label="Studied dogs: median ${fmt(q[50])} ${unit}; your dog ${fmt(a)}–${fmt(b)} ${unit}">
    <rect x="${x(q[10])}" y="12" width="${x(q[90]) - x(q[10])}" height="12" rx="4" fill="var(--muted)"
      data-tip="80% of studied dogs: ${fmt(q[10])} to ${fmt(q[90])} ${unit}"/>
    <line x1="${x(q[50])}" x2="${x(q[50])}" y1="6" y2="30" stroke="var(--ink-2)" stroke-width="2"
      data-tip="Median of studied dogs: ${fmt(q[50])} ${unit}"/>
    <rect x="${x(a) - 4}" y="9" width="${Math.max(x(b) - x(a), 0) + 8}" height="18" rx="9" fill="var(--s1)"
      stroke="var(--surface)" stroke-width="2" data-tip="Your dog: ${fmt(a)}${b !== a ? "–" + fmt(b) : ""} ${unit}"/>
    ${ticks.join("")}
  </svg></div>`;
}
function sharesBars(shares, answer) {
  const max = Math.max(...Object.values(shares), 0.01);
  return `<div class="shares">${Object.entries(shares).map(([k, v]) => `
    <span>${esc(k)}</span>
    <div class="bar ${k === answer ? "on" : ""}" style="width:${(v / max) * 100}%"
      data-tip="${esc(k)}: ${pct(v)} of studied dogs"></div>
    <span class="num">${pct(v)}</span>`).join("")}</div>`;
}

// ---------- evaluation (mirrors src/questionnaire.py) ----------
function evaluate(a) {
  const R = DATA.reference, Q = R.quantiles, n = R.n_dogs.protocole_marche, items = [];

  let pa = percentileOf(a.q1[0], Q.dist_slow_m), pb = percentileOf(a.q1[1], Q.dist_slow_m);
  let extra = "";
  if (a.breed === "shepherd") {
    const sa = percentileOf(a.q1[0], Q.dist_slow_m_shepherd), sb = percentileOf(a.q1[1], Q.dist_slow_m_shepherd);
    extra = ` Among the ${R.n_shepherds} shepherds: ` + (sa === sb
      ? rankText(sa, "further", "closer", "of them") + "."
      : `from ${rankText(sa, "further", "closer", "")} to ${rankText(sb, "further", "closer", "")} of them.`);
  }
  items.push({q: "Distance while walking", ans: `${rng(a.q1)} (${a.ctx})`,
    pos: rangeText(pa, pb, "Further", "Closer", `of the ${n} studied dogs at a slow walk`) + extra,
    research: `Median distance of studied dogs: ${fmt(Q.dist_slow_m[50])} m (15-second straight-line walks).`,
    viz: strip(Q.dist_slow_m, a.q1[0], a.q1[1], "m")});

  pa = percentileOf(a.q2[0], Q.dist_static_m); pb = percentileOf(a.q2[1], Q.dist_static_m);
  items.push({q: "Distance when you stop", ans: rng(a.q2),
    pos: rangeText(pa, pb, "Further", "Closer", "of studied dogs when standing still"),
    research: `Dogs come closer when the human stops: median ${fmt(Q.dist_static_m[50])} m vs ${fmt(Q.dist_slow_m[50])} m while walking.`,
    viz: strip(Q.dist_static_m, a.q2[0], a.q2[1], "m")});

  let sh = R.shares.close_when_stop;
  items.push({q: "Right by you when you stop", ans: a.q3,
    pos: `“${a.q3}”: true for ${pct(sh[a.q3] || 0)} of studied dogs.`,
    research: "Share of time spent within 1 m during 15 s of standing still, measured by GPS.",
    viz: sharesBars(sh, a.q3)});

  sh = R.shares.reaction;
  items.push({q: "Reaction time when you speed up", ans: a.q4,
    pos: `“${a.q4}”: true for ${pct(sh[a.q4] || 0)} of studied dogs.`,
    research: "Lag coded by the researchers (GPS + video). “Doesn't react” = no clear change detected.",
    viz: sharesBars(sh, a.q4)});

  const p5 = percentileOf(a.q5, Q.gazes_per_min);
  items.push({q: "Looks at you", ans: `${fmt(a.q5)} / min`,
    pos: rankText(p5, "Looks at you more often", "Looks at you less often", `of the ${R.n_dogs.regards} observed dogs`) + ".",
    research: `Median: ${fmt(Q.gazes_per_min[50])} gaze alternations / min, counted over 15-second walks on ground the dog
      did not always know. On a usual walk, a dog probably looks less often.`,
    viz: strip(Q.gazes_per_min, a.q5, a.q5, "/min")});

  const g = R.group_vs_alone;
  items.push({q: "With other people", ans: a.q6,
    pos: "Not measurable within the same dog in these studies (different dogs were tested alone or in a group).",
    research: `Dogs tested with their owner alone: ${fmt(g.median_alone_m)} m; in a group of 3 or 5 people: ${fmt(g.median_group_m)} m (medians).`});

  const f = R.familiar_dog_2025;
  if (a.q7 !== "no dog friend") {
    const s7 = a.q7 === "closer" ? f.share_closer_to_dog : a.q7 === "further away" ? f.share_farther_from_dog
               : 1 - f.share_closer_to_dog - f.share_farther_from_dog;
    items.push({q: "With a familiar dog", ans: a.q7,
      pos: `“${a.q7}”: true for ${pct(s7)} of the ${R.n_dogs.partenaires_2025} dogs compared with themselves.`,
      research: `Medians: ${fmt(f.median_dist_dog_m)} m from a familiar dog vs ${fmt(f.median_dist_human_m)} m from a familiar human.`});
  }

  // Closest pattern: distances (middle of range) + reaction time, in standardized space
  const meta = R.profiles_meta, mid = r => r[0] > 0 ? Math.sqrt(r[0] * r[1]) : (r[0] + r[1]) / 2;
  const x = {log_dist_walk: Math.log(mid(a.q1) + 0.1), log_dist_static: Math.log(mid(a.q2) + 0.1),
             best_lag_s: REACTION_TO_LAG[a.q4]};
  const d = R.profiles.map(p => Math.sqrt(meta.features.reduce((s, k) =>
              s + ((x[k] - p.center[k]) / meta.sd[k]) ** 2, 0)));
  const bi = d.indexOf(Math.min(...d)), best = R.profiles[bi];
  const names = {log_dist_walk: ["while walking", v => Math.exp(v) - 0.1, "m"],
                 log_dist_static: ["when you stop", v => Math.exp(v) - 0.1, "m"],
                 best_lag_s: ["reaction time", v => v, "s"]};
  const diffs = meta.features.filter(k => Math.abs((x[k] - best.center[k]) / meta.sd[k]) > 1).map(k => {
    const [nm, inv, u] = names[k];
    return `${nm}: ${esc(a.name)} ~${fmt(inv(x[k]))} ${u} vs ~${fmt(inv(best.center[k]))} ${u} for this pattern`;
  });
  return {items, best, diffs, dists: d};
}

function render(a) {
  const r = evaluate(a), R = DATA.reference;
  $("#results").innerHTML = `
    <h2>Results for ${esc(a.name)}</h2>
    ${r.items.map(it => `<div class="card"><h3>${esc(it.q)} — ${esc(it.ans)}</h3>
      <p class="pos">${it.pos}</p>${it.viz || ""}<p class="research">${it.research}</p></div>`).join("")}
    <div class="card profile"><h3>Closest pattern: ${esc(r.best.label)} (${r.best.n_dogs} dogs)</h3>
      <ul class="tight">${r.best.description.map(s => `<li>${esc(s)}</li>`).join("")}</ul>
      ${r.diffs.length ? `<p><b>Where your dog clearly differs:</b></p><ul class="tight">${r.diffs.map(s => `<li>${s}</li>`).join("")}</ul>` : ""}
      <p class="research">Distance to each pattern (smaller = more similar):
        ${R.profiles.map((p, i) => `${esc(p.label)} ${fmt(r.dists[i], 2)}`).join(" · ")}.
        Patterns come from a BigQuery ML k-means on 100 dogs; ${R.profiles_meta.n_atypical} atypical dog(s) fit none of them.</p>
    </div>
    <div class="card limits"><h3>Limits</h3><ul class="tight">
      <li>An estimate from memory is not a GPS measurement: these results place an impression, not a measurement.</li>
      <li>The studies used short (15 s) straight-line walks, off lead, on a test ground.</li>
      <li>The patterns are loose landmarks: the studied dogs form a continuum.</li>
      <li>Nothing here measures attachment or the quality of your relationship.</li></ul></div>`;
  $("#results").scrollIntoView({behavior: "smooth"});
}

// ---------- "What the data say" ----------
function renderData() {
  const F = DATA.findings, R = DATA.reference;
  const studyName = {2023: "2023 (60 dogs, owner alone / + 2 people)", 2024: "2024 (40 dogs, owner alone / + 4 people)",
                     2025: "2025 (20 dogs, 5-min free walk)"};
  const lagRows = F.lags.map(l => `<tr><td>${studyName[l.study]}</td><td>${PARTNER[l.partner]}</td>
      <td class="num">${fmt(l.median, 2)} s</td></tr>`).join("");
  const states = F.hmm_states.map(s => s.state);
  const occ = (st, p) => (F.hmm_occupancy.find(o => o.state === st && o.partner === p) || {}).share || 0;
  const maxOcc = Math.max(...F.hmm_occupancy.map(o => o.share));
  const occBars = states.map(st => {
    const s = F.hmm_states.find(x => x.state === st);
    return `<tr><td>${esc(st)}<div class="hint">${fmt(s.dog_speed, 1)} m/s · ${fmt(s.distance_m, 1)} m</div></td>
      <td style="width:55%">${["familiar_dog", "familiar_human"].map((p, i) => `
        <div style="display:flex;align-items:center;gap:8px;margin:3px 0">
          <div style="height:12px;border-radius:0 4px 4px 0;width:${occ(st, p) / maxOcc * 85}%;background:var(--s${i + 1})"
            data-tip="With a ${PARTNER[p]}: ${pct(occ(st, p))} of the time"></div>
          <span class="hint">${pct(occ(st, p))}</span></div>`).join("")}</td></tr>`;
  }).join("");
  const dist = F.within_dog.find(r => r.variable === "distance_mediane_m");
  const ag = F.latency_agreement;
  const shapMax = Math.max(...F.shap.map(s => s.importance_moyenne));

  $("#tab-data").innerHTML = `
    <div class="card"><h3>1. Dogs follow their partner with a lag of about one second</h3>
      <p>Cross-correlation of dog and human speeds (computed in SQL in BigQuery): the time shift that best aligns the two curves.</p>
      <table><tr><th>Study</th><th>Partner</th><th class="num">Median lag</th></tr>${lagRows}</table>
      <p class="research">With a familiar dog the median lag is shorter (0.5 s vs 0.75 s), but the difference is not significant on 20 dogs.</p></div>

    <div class="card"><h3>2. The same dog stays about 3 times closer to a familiar dog than to a familiar human</h3>
      <p>20 dogs, each compared with itself: median distance <b>${fmt(dist.median_with_dog)} m</b> with a familiar dog vs
        <b>${fmt(dist.median_with_human)} m</b> with a familiar human (paired Wilcoxon test, p = ${fmt(dist.p_wilcoxon, 3)}).</p></div>

    <div class="card"><h3>3. A hidden Markov model reveals 3 ways of walking</h3>
      <p>On the 5-minute free walks (2025), the HMM assigns every quarter-second to a hidden state, named after its median values.</p>
      <div class="legend"><span><i style="background:var(--s1)"></i>with a familiar dog</span>
        <span><i style="background:var(--s2)"></i>with a familiar human</span></div>
      <table><tr><th>State</th><th>Share of time (mean over dogs)</th></tr>${occBars}</table>
      <p class="research">With a human, dogs spend more time “stopped, far” (sniffing while the human walks on), in longer episodes.
        Checked beforehand: on synthetic data the HMM recovers the true hidden state 85% of the time.</p></div>

    <div class="card"><h3>4. No dog “types” — rather loose patterns</h3>
      <p>BigQuery ML k-means on 100 dogs: groups are poorly separated (Davies-Bouldin index ≈ 1.6, vs ≈ 1.0 on synthetic data
        where profiles really exist). Three patterns emerge:</p>
      <ul class="tight">${R.profiles.map(p => `<li><b>${esc(p.label)}</b> (${p.n_dogs} dogs): ${p.description.map(esc).join("; ")}</li>`).join("")}</ul></div>

    <div class="card"><h3>5. Detecting the dog's reaction automatically: not yet at human level</h3>
      <table><tr><th>Comparison</th><th class="num">Agreement</th><th class="num">Cohen's kappa</th></tr>
        ${ag.map(r => `<tr><td>${esc(r.comparaison)}</td><td class="num">${pct(r.accord_detection)}</td>
          <td class="num">${fmt(r.kappa_cohen, 2)}</td></tr>`).join("")}</table>
      <p class="research">The two human observers agree perfectly: they combine GPS and video (change of gait).
        A detector based on GPS speed alone is not enough — an accelerometer (gaits) would be the next step.</p></div>

    <div class="card"><h3>6. What makes a dog's reaction detectable? (SHAP)</h3>
      <div class="shares">${F.shap.map(s => `<span>${esc(s.variable)}</span>
        <div class="bar on" style="width:${s.importance_moyenne / shapMax * 100}%" data-tip="${esc(s.variable)}: ${fmt(s.importance_moyenne, 2)}"></div>
        <span class="num">${fmt(s.importance_moyenne, 2)}</span>`).join("")}</div>
      <p class="research">Dog-level validated model: AUC ≈ 0.6 only. Read these importances as leads, not conclusions: on synthetic data,
        features with no effect also got non-zero importance.</p></div>`;
}

// ---------- form ----------
function buildChoices() {
  document.querySelectorAll(".choices").forEach(c => {
    const n = c.dataset.name;
    c.innerHTML = CHOICES[n].map((v, i) => `<label><input type="radio" name="${n}" value="${esc(v)}" ${i === 0 ? "required" : ""}>
      <span>${esc(v)}</span></label>`).join("");
  });
}
function readForm() {
  const v = id => parseFloat($("#" + id).value), r = n => (document.querySelector(`input[name=${n}]:checked`) || {}).value;
  const sort = (a, b) => [Math.min(a, b), Math.max(a, b)];
  return {name: $("#name").value.trim() || "your dog", q1: sort(v("q1a"), v("q1b")), q2: sort(v("q2a"), v("q2b")),
          ctx: $("#ctx").value, q3: r("q3"), q4: r("q4"), q5: v("q5"), q6: r("q6"), q7: r("q7"),
          age: v("age"), sex: $("#sex").value, breed: $("#breed").value};
}
function fillTobie() {
  const set = (id, x) => { $("#" + id).value = x; };
  set("name", "Tobie"); set("q1a", 3); set("q1b", 10); set("q2a", 1); set("q2b", 1); set("q5", 2);
  set("age", 4); set("sex", "F"); set("breed", "shepherd"); set("ctx", "forest / countryside");
  const pick = (n, val) => { document.querySelector(`input[name=${n}][value="${val}"]`).checked = true; };
  pick("q3", "always"); pick("q4", "< 1 s"); pick("q6", "closer"); pick("q7", "further away");
}

document.querySelectorAll("nav button").forEach(b => b.addEventListener("click", () => {
  document.querySelectorAll("nav button").forEach(x => x.setAttribute("aria-selected", x === b));
  ["dog", "data", "how"].forEach(t => { $("#tab-" + t).hidden = t !== b.dataset.tab; });
}));
$("#form").addEventListener("submit", e => { e.preventDefault(); render(readForm()); });
$("#example").addEventListener("click", () => { fillTobie(); render(readForm()); });

buildChoices();
fetch("data.json").then(r => r.json()).then(d => { DATA = d; renderData(); })
  .catch(() => { $("#results").innerHTML = `<div class="card">Could not load data.json.
    Open the page through a web server (python -m http.server), not by double-clicking the file.</div>`; });
