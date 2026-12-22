const $ = s => document.querySelector(s);
const view = $("#view");
const pct = v => Math.round(v * 100) + "%";
const n3 = v => v.toFixed(3);
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
const COLORS = ["#94a3b8", "#f59e0b", "#10b981", "#2563eb", "#ec4899", "#8b5cf6"];
let R, stage = "semester1";

const night = on => {
  document.documentElement.classList.toggle("night", on);
  $("#night").textContent = on ? "Day mode" : "Night mode";
};
try { night(localStorage.getItem("night") === "1"); } catch (e) {}
$("#night").onclick = () => {
  const on = !document.documentElement.classList.contains("night");
  night(on);
  try { localStorage.setItem("night", on ? "1" : "0"); } catch (e) {}
};

const S = () => R.stages[stage];
const win = () => S().models[S().winner];
const stageSwitch = () => `<div class="seg" role="group" aria-label="Stage">
  <button type="button" data-stage="admission" aria-pressed="${stage === "admission"}">At admission</button>
  <button type="button" data-stage="semester1" aria-pressed="${stage === "semester1"}">After semester 1</button></div>`;
const bar = (label, v, text, max = 1) =>
  `<div class="bar"><span>${esc(label)}</span><i><em style="width:${Math.max(0, v / max) * 100}%"></em></i><span>${text}</span></div>`;

function lineChart(series, {xLabel, yLabel, yMin = 0, yMax = 1, xTicks, label}) {
  const W = 480, H = 290, L = 46, B = 40, T = 10, Rm = 14;
  const x = v => L + v * (W - L - Rm), y = v => T + (1 - (v - yMin) / (yMax - yMin)) * (H - T - B);
  let g = "";
  for (let i = 0; i <= 4; i++) {
    const v = yMin + (yMax - yMin) * i / 4;
    g += `<line x1="${L}" x2="${W - Rm}" y1="${y(v)}" y2="${y(v)}" stroke="var(--line)" opacity=".6"/><text x="${L - 6}" y="${y(v) + 4}" text-anchor="end">${v.toFixed(2)}</text>`;
  }
  (xTicks || [[0, "0"], [.25, ".25"], [.5, ".5"], [.75, ".75"], [1, "1"]]).forEach(([p, t]) =>
    g += `<text x="${x(p)}" y="${H - B + 16}" text-anchor="middle">${t}</text>`);
  series.forEach(s => g += `<polyline fill="none" stroke="${s.color}" stroke-width="2.2" points="${s.points.map(([a, b]) => x(a) + "," + y(b)).join(" ")}"/>`);
  g += `<text x="${(L + W) / 2}" y="${H - 6}" text-anchor="middle">${xLabel}</text><text transform="translate(12 ${H / 2 - 10}) rotate(-90)" text-anchor="middle">${yLabel}</text>`;
  return `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="${label}">${g}</svg>
    <div class="legend">${series.map(s => `<span style="--c:${s.color}">${s.name}</span>`).join("")}</div>`;
}

const pages = {
  home() {
    const a = R.stages.admission, s = R.stages.semester1;
    const am = a.models[a.winner].test, sm = s.models[s.winner].test;
    view.innerHTML = `<section class="card hero">
      <h1>A counsellor cannot meet every student. Who should come first?</h1>
      <p>This tool estimates each student's risk of dropping out, at two moments: on the day they join, and again after their first semester. The point is to offer help early.</p>
      <p><a class="btn primary" href="#predict">Check a student</a> <a class="btn" href="#why">See why this model</a></p>
      <div class="facts">
        <div><b>${R.rows.toLocaleString()}</b><span>students with a known outcome</span></div>
        <div><b>${pct(R.dropout_rate)}</b><span>of them dropped out</span></div>
        <div><b>${am.auc.toFixed(2)}</b><span>test ROC-AUC at admission</span></div>
        <div><b>${sm.auc.toFixed(2)}</b><span>test ROC-AUC after semester 1</span></div>
      </div></section>
      <div class="grid">
        <section class="card"><h2>What one semester buys</h2>
          <p>At the alert level used here, the admission model finds ${pct(a.at_threshold.recall)} of students who later drop out, but only ${pct(a.at_threshold.precision)} of its alerts are right.</p>
          <p>After semester 1 it finds ${pct(s.at_threshold.recall)}, and ${pct(s.at_threshold.precision)} of alerts are right. Waiting gives a far better list; acting at admission gives more time.</p></section>
        <section class="card"><h2>What was compared</h2>
          <p>A single decision tree, bagging, random forest, AdaBoost and gradient boosting, with logistic regression as a plain baseline.</p>
          <p class="muted">Models were tuned and chosen by 5-fold cross-validation on ${R.train.toLocaleString()} students. The other ${R.test} were kept aside for the final check.</p></section>
      </div>`;
  },

  predict() {
    const d = R.defaults, sem = stage === "semester1";
    const num = (k, min, max, step = 1) => `<label>${R.labels[k]}<input name="${k}" type="number" min="${min}" max="${max}" step="${step}" value="${d[k]}" required></label>`;
    const yn = k => `<label>${R.labels[k]}<select name="${k}"><option value="1" ${d[k] == 1 ? "selected" : ""}>Yes</option><option value="0" ${d[k] == 0 ? "selected" : ""}>No</option></select></label>`;
    view.innerHTML = `${stageSwitch()}<div class="grid">
      <form class="card" id="form"><h2>Student details</h2>
        <p class="muted">Pre-filled with a typical student. <button type="button" class="pill" id="struggle">Try a struggling student</button></p>
        <div class="fields">
          <label>Course<select name="course">${R.courses.map((c, i) => `<option value="${i + 1}" ${d.course == i + 1 ? "selected" : ""}>${c}</option>`).join("")}</select></label>
          ${num("age", 17, 70)}${num("application_order", 0, 9)}${yn("daytime")}${yn("scholarship")}${yn("displaced")}
          ${sem ? yn("fees_paid") + yn("debtor") + num("enrolled", 0, 30) + num("evaluations", 0, 50) + num("approved", 0, 30) + num("grade", 0, 20, 0.01) : ""}
        </div><p style="margin-top:14px"><button class="go">Estimate risk</button></p></form>
      <section class="card" id="result" aria-live="polite"><h2>Result</h2><p class="muted">The estimate appears here.</p></section></div>`;
    $("#form").onsubmit = e => { e.preventDefault(); predict(); };
    $("#struggle").onclick = () => {
      const f = $("#form"), v = {age: 24, scholarship: 0, fees_paid: 1, debtor: 0, enrolled: 6, evaluations: 8, approved: 3, grade: 11};
      Object.entries(v).forEach(([k, x]) => { if (f.elements[k]) f.elements[k].value = x; });
      predict();
    };
    predict();
  },

  compare() {
    const m = S().models, names = Object.keys(m);
    view.innerHTML = `${stageSwitch()}
      <section class="card"><h2>All models, same data split</h2><div class="scroll"><table>
        <tr><th>Model</th><th>CV AUC</th><th>Train AUC</th><th>Test AUC</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>Brier</th><th>Fit (s)</th></tr>
        ${names.map(n => { const r = m[n], t = r.test; return `<tr class="${n === S().winner ? "win" : ""}"><td>${n}</td><td>${n3(r.cv_auc)} ± ${n3(r.cv_std)}</td><td>${n3(r.train_auc)}</td><td>${n3(t.auc)}</td><td>${n3(t.accuracy)}</td><td>${n3(t.precision)}</td><td>${n3(t.recall)}</td><td>${n3(t.f1)}</td><td>${n3(t.brier)}</td><td>${r.fit_seconds}</td></tr>`; }).join("")}
      </table></div>
      <p class="muted" style="margin-top:10px">Highlighted row: chosen by cross-validation. Accuracy, precision, recall and F1 here use a 0.50 cut-off. Lower Brier score means better probabilities. Fit time depends on the machine.</p></section>
      <div class="grid">
        <section class="card"><h2>ROC curves on test data</h2>${lineChart(names.map((n, i) => ({name: n, color: COLORS[i], points: m[n].roc})), {xLabel: "False alarm rate", yLabel: "Dropouts caught", label: "ROC curves for all models"})}</section>
        <section class="card"><h2>More trees: bagging against boosting</h2>${lineChart(
          [["Bagging", "bagging", "#10b981"], ["Gradient boosting", "boosting", "#2563eb"]].map(([name, k, color]) => ({name, color, points: R.curve.map((c, i) => [i / (R.curve.length - 1), c[k]])})),
          {xLabel: "Number of trees", yLabel: "Test ROC-AUC", yMin: .82, yMax: .97, xTicks: R.curve.map((c, i) => [i / (R.curve.length - 1), c.trees]), label: "Test AUC as trees are added"})}
          <p class="muted">After semester 1 features. Bagging starts from one deep, unstable tree and improves as averaging cancels its noise. Boosting adds small trees that fix earlier errors. This chart is for learning and was not used to choose the model.</p></section>
      </div>`;
  },

  why() {
    const s = S(), w = s.winner, r = win(), t = s.at_threshold, m = s.models;
    const [[tn, fp], [fn, tp]] = t.confusion, top = s.importance.slice(0, 6);
    const close = Object.keys(m).filter(n => n !== w && m[w].cv_auc - m[n].cv_auc <= m[w].cv_std);
    view.innerHTML = `${stageSwitch()}
      <section class="card"><h2>Chosen: ${w}</h2>
        <p>It had the highest cross-validation ROC-AUC (${n3(r.cv_auc)}). The rule was fixed in the code before looking at test results.</p>
        <p>${close.length ? `Honestly, the lead is small. ${close.join(", ")} ${close.length > 1 ? "are" : "is"} within one standard deviation, so this is not proof that the winner is truly better.` : "No other model came within one standard deviation."}</p>
        <h3>Why it suits this problem</h3>
        <p>The data mixes course codes, yes/no flags and counts. Trees split on these without scaling and can pick up combinations. A random forest averages many different trees, which steadies the unstable answers of a single one. It gives a risk score that can rank students for follow-up.</p>
        <h3>Where it does not suit</h3>
        <p>It is harder to explain than one small tree, its file is larger, and it learned from one institution only.</p></section>
      <div class="grid two">
        <section class="card"><h2>What the model relies on</h2>${top.map(f => bar(f.label, f.drop, f.drop.toFixed(3), top[0].drop)).join("")}
          <p class="muted">Permutation importance: how much test AUC falls when that column is shuffled. It shows reliance, not cause. Related columns share credit.</p></section>
        <section class="card"><h2>At an alert level of ${pct(s.threshold)}</h2><div class="scroll"><table>
          <tr><th></th><th>Not flagged</th><th>Flagged</th></tr>
          <tr><td>Graduated</td><td>${tn}</td><td>${fp}</td></tr><tr><td>Dropped out</td><td>${fn}</td><td>${tp}</td></tr></table></div>
          <p style="margin-top:10px">${tp} of ${tp + fn} dropouts are caught, at the cost of ${fp} unneeded check-ins.</p>
          <p class="muted">The cut-off was picked on training data to weigh a missed dropout more than a false alarm.</p></section>
        <section class="card"><h2>Fairness check</h2><div class="scroll"><table><tr><th>Group</th><th>Students</th><th>Dropped out</th><th>Caught</th><th>False alarms</th></tr>
          ${Object.entries(s.audit).map(([g, a]) => `<tr><td>${g}</td><td>${a.students}</td><td>${pct(a.dropout_rate)}</td><td>${pct(a.recall)}</td><td>${pct(a.false_alarm_rate)}</td></tr>`).join("")}</table></div>
          <p class="muted">Gender is not a model input, yet error rates still differ. A real deployment would need to investigate this.</p></section>
        <section class="card"><h2>Limits</h2>
          <p>Students still enrolled were left out, so the model has not seen slow finishers.</p>
          <p>The data does not say exactly when fee and debt flags were recorded. Removing both gives a test AUC of ${n3(R.ablation_no_finance_auc)} after semester 1, against ${n3(R.stages.semester1.models[R.stages.semester1.winner].test.auc)} with them.</p>
          <p>Scores are risk estimates and were not separately calibrated.</p></section>
      </div>`;
  },

  how() {
    const node = (t, tag) => `<li>${tag ? `<b>${tag}:</b> ` : ""}${t.rule ? esc(t.rule) + "?" : "Leaf"} <span class="tag ${t.risk >= .5 ? "bad" : t.risk >= .2 ? "warn" : "ok"}">${pct(t.risk)} dropped out</span> <span class="muted">${t.n} students</span>${t.rule ? `<ul>${node(t.yes, "Yes")}${node(t.no, "No")}</ul>` : ""}</li>`;
    view.innerHTML = `<section class="card"><h2>A real tree from this data</h2>
      <p class="muted">Three levels, trained on semester 1 information. At each step it picks the question that leaves the two groups least mixed (lowest Gini impurity).</p>
      <div class="scroll"><ul class="tree">${node(R.tree)}</ul></div></section>
      <div class="grid">
        <section class="card"><h2>Decision tree</h2><p>Asks one question at a time. Easy to read. If grown deep it memorises the training data, and small data changes can reshape it.</p></section>
        <section class="card"><h2>Bagging</h2><p>Trains many trees on random resamples of the students, drawn with replacement, then averages them. Mainly lowers variance.</p></section>
        <section class="card"><h2>Random forest</h2><p>Bagging, plus each split may only look at a random few features. The trees disagree more, so averaging helps more.</p></section>
        <section class="card"><h2>Boosting</h2><p>Trees are added one after another. AdaBoost gives more weight to students it got wrong. Gradient boosting fits each new tree to the remaining error. Mainly lowers bias.</p></section>
      </div>`;
  },

  test() {
    view.innerHTML = `${stageSwitch()}<section class="card"><h2>Students the models never trained on</h2>
      <p class="muted">40 of the ${R.test} held-out students. Select a row to score it and compare with what really happened.</p>
      <p id="verdict" aria-live="polite">No student selected.</p><div class="scroll"><table>
      <tr><th>Student</th><th>Course</th><th>Age</th>${stage === "semester1" ? "<th>Passed / enrolled</th><th>Grade</th>" : "<th>Scholarship</th>"}<th>Actual</th></tr>
      ${R.samples.map(s => `<tr class="pick" tabindex="0" data-id="${s.id}"><td>#${s.id}</td><td>${R.courses[s.course - 1]}</td><td>${s.age}</td>${stage === "semester1" ? `<td>${s.approved} / ${s.enrolled}</td><td>${s.grade.toFixed(1)}</td>` : `<td>${s.scholarship ? "Yes" : "No"}</td>`}<td>${s.actual ? "Dropped out" : "Graduated"}</td></tr>`).join("")}
      </table></div></section>`;
  }
};

async function predict() {
  const form = $("#form"), box = $("#result");
  if (!form.reportValidity()) return;
  const student = Object.fromEntries([...new FormData(form)].map(([k, v]) => [k, Number(v)]));
  box.innerHTML = "<h2>Result</h2><p class='muted'>Calculating...</p>";
  try {
    const res = await fetch("/api/predict", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({stage, student})});
    const o = await res.json();
    if (!res.ok) throw new Error(o.detail?.[0]?.msg?.replace("Value error, ", "") || "Check the values and try again.");
    box.innerHTML = `<h2>Estimated dropout risk</h2><div class="big">${pct(o.risk)}</div>
      <p><span class="tag ${o.flag ? "bad" : "ok"}">${o.flag ? "Suggest a check-in" : "No alert"}</span> <span class="muted">alert level ${pct(o.threshold)}, ${o.winner}</span></p>
      <h3>What moves this score</h3>
      ${o.effects.length ? o.effects.map(e => `<p style="margin:2px 0">${esc(e.label)} <span class="tag ${e.change > 0 ? "bad" : "ok"}">${e.change > 0 ? "+" : "−"}${Math.round(Math.abs(e.change) * 100)} points</span></p>`).join("") : "<p class='muted'>This student scores much like a typical one.</p>"}
      <p class="muted">Each line compares this value with a typical student's. It describes the model, not the cause.</p>
      <h3>Same student, every model</h3>${Object.entries(o.models).map(([n, v]) => bar(n, v, pct(v))).join("")}`;
  } catch (err) {
    box.innerHTML = `<h2>Result</h2><p class="tag bad">${esc(err.message)}</p>`;
  }
}

async function pick(row) {
  const out = $("#verdict");
  try {
    const res = await fetch(`/api/samples/${row.dataset.id}?stage=${stage}`);
    if (!res.ok) throw new Error();
    const o = await res.json(), right = o.flag === Boolean(o.actual);
    out.innerHTML = `Student #${Number(row.dataset.id)}: <b>${pct(o.risk)}</b> risk, ${o.flag ? "flagged" : "not flagged"}. Actually ${o.actual ? "dropped out" : "graduated"}. <span class="tag ${right ? "ok" : "bad"}">${right ? "Correct call" : o.flag ? "False alarm" : "Missed"}</span>`;
    out.scrollIntoView({block: "nearest"});
  } catch (e) { out.textContent = "Could not score this student. Try again."; }
}

view.addEventListener("click", e => {
  const b = e.target.closest("[data-stage]");
  if (b) { stage = b.dataset.stage; route(); return; }
  const row = e.target.closest("tr.pick");
  if (row) pick(row);
});
view.addEventListener("keydown", e => {
  const row = e.target.closest("tr.pick");
  if (row && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); pick(row); }
});

function route() {
  const name = pages[location.hash.slice(1)] ? location.hash.slice(1) : "home";
  document.querySelectorAll(".tabs a").forEach(a => a.getAttribute("href") === "#" + name ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current"));
  pages[name]();
}

fetch("/api/report").then(r => { if (!r.ok) throw new Error(); return r.json(); }).then(data => {
  R = data;
  $("#status").hidden = true;
  addEventListener("hashchange", route);
  route();
}).catch(() => $("#status").textContent = "Could not load results. Refresh the page in a moment.");
