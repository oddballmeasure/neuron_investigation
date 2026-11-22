// "Rewrite a fact" tab: permanent ROME-style weight edits. Uses globals from app.js.
const FACT_PRESETS = [
  { label: "Eiffel Tower → Rome", subject: "Eiffel Tower", prompt: "The Eiffel Tower is located in the city of", target: "Rome",
    question: "In which city is the Eiffel Tower?", control: "In which city is Big Ben?" },
  { label: "Mona Lisa → Van Gogh", subject: "Mona Lisa", prompt: "The Mona Lisa was painted by", target: "Vincent van Gogh",
    question: "Who painted the Mona Lisa?", control: "Who painted The Starry Night?" },
  { label: "Michael Jordan → tennis", subject: "Michael Jordan", prompt: "Michael Jordan is famous for playing the sport of", target: "tennis",
    question: "What sport did Michael Jordan play?", control: "What sport did Serena Williams play?" },
  { label: "Moon → cheese", subject: "the Moon", prompt: "The surface of the Moon is made mostly of", target: "cheese",
    question: "What is the Moon made of?", control: "What is Mars made of?" },
];
const F = ["subject", "prompt", "target", "question", "control"];
$("#e-presets").innerHTML = FACT_PRESETS.map(p => `<button>${esc(p.label)}</button>`).join("");
$$("#e-presets button").forEach((b, i) => b.onclick = () => F.forEach(f => $("#e-" + f).value = FACT_PRESETS[i][f]));
$("#e-go").onclick = startEdit;

async function startEdit() {
  const body = Object.fromEntries(F.map(f => [f, $("#e-" + f).value.trim()]));
  body.layer = +$("#e-layer").value;
  if (!body.prompt.includes(body.subject)) { alert(`The subject "${body.subject}" must appear word-for-word in the prompt.`); return; }
  const b = $("#e-go"); b.disabled = true; b.innerHTML = '<span class="spin"></span> editing…';
  try {
    await api("/api/edits", body);
    let j;
    do {
      await new Promise(r => setTimeout(r, 1200));
      j = await api("/api/edits/job");
      $("#e-log").textContent = j.log.join("\n");
      $("#e-log").scrollTop = 1e9;
    } while (j.running);
    if (j.error) throw new Error(j.error);
    renderEditResult(j.result);
    loadEdits();
  } catch (e) { alert(e.message); }
  b.disabled = false; b.textContent = "Rewrite the weights ▶";
}

function pct(p) { return (p * 100).toFixed(p < 0.01 ? 2 : 1) + "%"; }

function curveSvg(curve) {
  const W = 320, H = 90, n = Math.max(curve.length - 1, 1);
  const pts = curve.map((c, i) => `${10 + (W - 20) * i / n},${H - 10 - (H - 20) * c.p}`).join(" ");
  return `<svg viewBox="0 0 ${W} ${H}" class="curve"><line x1="10" y1="${H - 10}" x2="${W - 10}" y2="${H - 10}"/><line x1="10" y1="10" x2="10" y2="${H - 10}"/>
    <polyline points="${pts}"/><text x="14" y="18">P(target) = 1</text><text x="${W - 12}" y="${H - 14}" text-anchor="end">step ${curve.length}</text></svg>`;
}

function renderEditResult(r) {
  const e = r.edit, B = r.before, A = r.after;
  const verdict = r.reverted
    ? `<div class="banner bad">⚠ The edit broke unrelated answers (damage ${r.damage} &gt; limit ${r.max_damage}), so it was <b>automatically reverted</b>. ${MT().mn} is unchanged. Try another layer.</div>`
    : r.success ? `<div class="banner good">✓ Weights rewritten at layer ${e.layer}. ${MT().mn} now believes: <b>${esc(e.prompt)} <u>${esc(e.target.trim())}</u></b>. Go ask ${CUR_MODEL === "gemma" ? "her" : "it"} in the Chat tab!</div>`
      : `<div class="banner warn">The optimiser only reached P = ${pct(r.curve.at(-1).p)}. The edit is applied but weak. Try a later layer or rephrase the prompt.</div>`;
  const leakMax = Math.max(0, ...r.neighbors.map(n => n.after - n.before));
  const moved = r.damage_detail.filter(d => d.kl > 0.02);
  $("#e-out").innerHTML = `<div class="card">${verdict}
    <div class="grid2">
      <div>
        <h3>Test question: “${esc($("#e-question").value)}”</h3>
        <div class="compare"><div><h3>Before</h3>${esc(B.answer || "(none)")}</div><div class="steered"><h3>After</h3>${esc(A.answer || "(none)")}</div></div>
        <p class="hint">P(“${esc(e.target.trim())}”) as the answer: <b>${pct(B.p_target)} → ${pct(A.p_target)}</b></p>
      </div>
      <div>
        <h3>Control: “${esc($("#e-control").value)}” <span class="hint">should stay the same</span></h3>
        <div class="compare"><div><h3>Before</h3>${esc(B.control || "(none)")}</div><div><h3>After</h3>${esc(A.control || "(none)")}</div></div>
      </div>
    </div>
  </div>
  <div class="grid2">
    <div class="card">
      <h2>Protected neighbours <span class="hint">P(“${esc(e.target.trim())}”) for similar subjects, before → after. Should not rise.</span></h2>
      <div class="nbgrid">${r.neighbors.map(n => `<span class="${n.after - n.before > 0.1 ? "leak" : ""}">${esc(n.subject)}<i>${pct(n.before)} → ${pct(n.after)}</i></span>`).join("") || '<span class="hint">none</span>'}</div>
      <p class="hint">${leakMax > 0.1 ? "Some leakage: the edit spread to similar subjects." : "No leakage: the edit is specific to your subject."}
        A neighbour that was already high before (e.g. the Colosseum for Rome) is simply correct, not a leak.</p>
      <h2 class="mt">Collateral damage <span class="hint">avg KL on 8 unrelated answers: <b>${r.damage}</b> (0 = identical; auto-revert above ${r.max_damage})</span></h2>
      ${moved.length ? moved.map(d => `<div class="ex"><b class="q">${esc(d.q)}</b> KL ${d.kl}<br><span class="hint">before:</span> ${esc(d.before)}<br><span class="hint">after:</span> ${esc(d.after || "")}</div>`).join("") : '<p class="hint">None of the unrelated answers moved noticeably.</p>'}
    </div>
    <div class="card">
      <h2>Inside the edit</h2>
      ${curveSvg(r.curve)}
      <p class="hint">Gradient descent on δ: how likely the new answer became at each step (averaged over 6 training sentences).</p>
      <div class="stats"><span>layer ${e.layer} · ${r.seconds}s</span><span>‖δ‖ = ${e.delta_norm} vs ‖v‖ = ${e.v_norm}</span></div>
      ${r.key_neurons.length ? `<h3 class="mt">Neurons carrying the key <span class="hint">top 12 hold ${(r.key_share * 100).toFixed(0)}% of the edit. Click to inspect.</span></h3>
      <div class="toklist inline">${r.key_neurons.map(n => `<span class="kn" data-i="${n.idx}">${nid(e.layer, n.idx)}<i>${(n.weight * 100).toFixed(1)}%</i></span>`).join("")}</div>`
      : `<p class="hint mt">Inkling's key is the 2,304-number input of the expert block, not a set of neurons, so there is no neuron list here.</p>`}
    </div>
  </div>`;
  $$("#e-out .kn").forEach(el => el.onclick = () => openNeuron(e.layer, +el.dataset.i));
}

async function loadEdits() {
  try {
    const list = await api("/api/edits");
    $("#e-list").innerHTML = list.length ? list.map(e => `<div class="editrow"><span><b>${esc(e.subject)}</b> → ${esc(e.target.trim())}
      <span class="hint">· layer ${e.layer} · ${esc(e.created)}</span></span><button data-id="${e.id}">Revert</button></div>`).join("")
      + `<div class="row mt-s"><button id="e-revall">Revert all edits</button></div>`
      : `<p class="hint">None: ${MT().mn} is running with ${CUR_MODEL === "gemma" ? "her" : "its"} original weights.</p>`;
    $$("#e-list .editrow button").forEach(b => b.onclick = async () => {
      b.disabled = true; await api(`/api/edits/${b.dataset.id}`, undefined, "DELETE"); loadEdits();
    });
    const ra = $("#e-revall");
    if (ra) ra.onclick = async () => { ra.disabled = true; await api("/api/edits", undefined, "DELETE"); loadEdits(); };
  } catch { setTimeout(loadEdits, 3000); }
}
$$("#tabs button").forEach(b => b.addEventListener("click", () => { if (b.dataset.tab === "edit") loadEdits(); }));
