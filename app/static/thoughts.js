// Thoughts tab: from the model's hidden reasoning to the neurons behind it, and back.
//
// 1. Generate a reply with thinking on (or reuse a Chat reply).
// 2. /api/thoughtmap runs the whole transcript through the model once, cuts it into
//    steps (lines / sentences of the prompt, the thinking and the answer) and returns,
//    per step, the neurons most active on it ("strongest") and the ones that switch on
//    for THIS step more than for the rest of the reply ("most specific"), with labels.
// 3. Click a neuron to light up every token where it fires (neuron -> thought), or
//    re-run the thinking with it silenced / boosted.

let TMAP = null, TM_TRACE = null, TM_Q = "", TM_STEP = 0, TM_TOK = null, TM_MODE = "specific";
let TM_NEURON = null;  // {l, n, acts}

const TM_KIND = { prompt: "prompt", thought: "thinking", answer: "answer", tool_call: "tool call", tool_response: "tool response" };
const tmLabel = (l, n) => (TMAP && TMAP.labels[`${l}:${n}`]) || {};
const tmShort = arr => (arr || []).map(t => `<span class="lt">${showTok(t)}</span>`).join("");
// atlas contexts: "…city of [Paris]"
const tmCtx = (ctx, n = 3) => (ctx || []).slice(0, n).map(([b, t]) => `<span class="lctx">…${esc(b.replace(/\n/g, " "))}<b>${showTok(t)}</b></span>`).join("");

function tmStatus(html) { $("#tm-status").innerHTML = html; }

$("#tm-go").onclick = async () => {
  const q = $("#tm-q").value.trim(); if (!q) return;
  const b = $("#tm-go"); b.disabled = true;
  const t0 = Date.now(), think = $("#tm-think").checked;
  const tick = setInterval(() => tmStatus(`<span class="spin"></span> ${MT().mn} is ${think ? "thinking" : "writing"}… ${Math.round((Date.now() - t0) / 1000)} s`), 1000);
  tmStatus(`<span class="spin"></span> ${MT().mn} is ${think ? "thinking" : "writing"}…`);
  try {
    const r = await api("/api/generate", { messages: [{ role: "user", content: q }], thinking: think, trace: true, max_new_tokens: +$("#tm-max").value });
    clearInterval(tick);
    await mapTrace(r, q);
  } catch (e) { clearInterval(tick); tmStatus(`<span class="warn">${esc(e.message)}</span>`); }
  b.disabled = false;
};
$$("#tm-presets button").forEach(btn => btn.onclick = () => { $("#tm-q").value = btn.textContent; });
$("#tm-remap").onclick = async () => {
  if (!TM_TRACE) return;
  const b = $("#tm-remap"), keep = TM_STEP;
  b.disabled = true;
  await mapTrace(TM_TRACE, TM_Q, TM_EDITS);
  if (keep < TMAP.steps.length) { TM_STEP = keep; renderTM(); }
  b.disabled = false;
};

// edits = null: the model's own reply.  edits = [...]: a reply written with those neurons
// edited; it is mapped with the same edits applied (silenced neurons show 0).
let TM_BASE = null, TM_EDITS = null;
async function mapTrace(r, q, edits = null) {
  const fresh = !edits && r !== TM_BASE;  // a new question/reply (not "back to the original")
  TM_TRACE = r; TM_Q = q; TM_NEURON = null; TM_TOK = null; TM_EDITS = edits;
  if (!edits) TM_BASE = r;
  showTab("thoughts");
  $("#tm-q").value = q;
  tmStatus(`<span class="spin"></span> mapping ${Math.min(r.ids.length, INFO.max_probe_tokens || 1024)} tokens to neurons…`);
  try {
    TMAP = await api("/api/thoughtmap", {
      ids: r.ids, n_prompt: r.n_prompt, layer_min: +$("#tm-lmin").value || 0,
      clip: $("#tm-cap").checked ? +$("#tm-capv").value : null, pushes_from: +$("#tm-pfrom").value || 0,
      edits: edits || null,
    });
    $("#tm-remap").disabled = false; $("#tm-passes").disabled = false;
  } catch (e) { tmStatus(`<span class="warn">${esc(e.message)}</span>`); return; }
  const j = TMAP.steps.findIndex(s => s.kind === "thought");
  TM_STEP = j >= 0 ? j : TMAP.steps.findIndex(s => s.kind === "answer");
  if (TM_STEP < 0) TM_STEP = 0;
  const nThink = TMAP.kinds.slice(TMAP.n_prompt).filter(k => k === "thought").length;
  tmStatus((edits ? `<b class="neon">Edited run: ${edits.length} neuron${edits.length > 1 ? "s" : ""} ${editVerb(edits)}</b> (also applied while mapping) <button id="tm-back">← back to the original</button><br>` : "") +
    `${TMAP.steps.length} steps · ${TMAP.tokens.length} tokens (${nThink} of them hidden thinking) · ${r.seconds} s to write, ` +
    `layers ${TMAP.layer_min}–${TMAP.n_layers - 1} · ` +
    (TMAP.normalised ? `score = activation ÷ the neuron's atlas peak${TMAP.clip ? ` (capped at ${TMAP.clip}×)` : " (no cap)"}, relative to the whole reply` : "raw activations (build the atlas for normalised scores and labels)") +
    (TMAP.truncated ? ` · <span class="warn">only the first ${TMAP.tokens.length} tokens were mapped</span>` : "") +
    (r.cut_off_while_thinking ? ` · <span class="warn">ran out of tokens while thinking</span>` : ""));
  $("#tm-out").classList.remove("hidden");
  if (fresh) $("#tm-rethink").innerHTML = "";
  const back = $("#tm-back"); if (back) back.onclick = () => mapTrace(TM_BASE, TM_Q);
  renderTM();
}

const editVerb = items => items.every(e => e.op === "scale" && e.value === 0) ? "silenced"
  : items.every(e => e.op === "scale") ? `scaled ×${items[0].value}` : "edited";

// ------------------------------------------------------------------ several neurons at once
// Accepts "L29·N4313", "L29N4313", "L29 N4313", "29:4313", "29/4313", "29.4313" (and
// "L5·E91·U112" for Inkling), separated by commas, semicolons or new lines.
function parseNeuronList(text) {
  const ok = [], bad = [];
  for (const raw of text.split(/[,;\n]+/)) {
    const s = raw.trim().replace(/\u00b7/g, "·");
    if (!s) continue;
    let m, l, n;
    if ((m = s.match(/^L?\s*(\d+)\s*[·.:\/\-\s]?\s*E\s*(\d+)\s*[·.:\/\-\s]?\s*U\s*(\d+)$/i))) {
      if (!isMoE()) { bad.push(`${s} (expert·unit form is only for Inkling)`); continue; }
      l = +m[1]; n = +m[2] * INFO.units_per_expert + +m[3];
    } else if ((m = s.match(/^L?\s*(\d+)\s*(?:(?:[·.:\/\-]|\s)\s*N?|N)\s*(\d+)$/i))) {
      l = +m[1]; n = +m[2];
    } else { bad.push(s); continue; }
    if (l >= INFO.n_layers || n >= INFO.d_mlp) { bad.push(`${s} (out of range: ${INFO.n_layers} layers × ${INFO.d_mlp} neurons)`); continue; }
    if (!ok.some(x => x.l === l && x.n === n)) ok.push({ l, n });
  }
  return { ok, bad };
}

function multiPreview() {
  const { ok, bad } = parseNeuronList($("#tm-list").value);
  $("#tm-parsed").innerHTML = (ok.length ? `<b>${ok.length} neuron${ok.length > 1 ? "s" : ""}:</b> ` + ok.map(x => `<span class="nechip" data-l="${x.l}" data-n="${x.n}">${nid(x.l, x.n)}</span>`).join(" ") : "no neurons yet")
    + (bad.length ? `<div class="warn">Not understood: ${bad.map(esc).join(" · ")}</div>` : "");
  $$("#tm-parsed .nechip").forEach(el => el.onclick = () => { if (TMAP) selectNeuron(+el.dataset.l, +el.dataset.n); });
  $("#tm-multi-go").disabled = !ok.length;
  $("#tm-scale").classList.toggle("hidden", $("#tm-op").value !== "scale");
  return ok;
}
function addToList(pairs) {
  const cur = parseNeuronList($("#tm-list").value).ok;
  for (const [l, n] of pairs) if (!cur.some(x => x.l === l && x.n === n)) cur.push({ l, n });
  $("#tm-list").value = cur.map(x => nid(x.l, x.n)).join(", ");
  multiPreview();
}
$("#tm-list").addEventListener("input", multiPreview);
$("#tm-op").onchange = multiPreview;
$("#tm-clear-list").onclick = () => { $("#tm-list").value = ""; multiPreview(); };
$("#tm-add-step").onclick = () => {
  const s = TMAP && TMAP.steps[TM_STEP]; if (!s) return;
  addToList((s[TM_MODE] || []).slice(0, +$("#tm-add-n").value || 5).map(([l, n]) => [l, n]));
};
$("#tm-multi-go").onclick = () => {
  const ok = multiPreview(); if (!ok.length || !TM_BASE) return;
  const scale = $("#tm-op").value === "scale" ? +$("#tm-scale").value : 0;
  const items = ok.map(x => ({ layer: x.l, idx: x.n, op: "scale", value: scale }));
  rethink(items, `${ok.length} neuron${ok.length > 1 ? "s" : ""} ${scale === 0 ? "silenced" : "scaled ×" + scale}`);
};
multiPreview();

// ------------------------------------------------------------------ render
function renderTM() {
  renderTMSteps();
  renderTMDetail();
}

function renderTMSteps() {
  const T = TMAP, acts = TM_NEURON && TM_NEURON.acts;
  const pk = TM_NEURON ? (TM_NEURON.peak || Math.max(...acts.map(Math.abs), 1e-6)) : 1;
  $("#tm-steps").innerHTML = T.steps.map((s, j) => {
    let toks = "";
    for (let t = s.a; t < s.b; t++) {
      let st = "";
      if (acts) {
        const v = Math.max(0, Math.min(1, acts[t] / pk));
        if (v > 0.02) st = ` style="background:rgba(255,176,87,${(0.15 + 0.75 * v).toFixed(2)});color:${v > 0.5 ? "#111" : "inherit"}"`;
      }
      toks += `<span class="tmt${t === TM_TOK ? " sel" : ""}" data-t="${t}"${st}>${esc(T.tokens[t])}</span>`;
    }
    const top = (s[TM_MODE] || []).slice(0, 3).map(([l, n]) => {
      const lb = tmLabel(l, n);
      return `<span class="tmchip" data-l="${l}" data-n="${n}" title="${lb.ctx ? esc(lb.ctx.map(c => "…" + c[0] + "[" + c[1] + "]").join("  ")) : ""}">${nid(l, n)}${lb.ctx && lb.ctx.length ? ` <i>${showTok(lb.ctx[0][1])}</i>` : ""}</span>`;
    }).join("");
    let peakNote = "";
    if (acts) {
      let m = 0; for (let t = s.a; t < s.b; t++) m = Math.max(m, acts[t]);
      if (m / pk > 0.3) peakNote = `<span class="tmfire">⚡ ${(m / pk * 100).toFixed(0)}%</span>`;
    }
    return `<div class="tmstep k-${s.kind}${j === TM_STEP ? " sel" : ""}" data-j="${j}">
      <div class="tmhead"><span class="tmbadge">${TM_KIND[s.kind] || s.kind}</span>${peakNote}<span class="tmchips">${top}</span></div>
      <div class="tmtext">${toks}</div></div>`;
  }).join("");
  $$("#tm-steps .tmstep").forEach(el => el.onclick = e => {
    const tk = e.target.closest(".tmt"), ch = e.target.closest(".tmchip");
    TM_STEP = +el.dataset.j;
    if (ch) { selectNeuron(+ch.dataset.l, +ch.dataset.n); return; }
    TM_TOK = tk ? +tk.dataset.t : null;
    renderTM();
  });
}

function neuronRows(list, maxv) {
  return list.map(([l, n, s]) => {
    const lb = tmLabel(l, n), on = TM_NEURON && TM_NEURON.l === l && TM_NEURON.n === n;
    return `<div class="tmn${on ? " on" : ""}" data-l="${l}" data-n="${n}">
      <span class="id">${nid(l, n)}</span><span class="lb"><div style="width:${Math.max(2, 100 * Math.max(0, s) / (maxv || 1))}%"></div></span><span class="v">${s.toFixed(2)}</span>
      <div class="tmlab">${lb.ctx && lb.ctx.length ? `<span class="sep0">peaks on</span> ${tmCtx(lb.ctx)}` : ""}${lb.pushes ? ` <span class="sep">pushes</span> ${tmShort(lb.pushes)}` : ""}</div></div>`;
  }).join("");
}

function lensPath(t) {
  // how the prediction at token t formed through the layers: show each change of top token
  const L = TMAP.n_layers, rows = [];
  let prev = null;
  for (let l = 0; l < L; l++) {
    const c = TMAP.lens[l][t];
    if (c.tok !== prev || l === L - 1) { rows.push({ l, ...c }); prev = c.tok; }
  }
  const keep = rows.length > 14 ? rows.slice(0, 4).concat(rows.slice(-10)) : rows;
  return keep.map(r => `<div class="lensrow"><span class="hint">L${r.l}</span><span class="tokpill">${showTok(r.tok)}</span><span class="track"><span class="fill" style="display:block;width:${r.p * 100}%"></span></span><span class="v">${(r.p * 100).toFixed(0)}%</span></div>`).join("")
    + (rows.length > 14 ? `<div class="hint">(${rows.length - 14} early changes hidden)</div>` : "");
}

function renderTMDetail() {
  const T = TMAP, s = T.steps[TM_STEP];
  let h = "";
  if (TM_TOK != null) {
    const t = TM_TOK;
    // alts[i] = the choice that produced token n_prompt+i, made while reading token n_prompt+i-1
    const alts = TM_TRACE && TM_TRACE.alts[t + 1 - TM_TRACE.n_prompt];
    const top = T.top[t], mx = Math.max(...top.map(x => x[2]), 1e-6);
    h += `<div class="tmcard"><h3>Token <span class="tokpill">${showTok(T.tokens[t])}</span> <span class="hint">#${t} · ${TM_KIND[T.kinds[t]] || T.kinds[t]}</span>
        <button class="tm-x" title="back to the step">✕</button></h3>
      <h4>Neurons firing on this token</h4>${neuronRows(top, mx)}
      <h4>What ${MT().mn} was predicting next, layer by layer <span class="hint">(logit lens; only changes shown)</span></h4>${lensPath(t)}
      ${alts ? `<h4>What it actually considered next</h4><div class="alts">${alts.map(([tok, p], j) => `<span class="${j === 0 ? "chosen" : ""}">${showTok(tok)} <b>${(p * 100).toFixed(1)}%</b></span>`).join("")}</div>` : ""}
      <button class="tm-probe">Open in Probe (everything up to here) ▶</button></div>`;
  }
  if (s) {
    const list = s[TM_MODE] || [], mx = Math.max(...list.map(x => x[2]), 1e-6);
    h += `<div class="tmcard"><h3>Step ${TM_STEP + 1} <span class="tmbadge k-${s.kind}">${TM_KIND[s.kind] || s.kind}</span></h3>
      <blockquote>${esc(s.text.length > 400 ? s.text.slice(0, 400) + "…" : s.text)}</blockquote>
      <div class="toggle"><label><input type="radio" name="tm-mode" value="specific"${TM_MODE === "specific" ? " checked" : ""}> most specific to this step</label>
        <label><input type="radio" name="tm-mode" value="strong"${TM_MODE === "strong" ? " checked" : ""}> strongest</label></div>
      <p class="hint">${TM_MODE === "specific" ? "Neurons far more active here than on average over the whole reply: what makes this step different." : "Neurons with the highest average activation on this step (often generic ones that are on everywhere)."}
        Labels: the contexts where each neuron peaked in the atlas corpus${TMAP.pushes_from < TMAP.n_layers ? `, and for layers ≥ ${TMAP.pushes_from} the words its output pushes towards` : ""}. Click one to see where else it fires.</p>
      ${neuronRows(list, mx)}
      <h4>Activity by layer on this step</h4><canvas id="tm-layers" height="70"></canvas></div>`;
  }
  if (TM_NEURON) h += neuronCard();
  $("#tm-detail").innerHTML = h;
  $$("#tm-detail .tmn").forEach(el => el.onclick = () => selectNeuron(+el.dataset.l, +el.dataset.n));
  $$("input[name=tm-mode]").forEach(r => r.onchange = () => { TM_MODE = r.value; renderTM(); });
  const x = $("#tm-detail .tm-x"); if (x) x.onclick = () => { TM_TOK = null; renderTM(); };
  const pb = $("#tm-detail .tm-probe"); if (pb) pb.onclick = () => probeIds(TMAP_ids().slice(0, TM_TOK + 1), TMAP.tokens.slice(0, TM_TOK + 1), TM_TOK);
  if (TM_NEURON) wireNeuronCard();
  if (s) drawLayerBars(s.layers);
}

const TMAP_ids = () => TM_TRACE.ids;

function drawLayerBars(v) {
  const c = $("#tm-layers"); if (!c) return;
  c.width = c.parentElement.clientWidth - 4;
  const g = c.getContext("2d"), L = v.length, w = c.width / L, mx = Math.max(...v, 1e-6);
  g.clearRect(0, 0, c.width, c.height);
  for (let l = 0; l < L; l++) {
    const h = (c.height - 14) * v[l] / mx;
    g.fillStyle = `hsl(${220 - 180 * v[l] / mx},75%,55%)`;
    g.fillRect(l * w + 1, c.height - 12 - h, Math.max(1, w - 2), h);
  }
  g.fillStyle = "#9097ab"; g.font = "9px monospace";
  for (let l = 0; l < L; l += 8) g.fillText("L" + l, l * w, c.height - 1);
}

// ------------------------------------------------------------------ neuron -> thought
async function selectNeuron(l, n) {
  const lb = tmLabel(l, n);
  try {
    const r = await api(`/api/neuron/${l}/${n}`);
    const acts = r.prompt && r.prompt.acts;
    if (!acts || acts.length !== TMAP.tokens.length) { alert("Another probe replaced this map’s activations: map the transcript again (Think and map, or 🧠 in Chat)."); return; }
    TM_NEURON = { l, n, acts, peak: lb.peak || (r.atlas && r.atlas.examples[0] && r.atlas.examples[0].act), info: r };
  } catch (e) { alert(e.message); return; }
  renderTM();
  $("#tm-ncard")?.scrollIntoView({ block: "nearest" });
}

function neuronCard() {
  const { l, n, acts, peak, info } = TM_NEURON, lb = tmLabel(l, n);
  const pk = peak || Math.max(...acts, 1e-6);
  // where it fires most: steps ranked by their max activation
  const ranked = TMAP.steps.map((s, j) => { let m = 0; for (let t = s.a; t < s.b; t++) m = Math.max(m, acts[t]); return [j, m]; })
    .filter(x => x[1] > 0).sort((a, b) => b[1] - a[1]).slice(0, 5);
  const promote = info.promote ? info.promote.slice(0, 6).map(p => p.tok) : lb.pushes;
  return `<div class="tmcard" id="tm-ncard"><h3>${nid(l, n)} <span class="hint">lit up in orange in the transcript</span> <button class="tm-nx" title="clear">✕</button></h3>
    ${lb.ctx && lb.ctx.length ? `<h4>Where it peaks in the atlas (the bold token)</h4><div class="tmlab">${tmCtx(lb.ctx)}</div>` : ""}
    ${promote && l >= TMAP.pushes_from ? `<h4>Words its output pushes towards</h4><div class="tmlab">${tmShort(promote)}</div>` : ""}
    <h4>Its activation over the whole transcript</h4>
    <canvas id="tm-spark" height="60"></canvas>
    <h4>Steps where it fires most</h4>
    ${ranked.length ? ranked.map(([j, m]) => `<div class="tmrank" data-j="${j}"><span class="v">${(m / pk * 100).toFixed(0)}%</span> <span class="tmbadge k-${TMAP.steps[j].kind}">${TM_KIND[TMAP.steps[j].kind]}</span> ${esc(TMAP.steps[j].text.slice(0, 90))}</div>`).join("") : '<p class="hint">silent on this whole transcript</p>'}
    <h4>Change it and let ${MT().mn} think again</h4>
    <div class="row"><button class="tm-sil">Silence it (×0)</button><button class="tm-boost">Boost it (clamp to 3× its peak)</button><button class="tm-insp">Open in inspector</button><button class="tm-add">➕ Add to the multi-neuron list</button></div>
    <p class="hint">Re-runs the same question with this one neuron edited during the whole reply, thinking included, and shows both reasonings side by side.</p></div>`;
}

function wireNeuronCard() {
  const { l, n, acts, peak } = TM_NEURON;
  $("#tm-detail .tm-nx").onclick = () => { TM_NEURON = null; renderTM(); };
  $$("#tm-detail .tmrank").forEach(el => el.onclick = () => { TM_STEP = +el.dataset.j; TM_TOK = null; renderTM(); $(`#tm-steps .tmstep[data-j="${TM_STEP}"]`)?.scrollIntoView({ block: "center" }); });
  $("#tm-detail .tm-insp").onclick = () => openNeuron(l, n);
  $("#tm-detail .tm-add").onclick = () => { addToList([[l, n]]); $("#tm-multi").scrollIntoView({ block: "nearest" }); };
  $("#tm-detail .tm-sil").onclick = () => rethink([{ layer: l, idx: n, op: "scale", value: 0 }], `${nid(l, n)} silenced`);
  $("#tm-detail .tm-boost").onclick = () => rethink([peak ? { layer: l, idx: n, op: "set", value: 3 * peak } : { layer: l, idx: n, op: "scale", value: 5 }], `${nid(l, n)} boosted`);
  // sparkline over the whole transcript, sections shaded
  const c = $("#tm-spark"); c.width = c.parentElement.clientWidth - 4;
  const g = c.getContext("2d"), N = acts.length, w = c.width / N, pk = peak || Math.max(...acts, 1e-6);
  const shade = { thought: "rgba(170,120,255,.16)", text: "rgba(122,162,255,.10)" };
  for (let t = 0; t < N; t++) {
    const k = t < TMAP.n_prompt ? "prompt" : TMAP.kinds[t];
    if (shade[k]) { g.fillStyle = shade[k]; g.fillRect(t * w, 0, Math.ceil(w), c.height); }
  }
  g.strokeStyle = "#ffb057"; g.beginPath();
  for (let t = 0; t < N; t++) {
    const y = c.height - 4 - (c.height - 8) * Math.max(0, Math.min(1, acts[t] / pk));
    t ? g.lineTo(t * w + w / 2, y) : g.moveTo(w / 2, y);
  }
  g.stroke();
  c.onclick = e => {
    const t = Math.floor((e.clientX - c.getBoundingClientRect().left) / w);
    const j = TMAP.steps.findIndex(s => t >= s.a && t < s.b);
    if (j >= 0) { TM_STEP = j; TM_TOK = t; renderTM(); $(`#tm-steps .tmt[data-t="${t}"]`)?.scrollIntoView({ block: "center" }); }
  };
  c.title = "activation over the whole transcript (purple = thinking, blue = answer). Click to jump there.";
}

async function rethink(items, what) {
  const box = $("#tm-rethink");
  box.insertAdjacentHTML("afterbegin", `<div class="run"><p><span class="spin"></span> re-thinking with ${esc(what)}…</p></div>`);
  const run = box.firstElementChild;
  box.scrollIntoView({ block: "nearest" });
  try {
    const B = TM_BASE;
    const r = await api("/api/steer", { prompt: TM_Q, items, max_new_tokens: Math.max(+$("#tm-max").value, B.n_gen + 50), chat: true, thinking: !!B.thinking, baseline: false, trace: true });
    const names = items.map(e => nid(e.layer, e.idx));
    const same = r.steered.trim() === B.answer.trim() && (r.steered_thinking || "").trim() === (B.thinking || "").trim();
    run.innerHTML = `<p><b>${esc(TM_Q)}</b> <span class="hint">· ${esc(what)} · KL on first token ${r.kl_first}${same ? " · <b>no change at all</b>" : ""}</span></p>
      ${names.length > 1 ? `<p class="hint">${names.join(", ")}</p>` : ""}
      <div class="compare"><div><h3>Original ${MT().mn}</h3>${thoughtBlock(B.thinking, true)}${esc(B.answer)}</div>
      <div class="steered"><h3>${esc(what)}</h3>${thoughtBlock(r.steered_thinking, true)}${esc(r.steered)}</div></div>
      <div class="row"><button class="tm-mapedit">🧠 Map the edited reasoning</button>
        <span class="hint">re-evaluates the new transcript neuron by neuron, with the same neurons ${editVerb(items)}</span></div>`;
    $(".tm-mapedit", run).onclick = () => { mapTrace(r.steered_trace, TM_Q, items); window.scrollTo({ top: 0, behavior: "smooth" }); };
  } catch (e) { run.innerHTML = `<p class="warn">${esc(e.message)}</p>`; }
}
