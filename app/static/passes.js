// Passes tab: every forward pass of a reply, layer by layer, and neuron edits limited to
// chosen passes.
//
// A pass = one trip through all the layers that writes one token. The server re-runs the
// finished transcript once (/api/passes/overview) to get, for every pass and layer, the logit
// lens (what that layer would say) and the update sizes; /api/passes/detail opens one pass
// (per layer: lens, attention / MLP push on the choice, neurons for and against it);
// /api/passes/rerun keeps the transcript up to the first edited pass and lets the model
// carry on with the edits applied in their passes only.
//
// Passes are numbered from 1 in the UI and from 0 in the API.

let PS = { tr: null, base: null, q: "", ov: null, edits: [], sel: null, det: null, vis: [], open: new Set(), neuron: null };
let PS_EDITS = [];  // the edits being put together: [{layer, idx, op, value, from, to, prompt}]
const PS_KIND = { thought: "thinking", text: "answer", ctl: "control token", tool_call: "tool call", tool_response: "tool response" };
const psKind = p => PS.ov.kinds[PS.ov.n_prompt + p];
const psTok = p => PS.ov.tokens[PS.ov.n_prompt + p];
const psPct = v => v >= 0.995 ? "100%" : v >= 0.1 ? `${Math.round(v * 100)}%` : v >= 0.001 ? `${(v * 100).toFixed(1)}%` : v > 0 ? "<0.1%" : "0%";
const sgn = v => (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(Math.abs(v) >= 10 ? 0 : Math.abs(v) >= 1 ? 1 : 2);
function psStatus(h) { $("#ps-status").innerHTML = h; }

// ------------------------------------------------------------------ getting a transcript
$("#ps-go").onclick = async () => {
  const q = $("#ps-q").value.trim(); if (!q) return;
  const b = $("#ps-go"); b.disabled = true;
  const think = $("#ps-think").checked && !$("#ps-think").disabled, t0 = Date.now();
  const tick = () => psStatus(`<span class="spin"></span> ${MT().mn} is ${think ? "thinking" : "writing"}… ${Math.round((Date.now() - t0) / 1000)} s`);
  tick(); const timer = setInterval(tick, 1000);
  try {
    const r = await api("/api/generate", { messages: [{ role: "user", content: q }], thinking: think, trace: true, max_new_tokens: +$("#ps-max").value });
    clearInterval(timer);
    await openPasses(r, q);
  } catch (e) { clearInterval(timer); psStatus(`<span class="warn">${esc(e.message)}</span>`); }
  b.disabled = false;
};
$$("#ps-presets button").forEach(btn => btn.onclick = () => {
  $("#ps-q").value = btn.textContent;
  if (!$("#ps-think").disabled) $("#ps-think").checked = btn.dataset.think === "1";
});

// tr: a trace from /api/generate or /api/passes/rerun. edits: pass edits that wrote it
// (the map is made with them applied). base: the unedited reply it is compared with.
async function openPasses(tr, q, edits = null, base = null) {
  if (isMoE()) { showTab("passes"); psStatus(`<span class="warn">The Passes tab works with Gemma and Qwen only (${MT().mn}'s experts store neurons differently).</span>`); return; }
  const fresh = !edits && tr !== PS.base;
  PS.base = base || (edits ? PS.base : tr);
  Object.assign(PS, { tr, q, edits: edits || [], sel: null, det: null, neuron: null, open: new Set() });
  showTab("passes");
  $("#ps-q").value = q;
  const n = tr.ids.length - tr.n_prompt;
  psStatus(`<span class="spin"></span> running ${tr.ids.length} tokens through the model again to map ${n} passes × ${INFO.n_layers} layers…`);
  try {
    PS.ov = await api("/api/passes/overview", { ids: tr.ids, n_prompt: tr.n_prompt, edits: PS.edits });
  } catch (e) { psStatus(`<span class="warn">${esc(e.message)}</span>`); return; }
  const ov = PS.ov, kinds = ov.kinds.slice(ov.n_prompt);
  const nThink = kinds.filter(k => k === "thought").length, nAns = kinds.filter(k => k === "text").length;
  psStatus((PS.edits.length ? `<b class="neon">Edited run: ${PS.edits.length} pass edit${PS.edits.length > 1 ? "s" : ""} (applied while mapping too)</b> <button id="ps-back">← back to the original</button><br>` : "") +
    `${ov.n_passes} passes (${nThink} hidden thinking, ${nAns} answer, ${ov.n_passes - nThink - nAns} control tokens) after a ${ov.n_prompt}-token prompt · mapped in ${ov.seconds} s` +
    (ov.truncated ? ` · <span class="warn">only the first ${ov.tokens.length} tokens</span>` : ""));
  const bk = $("#ps-back"); if (bk) bk.onclick = () => openPasses(PS.base, PS.q);
  $("#ps-out").classList.remove("hidden");
  if (fresh) { $("#ps-cmp").innerHTML = ""; }
  $("#ps-from").max = $("#ps-to").max = ov.n_passes;
  psVisible(); drawMap(); renderToks(); renderEdits();
  // open the first answer pass (or the first pass)
  let first = PS.vis.find(p => psKind(p) === "text");
  openPass(first ?? PS.vis[0] ?? 0);
}

// ------------------------------------------------------------------ the map
function psVisible() {
  const show = $("#ps-show").value, P = PS.ov.n_passes;
  PS.vis = [...Array(P).keys()].filter(p => show === "all" || psKind(p) === show);
  if (!PS.vis.length) PS.vis = [...Array(P).keys()];
}
$("#ps-show").onchange = () => { if (!PS.ov) return; psVisible(); drawMap(); renderToks(); };
$("#ps-color").onchange = () => PS.ov && drawMap();
$("#ps-decided").onchange = () => PS.ov && drawMap();

// first layer from which every later layer's own top guess is the token that was written
function decidedAt(p) {
  const ov = PS.ov, w = psTok(p);
  let d = ov.n_layers;
  for (let l = ov.n_layers - 1; l >= 0; l--) { if (ov.vocab[ov.top[l][p]] === w) d = l; else break; }
  return d;
}

const SEQ = [[17, 20, 28], [40, 62, 120], [122, 162, 255], [232, 240, 255]];
function seq(v) {
  v = Math.max(0, Math.min(1, v)) * (SEQ.length - 1);
  const i = Math.min(SEQ.length - 2, Math.floor(v)), f = v - i, a = SEQ[i], b = SEQ[i + 1];
  return `rgb(${a.map((x, j) => Math.round(x + (b[j] - x) * f)).join(",")})`;
}
const AMB = v => `rgba(255,176,87,${0.15 + 0.85 * Math.max(0, Math.min(1, v))})`;

const MAP = { left: 46, rowH: 9, cw: 6, top: 4 };
function drawMap() {
  const ov = PS.ov, L = ov.n_layers, cv = $("#ps-map"), wrap = cv.parentElement;
  const mode = $("#ps-color").value, V = PS.vis.length;
  MAP.cw = Math.max(3, Math.min(28, Math.floor((wrap.clientWidth - MAP.left - 4) / Math.max(1, V))));
  const W = MAP.left + V * MAP.cw + 4, H = MAP.top + L * MAP.rowH + 6, dpr = window.devicePixelRatio || 1;
  cv.width = W * dpr; cv.height = H * dpr; cv.style.width = W + "px"; cv.style.height = H + "px";
  const g = cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.fillStyle = "#0f1117"; g.fillRect(0, 0, W, H);
  const rowMax = mode === "upd" ? ov.upd.map(r => Math.max(1e-6, ...PS.vis.map(p => r[p]))) : null;
  const onMax = mode === "on" ? Math.log1p(Math.max(1, ...ov.on.flatMap(r => PS.vis.map(p => r[p])))) : 1;
  const LR = Math.log10(262144);
  for (let l = 0; l < L; l++) {
    const y = MAP.top + l * MAP.rowH;
    PS.vis.forEach((p, j) => {
      let c;
      if (mode === "p") c = seq(Math.sqrt(ov.p[l][p]));
      else if (mode === "rank") c = seq(1 - Math.log10(ov.rank[l][p]) / LR);
      else if (mode === "top") c = ov.vocab[ov.top[l][p]] === psTok(p) ? seq(0.35 + 0.65 * ov.top_p[l][p]) : AMB(ov.top_p[l][p] * 0.6);
      else if (mode === "upd") c = seq(ov.upd[l][p] / rowMax[l]);
      else c = seq(Math.log1p(ov.on[l][p]) / onMax);
      g.fillStyle = c; g.fillRect(MAP.left + j * MAP.cw, y, MAP.cw - (MAP.cw > 5 ? 1 : 0), MAP.rowH - 1);
    });
  }
  if ($("#ps-decided").checked) {
    g.fillStyle = "#3ecf8e";
    PS.vis.forEach((p, j) => { const d = decidedAt(p); if (d < L) g.fillRect(MAP.left + j * MAP.cw, MAP.top + d * MAP.rowH - 1, MAP.cw - (MAP.cw > 5 ? 1 : 0), 2); });
  }
  // layer labels (full-attention layers in orange)
  g.font = "10px ui-monospace,Consolas,monospace"; g.textBaseline = "middle"; g.textAlign = "right";
  for (let l = 0; l < L; l++) {
    const full = (ov.layer_types[l] || "").startsWith("full");
    if (l === 0 || full || l === L - 1) {
      g.fillStyle = full ? "#ffb057" : "#9097ab";
      g.fillText(`L${l}`, MAP.left - 6, MAP.top + l * MAP.rowH + MAP.rowH / 2);
    }
  }
  // selected pass
  const j = PS.vis.indexOf(PS.sel);
  if (j >= 0) { g.strokeStyle = "#ffffff"; g.lineWidth = 1.5; g.strokeRect(MAP.left + j * MAP.cw - 0.5, MAP.top - 1.5, MAP.cw + 0.5, L * MAP.rowH + 2); }
  const LEG = {
    p: "dark = the layer gives the written token ~0% · bright = ~100% (√ scale)",
    rank: "dark = written token ranked ~262,000th · bright = ranked 1st (log scale)",
    top: "blue = the layer's own top guess already IS the written token (brighter = surer) · orange = it guesses something else",
    upd: "how much each layer changed the hidden state, relative to that layer's largest update",
    on: "number of neurons above 0.5 (log scale)",
  };
  $("#ps-legend").textContent = LEG[mode] + ($("#ps-decided").checked ? " · green tick = the layer from which the token is settled" : "");
  $("#ps-maphint").textContent = `${V} pass${V > 1 ? "es" : ""} left → right · layer 0 at the top, ${L - 1} at the bottom · orange labels = full-attention layers`;
}

function mapHit(ev) {
  const cv = $("#ps-map"), r = cv.getBoundingClientRect();
  const x = ev.clientX - r.left, y = ev.clientY - r.top;
  const j = Math.floor((x - MAP.left) / MAP.cw), l = Math.floor((y - MAP.top) / MAP.rowH);
  if (j < 0 || j >= PS.vis.length || l < 0 || l >= PS.ov.n_layers) return null;
  return { p: PS.vis[j], l };
}
$("#ps-map").addEventListener("mousemove", ev => {
  if (!PS.ov) return;
  const h = mapHit(ev); if (!h) return;
  const ov = PS.ov, { p, l } = h, d = decidedAt(p);
  $("#ps-tip").innerHTML = `<b>Pass ${p + 1}</b> writes <span class="lt">${showTok(psTok(p))}</span> (${PS_KIND[psKind(p)] || psKind(p)}) · ` +
    `<b>L${l}</b> ${(ov.layer_types[l] || "").startsWith("full") ? "(full attention)" : ""}: its own top guess <span class="lt">${showTok(ov.vocab[ov.top[l][p]])}</span> ${psPct(ov.top_p[l][p])} · ` +
    `written token ${psPct(ov.p[l][p])}, rank ${ov.rank[l][p].toLocaleString()} · update ${ov.upd[l][p]} (attention ${ov.attn[l][p]}, MLP ${ov.mlp[l][p]}) · ${ov.on[l][p]} neurons on` +
    ` · <span class="pos">settled from L${d < ov.n_layers ? d : "–"}</span>`;
});
$("#ps-map").addEventListener("click", ev => { const h = mapHit(ev); if (h) openPass(h.p, h.l); });

function renderToks() {
  const ov = PS.ov;
  $("#ps-toks").innerHTML = `<span class="hint">prompt: ${ov.n_prompt} tokens · </span>` + PS.vis.map(p =>
    `<span class="pt k-${psKind(p)}${p === PS.sel ? " sel" : ""}" data-p="${p}" title="pass ${p + 1}">${showTok(psTok(p))}</span>`).join("");
  $$("#ps-toks .pt").forEach(el => el.onclick = () => openPass(+el.dataset.p));
}

// ------------------------------------------------------------------ one pass
async function openPass(p, focusLayer = null) {
  if (!PS.ov) return;
  PS.sel = p; drawMap(); renderToks();
  const box = $("#ps-detail");
  box.innerHTML = `<p class="hint"><span class="spin"></span> opening pass ${p + 1}: running it again with gradients on…</p>`;
  try {
    PS.det = await api("/api/passes/detail", { ids: PS.tr.ids, n_prompt: PS.tr.n_prompt, p, edits: PS.edits, k: 6 });
  } catch (e) { box.innerHTML = `<p class="warn">${esc(e.message)}</p>`; return; }
  if (PS.sel !== p) return;  // another pass was clicked meanwhile
  if (focusLayer != null) PS.open.add(focusLayer);
  renderPass();
  if (focusLayer != null) { const row = $(`#ps-detail tr[data-l="${focusLayer}"]`); if (row) row.scrollIntoView({ block: "center" }); }
}

const psLab = (l, n) => (PS.det && PS.det.labels[`${l}:${n}`]) || {};
const isEdited = (l, n) => PS.det && PS.det.edited_here.some(([a, b]) => a === l && b === n);

// diverging bar: green right = pushes towards the written token, red left = against
function dbar(v, max) {
  const w = Math.min(50, Math.abs(v) / (max || 1) * 50);
  return `<span class="dbar"><span class="${v >= 0 ? "dpos" : "dneg"}" style="width:${w}%;${v >= 0 ? "left:50%" : `left:${50 - w}%`}"></span></span>`;
}
function chip(l, x, cls) {
  const [n, attr] = x;
  return `<span class="nechip ${cls}${isEdited(l, n) ? " edited" : ""}" data-l="${l}" data-n="${n}" title="push on the choice ${sgn(attr)}">${nid(l, n)} <i>${sgn(attr)}</i></span>`;
}

function renderPass() {
  const d = PS.det, ov = PS.ov, p = d.pass, L = d.layers;
  const mx = k => Math.max(1e-6, ...L.map(r => Math.abs(r[k])));
  const mMargin = mx("margin"), mPush = Math.max(mx("attn_push"), mx("mlp_push"));
  const prevP = PS.vis[PS.vis.indexOf(p) - 1], nextP = PS.vis[PS.vis.indexOf(p) + 1];
  const decided = L.findIndex((r, l) => L.slice(l).every(x => x.rank === 1));
  const rows = L.map(r => {
    const full = (r.type || "").startsWith("full"), l = r.layer, open = PS.open.has(l);
    const lens = r.lens.slice(0, 3).map(([t, v]) => `<span class="lt${t === d.token ? " hit" : ""}">${showTok(t)}</span><i>${psPct(v)}</i>`).join(" ");
    return `<tr data-l="${l}" class="${l === decided ? "decided" : ""}${open ? " open" : ""}">
      <td class="ln${full ? " full" : ""}">L${l}</td>
      <td class="lens">${lens}</td>
      <td class="pw"><span class="pbar"><span style="width:${Math.max(1, Math.sqrt(r.p) * 100)}%"></span></span> ${psPct(r.p)} <i>#${r.rank.toLocaleString()}</i></td>
      <td>${dbar(r.margin, mMargin)}<i>${sgn(r.margin)}</i></td>
      <td>${dbar(r.attn_push, mPush)}<i>${sgn(r.attn_push)}</i></td>
      <td>${dbar(r.mlp_push, mPush)}<i>${sgn(r.mlp_push)}</i></td>
      <td class="num">${r.upd}</td><td class="num">${r.on}</td>
      <td class="chips">${r.for.slice(0, 3).map(x => chip(l, x, "for")).join("")}${r.against.slice(0, 2).map(x => chip(l, x, "against")).join("")}</td>
    </tr>${open ? `<tr class="more"><td></td><td colspan="8">${layerMore(r)}</td></tr>` : ""}`;
  }).join("");
  $("#ps-detail").innerHTML = `
    <div class="row pshead">
      <button id="ps-prev" ${prevP == null ? "disabled" : ""}>◀</button>
      <h2>Pass ${p + 1} <span class="hint">of ${ov.n_passes}</span> writes <span class="lt big">${showTok(d.token)}</span> <span class="hint">(${PS_KIND[d.kind] || d.kind})</span></h2>
      <button id="ps-next" ${nextP == null ? "disabled" : ""}>▶</button>
      <span class="hint">runner-up <span class="lt">${showTok(d.runner)}</span> · final margin ${sgn(d.margin)} logits · settled from <b>L${decided >= 0 ? decided : "–"}</b> · ${d.seconds} s</span>
    </div>
    <div class="psctx">…${esc(d.before)}<b class="pstok">${esc(d.token)}</b></div>
    <div class="hint">Final choice: ${d.final.map(([t, v]) => `<span class="lt${t === d.token ? " hit" : ""}">${showTok(t)}</span> ${psPct(v)}`).join(" · ")}</div>
    <div class="ps-grid">
      <div class="ps-tablewrap"><table class="ps-table">
        <thead><tr><th>layer</th><th title="logit lens: what this layer would say if the model stopped here">what it would say</th>
          <th title="probability (and rank) of the token that was finally written, read out at this layer">the written token</th>
          <th title="lens logit of the written token minus the final runner-up's, at this layer">vs runner-up</th>
          <th title="first-order estimate: how much this layer's attention output moves the final margin (written − runner-up). Green = towards the written token">attention push</th>
          <th title="same for this layer's MLP (all its neurons together)">MLP push</th>
          <th title="size of the change this layer made to the hidden state">update</th><th title="neurons above 0.5">on</th>
          <th title="neurons with the largest push towards (green) or against (red) the written token. Click one to edit it; click the row for more">neurons for / against</th></tr></thead>
        <tbody>${rows}</tbody></table></div>
      <div class="ps-side" id="ps-neuron">${psNeuronCard()}</div>
    </div>
    <p class="hint">Pushes are first-order estimates (activation × gradient of the final margin). The hidden state is normalised before the output, so the pushes don't add up to the margin; read them as "which way and how hard".
      Click a row to see all its neurons with their atlas labels. The green-outlined row is where the written token became the top guess for good.</p>`;
  $("#ps-prev").onclick = () => prevP != null && openPass(prevP);
  $("#ps-next").onclick = () => nextP != null && openPass(nextP);
  $$("#ps-detail tbody tr[data-l]").forEach(tr => tr.onclick = ev => {
    if (ev.target.closest(".nechip")) return;
    const l = +tr.dataset.l; PS.open.has(l) ? PS.open.delete(l) : PS.open.add(l); renderPass();
  });
  $$("#ps-detail .nechip[data-n]").forEach(el => el.onclick = () => { psSelectNeuron(+el.dataset.l, +el.dataset.n); });
  wirePsNeuron();
}

function layerMore(r) {
  const l = r.layer;
  const line = (x, cls) => {
    const [n, attr, act, rel] = x, lb = psLab(l, n);
    return `<div class="psn">${chip(l, x, cls)} <span class="hint">act ${act}${PS.det.normalised ? ` (${rel}× its atlas peak)` : ""}</span>
      ${lb.ctx && lb.ctx.length ? `<span class="hint">fires on</span> ${tmCtx(lb.ctx, 2)}` : ""}
      ${lb.pushes ? `<span class="hint">pushes</span> ${tmShort(lb.pushes)}` : ""}</div>`;
  };
  return `<div class="psmore">
    <div><b class="pos">Pushing towards <span class="lt">${showTok(PS.det.token)}</span></b>${r.for.map(x => line(x, "for")).join("")}</div>
    <div><b class="negc">Pushing against it</b>${r.against.map(x => line(x, "against")).join("")}</div>
    <div><b>Firing hardest</b> <span class="hint">(relative to their atlas peak)</span>${r.active.map(x => line(x, "")).join("")}</div>
    <div class="hint">lens top 5: ${r.lens.map(([t, v]) => `<span class="lt">${showTok(t)}</span> ${psPct(v)}`).join(" · ")} · attention output ${r.attn} · MLP output ${r.mlp}</div></div>`;
}

// ------------------------------------------------------------------ neuron card + pass edits
function psFind(l, n) {
  const r = PS.det && PS.det.layers[l]; if (!r) return null;
  return [...r.for, ...r.against, ...r.active].find(x => x[0] === n) || null;
}
function psSelectNeuron(l, n) { PS.neuron = { l, n }; $("#ps-neuron").innerHTML = psNeuronCard(); wirePsNeuron(); }

function psNeuronCard() {
  if (!PS.neuron) return `<p class="hint">Click a neuron chip to see what it does and edit it in chosen passes.</p>`;
  const { l, n } = PS.neuron, x = psFind(l, n), lb = psLab(l, n), p = PS.det.pass;
  return `<h3>${nid(l, n)} <span class="hint">layer ${l}${(PS.ov.layer_types[l] || "").startsWith("full") ? ", full attention" : ""}</span></h3>
    ${x ? `<p>In pass ${p + 1}: activation <b>${x[2]}</b>${PS.det.normalised ? ` (${x[3]}× its atlas peak)` : ""}, push on the choice <b class="${x[1] >= 0 ? "pos" : "negc"}">${sgn(x[1])}</b> logits
      <span class="hint">(silencing it in this pass would move the margin by about ${sgn(-x[1])})</span></p>` : ""}
    ${lb.ctx && lb.ctx.length ? `<div><span class="hint">In the atlas it fires on</span><div>${tmCtx(lb.ctx, 3)}</div></div>` : ""}
    ${lb.pushes ? `<div><span class="hint">Its output pushes towards</span> ${tmShort(lb.pushes)}</div>` : ""}
    ${isEdited(l, n) ? `<p class="neon">Edited in this pass.</p>` : ""}
    <div class="psform">
      <div class="row"><select id="psn-op"><option value="silence">silence (×0)</option><option value="scale">scale ×</option><option value="set">set to</option><option value="add">add</option></select>
        <input type="number" id="psn-val" value="2" step="0.1" class="hidden"></div>
      <div class="col psscope">
        <label class="chk"><input type="radio" name="psn-scope" value="this" checked> only in pass ${p + 1}</label>
        <label class="chk"><input type="radio" name="psn-scope" value="on"> from pass ${p + 1} to the end</label>
        <label class="chk"><input type="radio" name="psn-scope" value="all"> in every pass</label>
        <label class="chk"><input type="radio" name="psn-scope" value="prompt"> in every pass and while reading the prompt</label>
      </div>
      <div class="row"><button id="psn-add">➕ Add to pass edits</button><button id="psn-run" class="primary">Edit &amp; re-run ▶</button>
        <button id="psn-insp">Inspector ↗</button></div>
    </div>`;
}
function wirePsNeuron() {
  const op = $("#psn-op"); if (!op) return;
  op.onchange = () => $("#psn-val").classList.toggle("hidden", op.value === "silence");
  const mk = () => {
    const { l, n } = PS.neuron, p = PS.det.pass, sc = $("input[name=psn-scope]:checked").value;
    return psEdit(l, n, op.value, +$("#psn-val").value, sc === "this" || sc === "on" ? p : 0, sc === "this" ? p : null, sc === "prompt");
  };
  $("#psn-add").onclick = () => { psAddEdits([mk()]); };
  $("#psn-run").onclick = () => { psAddEdits([mk()]); psRerun(); };
  $("#psn-insp").onclick = () => openNeuron(PS.neuron.l, PS.neuron.n);
}

function psEdit(l, n, op, val, from, to, prompt) {
  return { layer: l, idx: n, op: op === "silence" ? "scale" : op, value: op === "silence" ? 0 : val, from, to, prompt: !!prompt };
}
const sameEdit = (a, b) => a.layer === b.layer && a.idx === b.idx && a.from === b.from && a.to === b.to && a.prompt === b.prompt;
function psAddEdits(list) {
  for (const e of list) {
    const i = PS_EDITS.findIndex(x => sameEdit(x, e));
    if (i >= 0) PS_EDITS[i] = e; else PS_EDITS.push(e);
  }
  renderEdits();
  $("#ps-edits-card").scrollIntoView({ block: "nearest" });
}
function editText(e) {
  const what = e.op === "scale" ? (e.value === 0 ? "silence" : `×${e.value}`) : e.op === "set" ? `= ${e.value}` : `+${e.value}`;
  const where = e.to == null ? (e.from === 0 ? "every pass" : `passes ${e.from + 1}–end`) : e.from === e.to ? `pass ${e.from + 1}` : `passes ${e.from + 1}–${e.to + 1}`;
  return `${nid(e.layer, e.idx)} · ${what} · ${where}${e.prompt ? " + prompt" : ""}`;
}
function renderEdits() {
  $("#ps-elist").innerHTML = PS_EDITS.length ? PS_EDITS.map((e, i) => `<span class="pedit">${esc(editText(e))} <button data-i="${i}" title="remove">×</button></span>`).join("")
    : `<p class="hint">No pass edits yet: click a neuron in a pass, or type neurons above and pick the passes.</p>`;
  $$("#ps-elist button").forEach(b => b.onclick = () => { PS_EDITS.splice(+b.dataset.i, 1); renderEdits(); });
  $("#ps-rerun").disabled = !PS_EDITS.length || !PS.base;
  const first = PS_EDITS.length ? Math.min(...PS_EDITS.map(e => e.prompt ? 0 : e.from)) : null;
  $("#ps-rerun-hint").textContent = first == null ? "" : `keeps passes 1–${first} as they were and writes again from pass ${first + 1}`;
  if (first === 0) $("#ps-rerun-hint").textContent = "writes the whole reply again";
}

function psListPreview() {
  const { ok, bad } = parseNeuronList($("#ps-list").value);
  $("#ps-parsed").innerHTML = (ok.length ? `${ok.length} neuron${ok.length > 1 ? "s" : ""}: ` + ok.map(x => nid(x.l, x.n)).join(", ") : "")
    + (bad.length ? ` <span class="warn">Not understood: ${bad.map(esc).join(" · ")}</span>` : "");
  $("#ps-val").classList.toggle("hidden", $("#ps-op").value === "silence");
  return ok;
}
$("#ps-list").addEventListener("input", psListPreview);
$("#ps-op").onchange = psListPreview;
$("#ps-add").onclick = () => {
  const ok = psListPreview(); if (!ok.length) return;
  const from = Math.max(1, +$("#ps-from").value || 1) - 1, toV = $("#ps-to").value.trim();
  const to = toV ? Math.max(from + 1, +toV) - 1 : null;
  psAddEdits(ok.map(x => psEdit(x.l, x.n, $("#ps-op").value, +$("#ps-val").value, from, to, $("#ps-prompt").checked)));
  $("#ps-list").value = ""; psListPreview();
};
$("#ps-eclear").onclick = () => { PS_EDITS = []; renderEdits(); };
$("#ps-rerun").onclick = () => psRerun();

async function psRerun() {
  if (!PS_EDITS.length || !PS.base) return;
  const base = PS.base, edits = PS_EDITS.map(e => ({ ...e })), b = $("#ps-rerun"), t0 = Date.now();
  b.disabled = true;
  const box = $("#ps-cmp");
  const tick = () => box.innerHTML = `<p class="hint"><span class="spin"></span> re-running with ${edits.length} pass edit${edits.length > 1 ? "s" : ""}… ${Math.round((Date.now() - t0) / 1000)} s</p>`;
  tick(); const timer = setInterval(tick, 1000);
  let r;
  try {
    r = await api("/api/passes/rerun", { ids: base.ids, n_prompt: base.n_prompt, edits, max_new_tokens: +$("#ps-max").value || 1024, alts: base.alts });
  } catch (e) { clearInterval(timer); box.innerHTML = `<p class="warn">${esc(e.message)}</p>`; b.disabled = false; return; }
  clearInterval(timer); b.disabled = false;
  const n0 = base.n_prompt;
  let div = 0;
  while (n0 + div < base.ids.length && n0 + div < r.ids.length && base.ids[n0 + div] === r.ids[n0 + div]) div++;
  const same = div === base.ids.length - n0 && div === r.ids.length - n0;
  const side = (t, title) => `<div class="card"><h3>${title}</h3>${thoughtBlock(t.thinking, true)}<div class="answer">${esc(t.answer) || '<span class="hint">(no visible answer)</span>'}</div>
    <p class="hint">${t.ids.length - n0} passes</p></div>`;
  box.innerHTML = `<div class="pscmp-head">${same ? `<b>No change:</b> the edits didn't change a single token.` :
      `<b class="neon">First change at pass ${div + 1}:</b> the original wrote <span class="lt">${showTok(base.tokens[n0 + div] ?? "∅")}</span>, the edited run wrote <span class="lt">${showTok(r.tokens[n0 + div] ?? "∅")}</span>.`}
      <span class="hint">${edits.map(editText).map(esc).join(" · ")} · ${r.seconds} s</span></div>
    <div class="grid2">${side(base, "Original")}${side(r, "With the pass edits")}</div>
    <div class="row"><button id="ps-explore" class="primary">🧬 Explore the edited run's passes</button>${same ? "" : `<button id="ps-explore-div">Open the edited run at pass ${div + 1}</button>`}</div>`;
  $("#ps-explore").onclick = () => openPasses(r, PS.q, edits, base);
  const ed = $("#ps-explore-div");
  if (ed) ed.onclick = async () => { await openPasses(r, PS.q, edits, base); openPass(Math.min(div, PS.ov.n_passes - 1)); };
}

// ------------------------------------------------------------------ links from other tabs
// Chat replies and the Thoughts tab can send their transcript here.
function psFromThoughts() {
  if (!TM_TRACE) return;
  // whole-run edits from the Thoughts tab = edits in every pass and on the prompt
  const ed = TM_EDITS ? TM_EDITS.map(e => ({ layer: e.layer, idx: e.idx, op: e.op, value: e.value, from: 0, to: null, prompt: true })) : null;
  openPasses(TM_TRACE, TM_Q, ed, ed ? TM_BASE : null);
}

$("#tm-passes").onclick = psFromThoughts;

const _psPrevApplied = thinkModelApplied;
thinkModelApplied = function () {
  _psPrevApplied();
  PS = { tr: null, base: null, q: "", ov: null, edits: [], sel: null, det: null, vis: [], open: new Set(), neuron: null };
  PS_EDITS = [];
  const tp = $("#tm-passes"); if (tp) tp.disabled = true;
  const out = $("#ps-out"); if (out) { out.classList.add("hidden"); psStatus(""); }
  const ok = !!(INFO && INFO.thinking_ok), th = $("#ps-think");
  if (th) { th.disabled = !ok; if (!ok) th.checked = false; }
};
window.addEventListener("resize", () => { if (PS.ov && $("#passes").classList.contains("on")) drawMap(); });
renderEdits();
