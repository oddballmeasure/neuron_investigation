// Neuron Explorer front-end (Gemma 4, Inkling-2-Mini or Qwen3.5). Plain JS, no build step.
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const showTok = t => esc(t.replace(/\n/g, "↵").replace(/\t/g, "⇥")) || "∅";

let INFO = null, PROBE = null, selTok = 0, curNeuron = null, CUR_MODEL = null, APPLIED = null;

// words that depend on which model is loaded
const MODEL_TEXT = {
  gemma: { mn: "Gemma", mshe: "she", mherself: "herself", atlasSize: "~1,600", atlasTime: "about 10 minutes" },
  inkling: { mn: "Inkling", mshe: "it", mherself: "itself", atlasSize: "~500", atlasTime: "about 20 minutes: it's slower per token" },
  qwen: { mn: "Qwen", mshe: "it", mherself: "itself", atlasSize: "~1,600", atlasTime: "about 10 minutes" },
};
const MT = () => MODEL_TEXT[CUR_MODEL] || MODEL_TEXT.gemma;
const isMoE = () => INFO?.n_experts != null;
// neuron label: Gemma "L42·N10158", Inkling "L5·E91·U112" (expert 91, unit 112)
function nid(l, i) {
  if (!isMoE()) return `L${l}·N${i}`;
  const U = INFO.units_per_expert;
  return `L${l}·E${Math.floor(i / U)}·U${i % U}`;
}

// Each browser tab uses its own model (kept in sessionStorage, sent as X-Model). The server keeps
// one model on the GPU and swaps on demand, so two tabs can use Gemma and Qwen side by side.
let TAB_MODEL = (() => { try { return sessionStorage.getItem("model"); } catch { return null; } })();
const setTabModel = k => { TAB_MODEL = k; try { sessionStorage.setItem("model", k); } catch {} };
let GPU_ACTIVE = null, SWAPS = 0, MODELS_LIST = [];
const dispOf = k => (MODELS_LIST.find(m => m.key === k) || {}).display || k;
function showSwap(on) {
  SWAPS += on ? 1 : -1;
  let el = $("#swap");
  if (!el) { el = document.createElement("div"); el.id = "swap"; document.body.appendChild(el); }
  if (on) el.innerHTML = `<span class="spin"></span> Moving ${esc(dispOf(TAB_MODEL))} onto the GPU (${esc(dispOf(GPU_ACTIVE))} steps aside)…`;
  el.classList.toggle("on", SWAPS > 0);
}

async function api(path, body, method) {
  const headers = TAB_MODEL ? { "X-Model": TAB_MODEL } : {};
  const opts = { headers };
  if (body !== undefined) { opts.method = "POST"; headers["Content-Type"] = "application/json"; opts.body = JSON.stringify(body); }
  if (method) opts.method = method;
  const swapping = !!(TAB_MODEL && GPU_ACTIVE && GPU_ACTIVE !== TAB_MODEL && !path.startsWith("/api/status")
    && !path.startsWith("/api/model") && !path.startsWith("/api/edits/job"));
  if (swapping) showSwap(true);
  try {
    const r = await fetch(path, opts);
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
    if (swapping) {
      GPU_ACTIVE = TAB_MODEL;
      const st = $("#status"); if (st) st.textContent = st.textContent.replace("parked in RAM", "on the GPU");
    }
    return r.json();
  } finally { if (swapping) showSwap(false); }
}

// ------------------------------------------------------------------ tabs
function showTab(name) {
  $$("#tabs button").forEach(b => b.classList.toggle("on", b.dataset.tab === name));
  $$(".tab").forEach(t => t.classList.toggle("on", t.id === name));
  if (name === "layers") renderLayerStrip();
}
$$("#tabs button").forEach(b => b.onclick = () => showTab(b.dataset.tab));

// ------------------------------------------------------------------ status
async function poll() {
  try {
    const s = await api("/api/status");
    const el = $("#status");
    GPU_ACTIVE = s.active; MODELS_LIST = s.models;
    if (!TAB_MODEL && s.model) setTabModel(s.model);
    renderSwitcher(s);
    // this tab's model isn't in memory (first visit, or Inkling pushed it out): load it
    if (!s.ready && !s.error && TAB_MODEL && Date.now() - (poll.asked || 0) > 15000) {
      poll.asked = Date.now();
      api("/api/model", { key: TAB_MODEL }).catch(() => {});
    }
    const loading = s.loading || (!s.ready && !s.error);
    $("#loading").classList.toggle("hidden", !loading);
    if (loading) {
      const mine = dispOf(TAB_MODEL || s.model);
      $("#loading-title").textContent = s.loading && s.loading !== TAB_MODEL ? `Waiting: ${dispOf(s.loading)} is loading for another tab…`
        : s.busy && !s.ready ? `Waiting: ${dispOf(s.busy.key)} is ${s.busy.what} (another tab), then ${mine} loads…`
        : `Loading ${mine} onto the GPU…`;
      $("#loading-log").textContent = (s.log || []).join("\n");
    }
    if (s.error) { el.textContent = s.error; el.className = "status err"; }
    else if (!s.ready) { el.innerHTML = '<span class="spin"></span> loading…'; el.className = "status"; }
    else {
      // the other model finished loading: start from a clean page (old results don't apply)
      if (APPLIED && s.model !== APPLIED) { location.reload(); return; }
      INFO = s.info; CUR_MODEL = s.model;
      const onGpu = s.active === CUR_MODEL;
      el.textContent = `${INFO.display} · ${onGpu ? `on the GPU · ${INFO.vram_gb} GB VRAM` : "parked in RAM"}`;
      el.title = INFO.quant + (onGpu ? "" : " · moves onto the GPU (a few seconds) the next time this tab uses it");
      el.className = "status ok";
      if (APPLIED !== CUR_MODEL) applyModel();
      renderFacts();
      if (typeof renderEditBadge === "function") renderEditBadge();
    }
    const j = s.atlas_job, m = $("#atlas-msg"), b = $("#atlas-btn");
    if (j.running && j.key === CUR_MODEL) { b.disabled = true; m.innerHTML = `<span class="spin"></span> atlas ${j.done}/${j.total}`; }
    else if (s.busy) { b.disabled = true; m.textContent = `GPU busy: ${dispOf(s.busy.key)} is ${s.busy.what} (another tab)`; }
    else {
      b.disabled = !s.ready;
      if (j.error) m.textContent = "atlas error: " + j.error;
      else if (INFO?.atlas) { m.textContent = `atlas: ${INFO.atlas_snippets} snippets ✓`; b.textContent = "Rebuild atlas"; }
      else m.textContent = "no atlas yet: build it for top examples";
    }
    setTimeout(poll, s.ready && !j.running && !s.loading ? 5000 : 1500);
  } catch { $("#status").textContent = "server offline"; setTimeout(poll, 3000); }
}
function renderSwitcher(s) {
  const where = k => k === s.active ? "on GPU" : s.parked.includes(k) ? "in RAM" : "";
  $("#msw").innerHTML = s.models.map(m => `<button data-k="${m.key}" class="${m.key === s.model ? "on" : ""}"
     ${!m.available ? "disabled" : ""} title="${esc(m.maker + ": " + m.blurb)}${m.available ? "" : " (not downloaded)"}">
     ${esc(m.display)}<small>${esc(m.maker)}${where(m.key) ? ` · <i class="where ${where(m.key) === "on GPU" ? "g" : ""}">${where(m.key)}</i>` : ""}</small></button>`).join("");
  $$("#msw button").forEach(b => b.onclick = async () => {
    const k = b.dataset.k;
    if (k === s.model) return;
    const loaded = k === s.active || s.parked.includes(k);
    if (!confirm(`Use ${dispOf(k)} in this tab?\n\nOther tabs keep their own model: the GPU holds one at a time and swaps between them as you use them `
      + (loaded ? "(a few seconds)." : `(${dispOf(k)} isn't in memory yet, so its first load takes about a minute).`)
      + `\n\nTip: open a second tab to use both models side by side.`)) return;
    try { await api("/api/model", { key: k }); setTabModel(k); location.reload(); } catch (e) { alert(e.message); }
  });
}

// fill every model-dependent bit of the page once a model is ready
function applyModel() {
  APPLIED = CUR_MODEL;
  document.body.dataset.model = CUR_MODEL;
  document.title = `${INFO.display} · Neuron Explorer`;
  const t = MT();
  for (const k of ["mn", "mshe", "mherself"]) $$("." + k).forEach(e => e.textContent = t[k]);
  $$(".nl").forEach(e => e.textContent = INFO.n_layers);
  $("#atlas-size").textContent = t.atlasSize; $("#atlas-time").textContent = t.atlasTime;
  $("#run").textContent = `Run through ${t.mn} ▶`;
  const maxL = INFO.n_layers - 1, maxN = INFO.d_mlp - 1;
  $$("#n-layer, #s-l, #c-lmin, #c-lmax, #e-layer").forEach(e => e.max = maxL);
  $$("#n-idx, #s-i").forEach(e => e.max = maxN);
  if (isMoE()) {
    $("#n-exp").max = INFO.n_experts - 1;
    $("#n-unit").max = INFO.units_per_expert - 1;
  }
  $$(".d-mlp").forEach(e => e.textContent = INFO.d_mlp.toLocaleString());
  $$(".d-model").forEach(e => e.textContent = INFO.d_model.toLocaleString());
  $$(".d-act").forEach(e => e.textContent = /silu/i.test(INFO.activation || "") ? "SiLU" : "GELU");
  $$(".d-el").forEach(e => e.textContent = INFO.default_edit_layer);
  if (CUR_MODEL === "qwen") {
    $("#pipe-layers").textContent = `× ${INFO.n_layers} decoder layers`;
    $("#pipe-attn").textContent = "Attention (¾ linear)";
    $("#pipe-attn-sub").textContent = "Gated DeltaNet + full";
    $("#pipe-mlp-sub").textContent = `${INFO.d_mlp.toLocaleString()} per layer`;
    $("#layers-hint").textContent = "orange = full attention (every 4th layer), blue = Gated DeltaNet linear attention (fixed-size memory).";
    $("#e-layer-hint").textContent = `${INFO.default_edit_layer} is a good start (early-middle layers recall facts).`;
    $("#e-path").textContent = "data/weight_edits_qwen.pt";
    $("#n-layer").value = 20;
  } else if (isMoE()) {
    $("#pipe-layers").textContent = `24 layers, run as ${INFO.n_layers} (loop)`;
    $("#pipe-mlp").textContent = "MoE ★ experts";
    $("#pipe-mlp-sub").textContent = "8 of 128 run per token";
    $("#layers-hint").textContent = "virtual layers 0–47. Orange = full attention, blue = sliding window. Coloured underline = loop pass 1 / 2 / 3 of physical layers 6–17.";
    $("#e-layer-hint").textContent = `editable: 0–5 and 42–47 (outside the loop). ${INFO.default_edit_layer} is a good start.`;
    $("#e-time").textContent = "takes several minutes on Inkling";
    $("#e-path").textContent = "data/weight_edits_inkling.pt";
    $("#s-max").value = 60;
    $("#n-layer").value = 20;
    renderMoE("#moe-grid", 128, new Set([3, 17, 40, 58, 77, 91, 102, 120]), 22, 75, false); renderLoopStrip();
  } else {
    $("#e-path").textContent = "data/weight_edits.pt";
  }
  $("#e-layer").value = INFO.default_edit_layer;
  if (typeof onModelApplied === "function") onModelApplied();
  if (typeof neditModelApplied === "function") neditModelApplied();
  if (typeof thinkModelApplied === "function") thinkModelApplied();
}

// expert squares (the routed ones lit); `shared` adds a bar for an always-on shared expert
function renderMoE(sel, n, on, y0, mid, shared) {
  let h = "";
  for (let e = 0; e < n; e++) {
    const x = 196 + (e % 16) * 11.5, y = y0 + Math.floor(e / 16) * 13;
    h += `<rect class="ex${on.has(e) ? " on" : ""}" x="${x}" y="${y}" width="9" height="10" rx="2"><title>expert ${e}</title></rect>`;
  }
  const yb = y0 + Math.ceil(n / 16) * 13 + 4;
  if (shared) h += `<rect class="ex on" x="196" y="${yb}" width="182" height="11" rx="3"><title>shared expert (E256): runs for every token</title></rect>
        <text x="287" y="${yb + 26}" style="font-size:11px;fill:var(--muted)">${n} experts (8 routed) + 1 shared (always)</text>`;
  else h += `<text x="288" y="${yb + 14}" style="font-size:11px;fill:var(--muted)">${n} experts (8 routed)</text>`;
  h += `<line x1="176" y1="${mid}" x2="194" y2="${mid}" marker-end="url(#ar)"/><line x1="380" y1="${mid}" x2="390" y2="${mid}" marker-end="url(#ar)"/>`;
  $(sel).innerHTML = h;
}
function renderLoopStrip() {
  const vm = INFO.vmap, lp = INFO.loop;
  $("#loopstrip").innerHTML = vm.map((p, v) => {
    const inLoop = p >= lp.start && p < lp.end, pass = inLoop ? Math.floor((v - lp.start) / (lp.end - lp.start)) + 1 : 0;
    return `<span class="${inLoop ? "p" + pass : ""}" title="virtual layer ${v} = physical layer ${p}${inLoop ? ", pass " + pass : ""}">${v}<i>P${p}</i></span>`;
  }).join("");
}

$("#atlas-btn").onclick = async () => {
  try { await api("/api/atlas/build", { extra: [] }); poll(); } catch (e) { alert(e.message); }
};

function renderFacts() {
  $("#L-layers").textContent = INFO.n_layers;
  $("#L-total").textContent = INFO.total_neurons.toLocaleString();
  const f = isMoE() ? [
    [`${INFO.phys_layers} → ${INFO.n_layers}`, "physical → virtual layers"], [INFO.n_experts, "experts per layer"],
    [INFO.top_k, "experts run per token"], [INFO.units_per_expert.toLocaleString(), "neurons per expert"],
    [INFO.d_mlp.toLocaleString(), "neurons per layer (all experts)"], [INFO.d_model.toLocaleString(), "residual stream width"],
    [INFO.vocab.toLocaleString(), "vocabulary tokens"], [INFO.n_heads, "attention heads / layer"],
    [INFO.params, "parameters"], [INFO.activation, "activation function"],
  ] : [
    [INFO.n_layers, "decoder layers"], [INFO.d_mlp.toLocaleString(), "MLP neurons per layer"],
    [INFO.total_neurons.toLocaleString(), "MLP neurons total"], [INFO.d_model.toLocaleString(), "residual stream width"],
    [INFO.vocab.toLocaleString(), "vocabulary tokens"], [INFO.n_heads, "attention heads / layer"],
    CUR_MODEL === "qwen" ? [INFO.layer_types.filter(t => t.includes("linear")).length, "linear-attention layers"] : [INFO.sliding_window, "sliding window (tokens)"],
    [INFO.activation, "activation function"],
  ];
  $("#model-facts").innerHTML = `<h2>${esc(INFO.display)}, by the numbers <span class="hint">${esc(INFO.quant)}</span></h2><div class="facts">${f.map(([v, l]) => `<div class="fact"><b>${esc(v)}</b><span>${l}</span></div>`).join("")}</div>`;
}

// ------------------------------------------------------------------ learn
const STAGES = {
  tok: "<b>Tokenizer.</b> Text is chopped into <i>tokens</i>: whole words, word pieces, punctuation, even single bytes. Gemma has a vocabulary of 262,144 tokens. \" Paris\" (with the leading space) is one token; a rare word might be three. Everything after this point works on token IDs, not letters, which is why LLMs are bad at counting letters.",
  emb: "<b>Embedding.</b> Each token ID looks up a row in a giant table: a list of 3,840 numbers (a <i>vector</i>). Similar words end up with similar vectors. This vector becomes the token's <b>residual stream</b>, a running scratchpad that every layer reads from and adds to.",
  layer: "<b>Decoder layers.</b> The same block repeated 48 times. Each layer <i>adds</i> something to every token's residual stream: first an attention update, then an MLP update. Nothing is overwritten, only added. Early layers handle surface features; later layers handle meaning and the final answer.",
  attn: "<b>Attention.</b> The only place tokens talk to each other. Each of 16 heads asks \"which earlier tokens are relevant to me?\" and copies information from them. E.g. on \"of\" in \"The Eiffel Tower is located in the city of\", a head might pull in \"Eiffel Tower\". Gemma alternates: 5 layers of <i>sliding window</i> attention (last 1024 tokens) then 1 <i>global</i> layer.",
  mlp: "<b>MLP: where the neurons live.</b> Applied to each token independently. 15,360 neurons each check the residual stream for a pattern (gate·up), and if found, write a vector back. Researchers think MLPs store much of the model's <i>knowledge</i>: facts like \"Eiffel Tower → Paris\" are often retrieved here. This is what the Neuron inspector lets you study.",
  unemb: "<b>Unembedding.</b> After the last layer, the final residual vector is normalised and compared (dot product) with every token's embedding. Gemma reuses the same table for input and output (\"tied embeddings\"). The result is one score (<i>logit</i>) per vocabulary entry. The <b>logit lens</b> applies this step early, at every layer.",
  out: "<b>Softmax → next token.</b> Scores become probabilities that sum to 1. Generating text = pick a token (often the top one), append it, and run the whole thing again. That's it: the whole \"intelligence\" is in the numbers inside the weights.",
};
// Inkling's version of each stage (falls back to the Gemma text where they're the same)
const STAGES_INKLING = {
  tok: "<b>Tokenizer.</b> Text is chopped into <i>tokens</i>: whole words, word pieces, punctuation. Inkling has a vocabulary of about 200,000 tokens. \" Tower\" (with the leading space) is one token; a rare word might be several. Everything after this point works on token IDs, not letters.",
  emb: "<b>Embedding.</b> Each token ID looks up a row in a giant table: a list of 2,304 numbers (a <i>vector</i>), normalised. This starts the token's <b>residual stream</b>, the scratchpad every layer reads and writes. Inkling also keeps a copy of the stream every 6 layers (<i>block states</i>) that later layers can attend back to.",
  layer: "<b>Decoder layers, with a loop.</b> 24 physical layers, but layers 6–17 run <b>three times in a row</b>, so a token goes through 6 + 12×3 + 6 = 48 steps (this app's <i>virtual layers</i>). Each pass of the loop gets a summary (\"messages\") of the previous pass, so the model can rethink without writing more words.",
  attn: "<b>Attention.</b> The only place tokens talk to each other. 24 query heads ask \"which earlier tokens matter to me?\" and copy information from them. Most layers use a <i>sliding window</i> (last 1024 tokens); every 6th layer (5, 11, 17, 23) sees everything. Inkling uses learned relative-position biases and per-token <i>attention sinks</i> instead of a &lt;bos&gt; sink.",
  mlp: "<b>Mixture of experts: where the neurons live.</b> A router scores 128 small MLPs (\"experts\") for the token and runs only the top 8. Each expert has 1,152 neurons with a softcapped SwiGLU activation. Different tokens use different experts, so experts tend to specialise (code, numbers, a language…). In this app a neuron = one unit of one expert, and it is exactly 0 when its expert isn't picked.",
  unemb: "<b>Unembedding.</b> The final read-out attends over the block states, normalises, and multiplies by a separate output table (Inkling does <i>not</i> tie input and output embeddings). Scores are soft-capped at ±30. The <b>logit lens</b> applies this same read-out after every virtual layer.",
};
const STAGES_QWEN = {
  tok: "<b>Tokenizer.</b> Text is chopped into <i>tokens</i> with a 248,320-entry byte-pair vocabulary covering many languages and code. \" Paris\" (with the leading space) is one token. Everything after this point works on token IDs, not letters.",
  emb: "<b>Embedding.</b> Each token ID looks up a row of 4,096 numbers: the start of its <b>residual stream</b>, the running scratchpad every layer reads from and adds to.",
  layer: "<b>Decoder layers.</b> 32 layers, in a repeating pattern of 3 linear-attention layers then 1 full-attention layer. Each layer <i>adds</i> an attention update and an MLP update to every token's residual stream.",
  attn: "<b>Attention, two kinds.</b> <i>Gated DeltaNet</i> (24 layers): each of 32 heads keeps a fixed-size memory matrix, fades it through a learned decay gate at every token and writes the new key→value pair in with the delta rule, so the cost per token never grows. <i>Full attention</i> (layers 3, 7, …, 31; 16 query heads sharing 4 key/value heads) looks back at every token exactly, with an extra output gate.",
  mlp: "<b>MLP: where the neurons live.</b> 12,288 neurons per layer, each computing silu(x·W_gate[i]) × (x·W_up[i]) and writing that much of its W_down column back. Like Gemma's, this is where much of the model's factual knowledge is thought to live.",
  unemb: "<b>Unembedding.</b> The final residual vector is normalised and multiplied by a separate output table (not tied to the input embeddings), giving one score per vocabulary entry. The <b>logit lens</b> applies this after every layer.",
};
$$("#pipeline .stage").forEach(g => g.addEventListener("click", e => {
  e.stopPropagation();
  $$("#pipeline .stage").forEach(x => x.classList.remove("sel"));
  g.classList.add("sel");
  const per = { inkling: STAGES_INKLING, qwen: STAGES_QWEN }[CUR_MODEL] || {};
  $("#stage-text").innerHTML = per[g.dataset.s] || STAGES[g.dataset.s];
}));
$("#stage-text").innerHTML = "👆 Click any box above to learn what that stage does.";

// ------------------------------------------------------------------ probe
const PRESETS = [
  "The Eiffel Tower is located in the city of",
  "def add(a, b):\n    return a",
  "I absolutely hated this restaurant. The food was",
  "Le chat est sur la",
  "1, 2, 3, 4, 5, 6,",
  "Albert Einstein was born in the year",
  "She went to the store because she needed to buy some",
  "The opposite of hot is",
];
$("#presets").innerHTML = PRESETS.map(p => `<button>${esc(p.replace(/\n/g, "↵"))}</button>`).join("");
$$("#presets button").forEach((b, i) => b.onclick = () => { $("#prompt").value = PRESETS[i]; runProbe(); });
$("#run").onclick = runProbe;
$("#prompt").addEventListener("keydown", e => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) runProbe(); });

async function runProbe() {
  const b = $("#run"); b.disabled = true; b.innerHTML = '<span class="spin"></span> running…';
  try {
    PROBE = await api("/api/analyze", { text: $("#prompt").value, chat: $("#chat").checked });
    PROBE.chosen = null;
    selTok = PROBE.tokens.length - 1;
    $("#probe-out").classList.remove("hidden");
    renderProbe();
  } catch (e) { alert(e.message); }
  b.disabled = false; b.textContent = `Run through ${MT().mn} ▶`;
}

function renderProbe() {
  const P = PROBE;
  const K = P.kinds || [];
  $("#tokens").innerHTML = P.tokens.map((t, i) => `<span class="tok k-${K[i] || "text"}${i === selTok ? " sel" : ""}" data-i="${i}">${showTok(t)}<small>${i}</small></span>`).join("");
  if (typeof probeExtras === "function") probeExtras();
  $$("#tokens .tok").forEach(el => el.onclick = () => { selTok = +el.dataset.i; renderProbe(); });
  $("#next").innerHTML = P.next_tokens.map(n => barRow(n.tok, n.p, P.next_tokens[0].p, (n.p * 100).toFixed(1) + "%")).join("");
  $("#sel-tok").innerHTML = showTok(P.tokens[selTok]);
  $("#norm-hint").textContent = P.normalised ? "score = activation ÷ neuron's atlas peak" : "raw activation (build atlas for normalised scores)";
  const top = P.top_neurons[selTok], mx = Math.max(...top.map(t => t.score), 1e-6);
  $("#topn").innerHTML = top.map(t => `<div class="nitem" data-l="${t.layer}" data-i="${t.idx}">
     <span class="id">${nid(t.layer, t.idx)}</span><span class="lb"><div style="width:${Math.max(2, 100 * t.score / mx)}%"></div></span>
     <span class="v">${t.score.toFixed(2)}</span></div>`).join("");
  $$("#topn .nitem").forEach(el => el.onclick = () => openNeuron(+el.dataset.l, +el.dataset.i));
  drawHeat(); renderLens();
}

function barRow(label, v, max, txt) {
  return `<div class="bar"><span class="lbl">${showTok(label)}</span><span class="track"><span class="fill" style="display:block;width:${100 * v / (max || 1)}%"></span></span><span class="v">${txt}</span></div>`;
}

function drawHeat() {
  const mode = $("input[name=hm]:checked").value, M = PROBE[mode], L = M.length, T = M[0].length;
  const cw = Math.max(14, Math.min(40, Math.floor(1100 / T))), ch = 10, c = $("#heat");
  c.width = cw * T + 40; c.height = ch * L + 4;
  const g = c.getContext("2d"); g.clearRect(0, 0, c.width, c.height);
  // skip BOS column for scaling (it's an outlier "attention sink")
  // scale to the 97th percentile so one outlier cell doesn't make everything dark
  const all = []; M.forEach(r => r.forEach((v, t) => { if (t > 0 || T === 1) all.push(v); }));
  all.sort((a, b) => a - b);
  const mx = all[Math.floor(all.length * 0.97)] || 1;
  for (let l = 0; l < L; l++) for (let t = 0; t < T; t++) {
    const v = Math.min(1, M[l][t] / (mx || 1));
    g.fillStyle = `hsl(${220 - 180 * v},80%,${8 + 55 * v}%)`;
    g.fillRect(40 + t * cw, l * ch, cw - 1, ch - 1);
  }
  g.fillStyle = "#9097ab"; g.font = "9px monospace";
  for (let l = 0; l < L; l += 6) g.fillText("L" + l, 2, l * ch + 9);
  g.strokeStyle = "#ffb057"; g.strokeRect(40 + selTok * cw, 0, cw - 1, L * ch);
  c.onclick = e => {
    const r = c.getBoundingClientRect(), x = e.clientX - r.left - 40, y = e.clientY - r.top;
    const t = Math.floor(x / cw), l = Math.floor(y / ch);
    if (t >= 0 && t < T && l >= 0 && l < L) { selTok = t; renderProbe(); openLayer(l); showTab("layers"); }
  };
}
$$("input[name=hm]").forEach(r => r.onchange = drawHeat);

function renderLens() {
  const P = PROBE, T = P.tokens.length, W = 24;
  const a0 = T > 2 * W + 1 ? Math.max(0, Math.min(selTok - W, T - 2 * W - 1)) : 0, a1 = T > 2 * W + 1 ? a0 + 2 * W + 1 : T;
  $("#lens-range").textContent = a1 - a0 < T ? `showing tokens ${a0}–${a1 - 1} of ${T}, around the selected one` : "";
  let h = "<tr><th>layer</th>" + P.tokens.slice(a0, a1).map((t, j) => `<th${a0 + j === selTok ? ' class="sel"' : ""}>${showTok(t)}</th>`).join("") + "</tr>";
  for (let l = 0; l < P.n_layers; l++) {
    h += `<tr><td class="l">L${l}</td>` + P.logit_lens[l].slice(a0, a1).map(c => {
      const a = Math.min(1, c.p * 1.3);
      return `<td style="background:rgba(122,162,255,${a * 0.8})" title="p=${c.p}">${showTok(c.tok)}</td>`;
    }).join("") + "</tr>";
  }
  $("#lens").innerHTML = h;
  const w = $(".lenswrap"); w.scrollTop = w.scrollHeight;
}

// ------------------------------------------------------------------ neuron
function openNeuron(l, i) { $("#n-layer").value = l; $("#n-idx").value = i; showTab("neuron"); loadNeuron(); }
$("#n-go").onclick = loadNeuron;
$("#n-rand").onclick = () => { $("#n-layer").value = Math.floor(Math.random() * (INFO?.n_layers || 48)); $("#n-idx").value = Math.floor(Math.random() * (INFO?.d_mlp || 15360)); loadNeuron(); };
$("#n-prev").onclick = () => { $("#n-idx").value = Math.max(0, +$("#n-idx").value - 1); loadNeuron(); };
$("#n-next").onclick = () => { $("#n-idx").value = +$("#n-idx").value + 1; loadNeuron(); };
// Inkling: expert/unit boxes <-> flat neuron index
const syncEU = () => { if (!isMoE()) return; const U = INFO.units_per_expert, i = +$("#n-idx").value; $("#n-exp").value = Math.floor(i / U); $("#n-unit").value = i % U; };
$("#n-idx").addEventListener("input", syncEU);
$$("#n-exp, #n-unit").forEach(el => el.addEventListener("input", () => { $("#n-idx").value = +$("#n-exp").value * INFO.units_per_expert + +$("#n-unit").value; }));
$$("#n-exp, #n-unit").forEach(el => el.addEventListener("keydown", e => { if (e.key === "Enter") loadNeuron(); }));

async function loadNeuron() {
  const l = +$("#n-layer").value, i = +$("#n-idx").value;
  syncEU();
  $("#n-title").innerHTML = `<span class="spin"></span>`;
  try {
    const n = await api(`/api/neuron/${l}/${i}`);
    curNeuron = n;
    $("#n-empty").classList.add("hidden"); $("#n-out").classList.remove("hidden");
    $("#n-addsteer").classList.remove("hidden"); $("#n-addsteer").textContent = "➕ Add to steering lab";
    $("#n-title").innerHTML = n.expert != null
      ? `Layer ${l} · Expert ${n.expert} · Unit ${n.unit} · ${esc(n.layer_type.replace("_", " "))}<div class="nmeta"><span>physical layer ${n.phys_layer}</span>${n.shares_weights_with.length ? `<span>same weights as virtual layers ${n.shares_weights_with.join(", ")}</span>` : ""}<span>${esc(n.storage)}</span></div>`
      : `Layer ${l} · Neuron ${i} · ${esc(n.layer_type.replace("_", " "))}`;
    // prompt activations
    if (n.prompt) {
      const mx = Math.max(...n.prompt.acts.slice(1).map(Math.abs), 1e-6);
      $("#n-prompt").innerHTML = n.prompt.tokens.map((t, k) => {
        const a = n.prompt.acts[k], v = Math.min(1, Math.abs(a) / mx);
        const col = a >= 0 ? `rgba(62,207,142,${v})` : `rgba(255,107,107,${v})`;
        return `<span class="tok" style="background:${col}" title="${a}">${showTok(t)}<small>${a.toFixed(2)}</small></span>`;
      }).join("");
    } else $("#n-prompt").innerHTML = '<span class="hint">Run a prompt in the Probe tab to see this.</span>';
    // atlas
    if (n.atlas) {
      $("#n-atlas-stats").textContent = `mean ${n.atlas.mean} · strongly on for ${(n.atlas.frac_on * 100).toFixed(2)}% of tokens`;
      $("#n-atlas").innerHTML = n.atlas.examples.map(ex => `<div class="ex"><span class="a">${ex.act.toFixed(2)}</span>${ex.tokens.map((t, k) => k === ex.pos ? `<b>${showTok(t)}</b>` : showTok(t)).join("")}</div>`).join("") || '<span class="hint">never fired positively on the corpus</span>';
    } else { $("#n-atlas-stats").textContent = ""; $("#n-atlas").innerHTML = '<span class="hint">Build the atlas (bottom right) to see the snippets that make this neuron fire hardest.</span>'; }
    const tl = arr => arr.map(p => `<span>${showTok(p.tok)}<i>${p.s.toFixed(2)}</i></span>`).join("");
    $("#n-prom").innerHTML = tl(n.promote.slice(0, 12)); $("#n-supp").innerHTML = tl(n.suppress.slice(0, 12));
    $("#n-reads").innerHTML = tl(n.reads.slice(0, 16));
    $("#n-stats").innerHTML = (n.expert != null ? `<span>0 unless expert ${n.expert} is routed</span>` : "") + `<span>‖W_down[:,i]‖ = ${n.out_norm}</span><span>‖W_gate[i]‖ = ${n.gate_norm}</span><span>‖W_up[i]‖ = ${n.up_norm}</span><span>cos(gate, up) = ${n.gate_up_cos}</span>`;
    $("#n-abl").innerHTML = ""; $("#n-expl").textContent = "";
  } catch (e) { $("#n-title").textContent = e.message; }
}

$$(".abl").forEach(b => b.onclick = async () => {
  if (!curNeuron) return;
  const out = $("#n-abl"); out.innerHTML = '<span class="spin"></span>';
  try {
    const r = await api(`/api/neuron/${curNeuron.layer}/${curNeuron.idx}/ablate`, { scale: +b.dataset.s });
    const list = a => a.map(x => barRow(x.tok, x.p, a[0].p, (x.p * 100).toFixed(1) + "%")).join("");
    const d = (a, sgn) => a.filter(x => x.d > 1e-4).map(x => `<span>${showTok(x.tok)}<i>${sgn}${(x.d * 100).toFixed(2)}%</i></span>`).join("") || '<span class="hint">none</span>';
    out.innerHTML = `<div class="abl-res"><p>Predicting the token after <span class="tokpill">${showTok(r.token)}</span> with the neuron ×${r.scale}.
       KL divergence = <b>${r.kl.toExponential(2)}</b> ${r.kl < 1e-3 ? "(tiny: this neuron barely matters here; normal for most neurons!)" : r.kl > 0.05 ? "(big effect!)" : ""}</p>
      <div class="cols"><div><h3>Before</h3>${list(r.before)}</div><div><h3>After</h3>${list(r.after)}</div></div>
      <div class="two mt"><div><h3>Rose most</h3><div class="toklist inline">${d(r.rose, "+")}</div></div><div><h3>Fell most</h3><div class="toklist inline">${d(r.fell, "−")}</div></div></div></div>`;
  } catch (e) { out.textContent = e.message; }
});

$("#n-explain").onclick = async () => {
  if (!curNeuron) return;
  const o = $("#n-expl"), b = $("#n-explain"); b.disabled = true; o.innerHTML = `<span class="spin"></span> ${MT().mn} is thinking about ${CUR_MODEL === "gemma" ? "her" : "its"} own neuron…`;
  try { o.innerHTML = esc((await api(`/api/neuron/${curNeuron.layer}/${curNeuron.idx}/explain`, {})).text).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>"); }
  catch (e) { o.textContent = e.message; }
  b.disabled = false;
};

// ------------------------------------------------------------------ layers
function renderLayerStrip() {
  const types = INFO?.layer_types || [];
  const pass = t => (t.match(/loop pass (\d)/) || [])[1];
  $("#layerstrip").innerHTML = types.map((t, l) => `<div class="lcell${t.includes("full") ? " full" : ""}${pass(t) ? " loop" + pass(t) : ""}" data-l="${l}" title="${esc(t)}${INFO?.vmap ? " · physical layer " + INFO.vmap[l] : ""}">${l}</div>`).join("");
  $$("#layerstrip .lcell").forEach(c => c.onclick = () => openLayer(+c.dataset.l));
}
async function openLayer(l) {
  renderLayerStrip();
  $$(`#layerstrip .lcell`).forEach(c => c.classList.toggle("sel", +c.dataset.l === l));
  const out = $("#layer-out"); out.innerHTML = '<div class="card"><span class="spin"></span></div>';
  const r = await api(`/api/layer/${l}`);
  const item = (n, v, sub) => `<div class="nitem" data-l="${l}" data-i="${n}"><span class="id">${nid(l, n).replace(/^L\d+·/, "")}</span><span class="hint">${sub}</span><span class="v">${v}</span></div>`;
  out.innerHTML = `<div class="card"><h2>Layer ${l}: strongest on your prompt</h2><div class="neuronlist">${r.top ? r.top.map(n => item(n.idx, n.act.toFixed(2), "peak at " + showTok(n.tok))).join("") : '<span class="hint">run a prompt first</span>'}</div></div>
    <div class="card"><h2>Layer ${l}: most selective neurons <span class="hint">high peak, rarely on: often the cleanest concepts</span></h2><div class="neuronlist">${r.selective ? r.selective.map(n => item(n.idx, n.peak.toFixed(2), `on ${(n.frac_on * 100).toFixed(2)}%`)).join("") : '<span class="hint">build the atlas first</span>'}</div></div>`;
  $$("#layer-out .nitem").forEach(el => el.onclick = () => openNeuron(+el.dataset.l, +el.dataset.i));
}

// ------------------------------------------------------------------ chat
// (see think.js)

poll();
