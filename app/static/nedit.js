// "Edit neurons" tab: permanent neuron edits (saved on the server, applied to every request).
// Uses globals from app.js ($, $$, esc, api, nid, openNeuron, showTab, INFO, CUR_MODEL, MT) and steer.js (STEER, strength).
let NEDITS = [];

const KIND = {
  silence: { icon: "🔇", label: "Silence", op: "scale", amt: false, value: () => 0 },
  weaken: { icon: "🔉", label: "Weaken", op: "scale", amt: false, value: () => 0.5 },
  amplify: { icon: "🔊", label: "Amplify", op: "scale", amt: true, value: n => n },
  invert: { icon: "🔄", label: "Invert", op: "scale", amt: false, value: () => -1 },
  clamp: { icon: "💡", label: "Always on", op: "set", amt: true, value: (n, peak) => n * peak },
  nudge: { icon: "➕", label: "Nudge", op: "add", amt: true, value: n => n },
  "concept-boost": { icon: "💡", label: "Boost concept", op: "set", amt: true, value: (n, peak) => n * peak },
  "concept-silence": { icon: "🔇", label: "Silence concept", op: "scale", amt: false, value: () => 0 },
  "concept-weaken": { icon: "🔉", label: "Weaken concept", op: "scale", amt: false, value: () => 0.5 },
  "concept-amplify": { icon: "🔊", label: "Amplify concept", op: "scale", amt: true, value: n => n },
  steering: { icon: "🧪", label: "From the Steering lab" },
  custom: { icon: "✏️", label: "Custom" },
};
const kindTag = k => { const d = KIND[k] || KIND.custom; return `<span class="ktag">${d.icon} ${esc(d.label)}</span>`; };
const opText = it => it.op === "scale" ? `×${+it.value.toFixed(3)}` : it.op === "add" ? `+${+it.value.toFixed(3)}` : `=${+it.value.toFixed(3)}`;

async function peakOf(l, i) {
  try { const n = await api(`/api/neuron/${l}/${i}`); return n.atlas?.examples?.[0]?.act ?? null; } catch { return null; }
}

function syncAmt() {
  $("#ne-amt-l").classList.toggle("hidden", !KIND[$("#ne-kind").value].amt);
  $("#nc-amt-l").classList.toggle("hidden", !KIND[$("#nc-kind").value].amt);
  const k = $("#ne-kind").value;
  $("#ne-one-hint").textContent = {
    amplify: "N = multiplier, e.g. 3.", clamp: "N × the neuron's strongest activation in the atlas (1 = fully on, as at its peak).",
    nudge: "N = amount added to the activation (typical peaks are 2–20).",
  }[k] || "";
}
$("#ne-kind").onchange = syncAmt;
$("#nc-kind").onchange = syncAmt;

// ---- one neuron
$("#ne-look").onclick = () => openNeuron(+$("#ne-l").value, +$("#ne-i").value);
$("#ne-save1").onclick = async () => {
  const l = +$("#ne-l").value, i = +$("#ne-i").value, k = $("#ne-kind").value, d = KIND[k], n = +$("#ne-amt").value;
  const b = $("#ne-save1"); b.disabled = true;
  try {
    let peak = 1;
    if (k === "clamp") {
      peak = await peakOf(l, i);
      if (peak == null) { alert("This neuron has no atlas peak yet (build the atlas first), so use Nudge instead."); return; }
    }
    const value = +d.value(n, peak).toFixed(4);
    const name = $("#ne-name").value.trim() || `${d.label} ${nid(l, i)}${d.amt ? (k === "clamp" ? ` (peak ×${n})` : ` (${k === "nudge" ? "+" : "×"}${n})`) : ""}`;
    NEDITS = await api("/api/neuron_edits", { name, kind: k, items: [{ layer: l, idx: i, op: d.op, value }] });
    $("#ne-name").value = "";
    renderNedits(); afterChange();
  } catch (e) { alert(e.message); } finally { b.disabled = false; }
};

// ---- concept
const NC_PRESETS = ["Paris, the Eiffel Tower", "the ocean, waves", "anger, rage", "dogs, puppies", "happy, joyful", "def function(): return"];
$("#nc-presets").innerHTML = NC_PRESETS.map(c => `<button>${esc(c.split(",")[0])}</button>`).join("");
$$("#nc-presets button").forEach((b, i) => b.onclick = () => { $("#nc-text").value = NC_PRESETS[i]; });
$("#nc-save").onclick = async () => {
  const text = $("#nc-text").value.trim(); if (!text) return;
  const k = $("#nc-kind").value, d = KIND[k], n = +$("#nc-amt").value;
  const b = $("#nc-save"); b.disabled = true; $("#nc-out").innerHTML = '<p><span class="spin"></span> finding neurons…</p>';
  try {
    const r = await api("/api/concept", { text, n: +$("#nc-n").value, layer_min: +$("#nc-lmin").value, layer_max: +$("#nc-lmax").value });
    if (!r.length) { $("#nc-out").textContent = "No neurons found."; return; }
    const items = r.map(x => ({ layer: x.layer, idx: x.idx, op: d.op, value: +d.value(n, x.peak).toFixed(4) }));
    const name = `${d.label.replace(" concept", "")} “${text.split(",")[0].trim()}”${d.amt ? ` (${k === "concept-boost" ? "peak " : ""}×${n})` : ""}`;
    NEDITS = await api("/api/neuron_edits", { name, kind: k, note: text, items });
    $("#nc-out").innerHTML = `<p class="hint">Saved “${esc(name)}”: ${items.length} neurons. Try it in the test below or in Chat.</p>`;
    renderNedits(); afterChange();
  } catch (e) { $("#nc-out").textContent = e.message; } finally { b.disabled = false; }
};

// ---- list
async function loadNedits() {
  try { NEDITS = await api("/api/neuron_edits"); } catch { NEDITS = []; }
  renderNedits();
}
function renderNedits() {
  const on = NEDITS.filter(g => g.enabled !== false);
  const neurons = on.reduce((s, g) => s + g.items.length, 0);
  $("#ne-count").textContent = NEDITS.length ? `${on.length} of ${NEDITS.length} on · ${neurons} neuron${neurons === 1 ? "" : "s"} edited` : "";
  $("#ne-onoff").innerHTML = on.length ? `<b class="neon">● ${on.length} edit${on.length > 1 ? "s" : ""} on</b>: every tab is using the edited ${esc(MT().mn)} right now.`
    : `No edits on: ${esc(MT().mn)} is running exactly as released.`;
  $("#ne-list").innerHTML = NEDITS.length ? NEDITS.map(g => `<div class="nerow ${g.enabled === false ? "off" : ""}" data-id="${g.id}">
      <label class="switch" title="on/off"><input type="checkbox" ${g.enabled === false ? "" : "checked"}><span></span></label>
      <div class="ne-main"><b>${esc(g.name)}</b> ${kindTag(g.kind)} <span class="hint">${g.items.length} neuron${g.items.length > 1 ? "s" : ""} · ${esc(g.created || "")}</span>
        <details><summary class="hint">neurons</summary><div class="nechips">${g.items.slice(0, 300).map(it =>
          `<span class="nechip" data-l="${it.layer}" data-i="${it.idx}" title="open in inspector">${nid(it.layer, it.idx)} <i>${opText(it)}</i></span>`).join("")}${g.items.length > 300 ? " …" : ""}</div></details></div>
      <button class="ne-del" title="delete">✕</button></div>`).join("")
    : '<span class="hint">Nothing saved yet. Edit a neuron or a concept above, use "Save as permanent edit" in the Steering lab, or "Edit permanently" in the Neuron inspector.</span>';
  $$("#ne-list .nerow").forEach(row => {
    const id = row.dataset.id;
    $("input", row).onchange = async ev => { NEDITS = await api(`/api/neuron_edits/${id}`, { enabled: ev.target.checked }, "PATCH"); renderNedits(); afterChange(); };
    $(".ne-del", row).onclick = async () => {
      if (!confirm("Delete this edit? (Switch it off instead to keep it for later.)")) return;
      NEDITS = await api(`/api/neuron_edits/${id}`, undefined, "DELETE"); renderNedits(); afterChange();
    };
    $$(".nechip", row).forEach(c => c.onclick = () => openNeuron(+c.dataset.l, +c.dataset.i));
  });
}
$("#ne-alloff").onclick = async () => {
  for (const g of NEDITS.filter(g => g.enabled !== false)) NEDITS = await api(`/api/neuron_edits/${g.id}`, { enabled: false }, "PATCH");
  renderNedits(); afterChange();
};
$("#ne-delall").onclick = async () => {
  if (!NEDITS.length || !confirm(`Delete all ${NEDITS.length} saved neuron edits of ${MT().mn}?`)) return;
  NEDITS = await api("/api/neuron_edits", undefined, "DELETE"); renderNedits(); afterChange();
};
// edits change every output: refresh the header now instead of at the next status poll
function afterChange() {
  if (!INFO) return;
  const on = NEDITS.filter(g => g.enabled !== false);
  INFO.neuron_edits_on = on.length; INFO.neuron_edits_neurons = on.reduce((s, g) => s + g.items.length, 0);
  renderEditBadge();
}
function renderEditBadge() {
  let el = $("#ne-badge");
  if (!el) {
    el = document.createElement("button"); el.id = "ne-badge"; el.className = "nebadge";
    el.title = "Permanent neuron edits are on: every answer comes from the edited model. Click to manage them.";
    el.onclick = () => showTab("nedit");
    $("#status").after(el);
  }
  const n = INFO?.neuron_edits_on || 0;
  el.textContent = `✏️ ${n} neuron edit${n > 1 ? "s" : ""} on`;
  el.classList.toggle("hidden", !n);
}

// ---- test
const NE_PROMPTS = ["Describe your perfect weekend in a few sentences.", "Write a short poem about a cup of coffee.",
  "What is the capital of France?", "Tell me a two-sentence story about a robot.", "How are you feeling today?"];
$("#ne-presets").innerHTML = NE_PROMPTS.map(p => `<button>${esc(p)}</button>`).join("");
$$("#ne-presets button").forEach((b, i) => b.onclick = () => { $("#ne-prompt").value = NE_PROMPTS[i]; });
$("#ne-go").onclick = async () => {
  if (!NEDITS.some(g => g.enabled !== false)) { alert("Switch on at least one saved edit first."); return; }
  const b = $("#ne-go"); b.disabled = true; b.innerHTML = '<span class="spin"></span> generating twice…';
  const prompt = $("#ne-prompt").value;
  try {
    const think = $("#ne-think").checked && $("#ne-chat").checked;
    if (think && +$("#ne-max").value < 800) $("#ne-max").value = 800;
    const r = await api("/api/neuron_edits/compare", { prompt, max_new_tokens: +$("#ne-max").value, chat: $("#ne-chat").checked, thinking: think });
    const k = r.kl_first, verdict = k < 1e-3 ? "almost no effect on the first word" : k < 0.1 ? "a noticeable shift" : k < 1 ? "a big shift" : "a massive shift";
    const names = NEDITS.filter(g => g.enabled !== false).map(g => g.name).join(", ");
    $("#ne-out").insertAdjacentHTML("afterbegin", `<div class="run"><p><b>${esc(prompt)}</b> <span class="hint">· ${esc(names)} (${r.n_neurons} neurons) · KL on first token ${k} (${verdict})</span></p>
      <div class="compare"><div><h3>Original ${MT().mn}</h3>${thoughtBlock(r.original_thinking)}${esc(r.original)}</div><div class="steered"><h3>Edited ${MT().mn}</h3>${thoughtBlock(r.edited_thinking)}${esc(r.edited)}</div></div></div>`);
  } catch (e) { alert(e.message); }
  b.disabled = false; b.textContent = "Generate original vs edited ▶";
};

// ---- links from the other tabs
$("#n-perm").onclick = () => {
  $("#ne-l").value = $("#n-layer").value; $("#ne-i").value = $("#n-idx").value;
  showTab("nedit"); $("#ne-kind").focus();
};
$("#s-save").onclick = async () => {
  if (!STEER.length) { alert("Add at least one neuron edit first."); return; }
  const name = prompt(`Name for this permanent edit (${STEER.length} neurons, strength ×${strength()}):`, "steering edit");
  if (name == null) return;
  const items = STEER.map(e => ({ layer: e.layer, idx: e.idx, op: e.op, value: e.op === "scale" ? e.value : e.value * strength() }));
  try {
    NEDITS = await api("/api/neuron_edits", { name: name || "steering edit", kind: "steering", items });
    renderNedits(); afterChange();
    $("#s-save").textContent = "✓ Saved: see Edit neurons";
    setTimeout(() => { $("#s-save").textContent = "💾 Save as permanent edit"; }, 4000);
  } catch (e) { alert(e.message); }
};

// called by app.js once the model is known
function neditModelApplied() {
  const maxL = INFO.n_layers - 1, maxN = INFO.d_mlp - 1;
  $$("#ne-l, #nc-lmin, #nc-lmax").forEach(e => e.max = maxL);
  $("#ne-i").max = maxN;
  if (CUR_MODEL === "qwen") {  // Qwen's neurons are more mixed: more neurons, a bit above peak (see steer.js)
    $("#nc-n").value = 60; $("#nc-lmin").value = 0; $("#nc-lmax").value = maxL; $("#nc-amt").value = 1.75;
    $("#ne-l").value = 20; $("#ne-i").value = 0;
  } else if (CUR_MODEL === "gemma") {  // Gemma's concept neurons are cleaner with a few related words
    $("#nc-text").value = "Paris, France, the Eiffel Tower, French croissants, the Seine";
    $("#nc-amt").value = 3;  // tested: 30 neurons, layers 10–40: ×1 no change, ×3 "a perfect weekend would be spent in Paris", ×5 gibberish
  } else if (isMoE()) {
    $("#nc-lmin").value = 0; $("#nc-lmax").value = maxL; $("#ne-l").value = 20; $("#ne-i").value = 0;
  }
  $("#nc-lmax").value = Math.min(+$("#nc-lmax").value, maxL);
  syncAmt(); loadNedits(); renderEditBadge();
}
syncAmt();
