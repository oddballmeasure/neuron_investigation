// Steering lab: edit neurons during generation. Uses globals from app.js ($, $$, esc, api, openNeuron, curNeuron).
let STEER = [];  // [{layer, idx, op, value, peak}]  (one list per model)
const steerKey = () => CUR_MODEL === "gemma" || !CUR_MODEL ? "steer" : "steer_" + CUR_MODEL;
const loadSteer = () => { try { STEER = JSON.parse(localStorage.getItem(steerKey()) || "[]"); } catch { STEER = []; } };
const saveSteer = () => { try { localStorage.setItem(steerKey(), JSON.stringify(STEER)); } catch {} };
// called by app.js once the model is known
function onModelApplied() {
  loadSteer();
  if (isMoE()) { $("#s-l").value = 20; $("#s-i").value = 0; }
  if (CUR_MODEL === "qwen") {
    // Qwen's neurons are more mixed: long word lists average out to generic neurons, so use
    // short concepts, more neurons and a narrow strength window (tested: "Paris, the Eiffel Tower", top 60:
    // ×1.5 no change, ×1.75 → "a trip to the Eiffel Tower, and a visit to the Louvre", ×2+ loops).
    CONCEPTS.splice(0, CONCEPTS.length, "Paris, the Eiffel Tower", "the ocean, waves", "anger, rage",
      "def function(): return", "dogs, puppies", "happy, joyful");
    renderConceptPresets();
    $("#c-text").value = CONCEPTS[0]; $("#c-n").value = 60;
    $("#c-lmin").value = 0; $("#c-lmax").value = INFO.n_layers - 1;
    $("#s-l").value = 20; $("#s-i").value = 0;
    $("#s-str").value = 1.75; $("#s-strv").textContent = "×1.75";
  }
  renderSteer();
}
const strength = () => +$("#s-str").value;

function renderSteer() {
  $("#s-strv").textContent = "×" + strength();
  $("#s-count").textContent = STEER.length ? `${STEER.length} neuron${STEER.length > 1 ? "s" : ""} edited` : "";
  $("#s-list").innerHTML = STEER.length ? STEER.map((e, k) => {
    const eff = e.op === "scale" ? `a × ${e.value}` : e.op === "add" ? `a + ${(e.value * strength()).toFixed(2)}` : `a = ${(e.value * strength()).toFixed(2)}`;
    return `<div class="srow" data-k="${k}"><span class="id" title="open in inspector">${nid(e.layer, e.idx)}</span>
      <select>${["set", "scale", "add"].map(o => `<option${o === e.op ? " selected" : ""}>${o}</option>`).join("")}</select>
      <input type="number" step="0.1" value="${e.value}">
      <span class="eff">${eff}${e.peak != null ? ` · peak ${e.peak}` : ""}</span>
      <button title="remove">✕</button></div>`;
  }).join("") : '<span class="hint">No edits yet. Find a concept on the left, add a neuron above, or use "Add to steering lab" in the inspector.</span>';
  $$("#s-list .srow").forEach(r => {
    const k = +r.dataset.k, e = STEER[k];
    $(".id", r).onclick = () => openNeuron(e.layer, e.idx);
    $("select", r).onchange = ev => {
      e.op = ev.target.value;
      if (e.op === "scale") e.value = 0; else if (e.peak != null) e.value = e.peak;
      saveSteer(); renderSteer();
    };
    $("input", r).onchange = ev => { e.value = +ev.target.value; saveSteer(); renderSteer(); };
    $("button", r).onclick = () => { STEER = STEER.filter((_, j) => j !== k); saveSteer(); renderSteer(); };
  });
}

async function addSteer(layer, idx, peak) {
  if (STEER.some(e => e.layer === layer && e.idx === idx)) return;
  if (peak == null) {
    try { const n = await api(`/api/neuron/${layer}/${idx}`); peak = n.atlas?.examples?.[0]?.act ?? 5; } catch { peak = 5; }
  }
  peak = +(+peak).toFixed(2);
  STEER.push({ layer, idx, op: "set", value: peak, peak });
  saveSteer(); renderSteer();
}
$("#s-add").onclick = () => addSteer(+$("#s-l").value, +$("#s-i").value);
$("#s-clear").onclick = () => { STEER = []; saveSteer(); renderSteer(); };
$("#s-str").oninput = renderSteer;
$("#n-addsteer").onclick = () => {
  if (!curNeuron) return;
  addSteer(curNeuron.layer, curNeuron.idx, curNeuron.atlas?.examples?.[0]?.act);
  $("#n-addsteer").textContent = "✓ Added";
};

// ---- concept finder
const CONCEPTS = [
  "Paris, France, the Eiffel Tower, French croissants, the Seine",
  "ocean, waves, sailing, the sea, beach, salty water",
  "anger, furious, rage, hatred, yelling",
  "def function(): return code in Python programming",
  "dogs, puppies, barking, my dog, golden retriever",
  "happy, joyful, delighted, wonderful, celebration",
];
function renderConceptPresets() {
  $("#c-presets").innerHTML = CONCEPTS.map(c => `<button>${esc(c.split(",")[0])}</button>`).join("");
  $$("#c-presets button").forEach((b, i) => b.onclick = () => { $("#c-text").value = CONCEPTS[i]; findConcept(); });
}
renderConceptPresets();
$("#c-go").onclick = findConcept;

async function findConcept() {
  const b = $("#c-go"), out = $("#c-out"); b.disabled = true; out.innerHTML = '<p><span class="spin"></span></p>';
  try {
    const r = await api("/api/concept", { text: $("#c-text").value, n: +$("#c-n").value, layer_min: +$("#c-lmin").value, layer_max: +$("#c-lmax").value });
    out.innerHTML = `<div class="row mt-s"><button id="c-addall" class="primary">Add all ${r.length} (clamp to peak)</button>
      <span class="hint">score = how far above its normal activity, relative to its peak</span></div>
      <div class="neuronlist mt-s">${r.map((n, k) => `<div class="crow"><span class="id" data-k="${k}">${nid(n.layer, n.idx)}</span>
      <span class="hint">act ${n.act} · peak ${n.peak}</span><span class="v">${n.score.toFixed(2)}</span><button data-k="${k}">＋</button></div>`).join("")}</div>`;
    $$("#c-out .crow .id").forEach(el => el.onclick = () => { const n = r[+el.dataset.k]; openNeuron(n.layer, n.idx); });
    $$("#c-out .crow button").forEach(el => el.onclick = () => { const n = r[+el.dataset.k]; addSteer(n.layer, n.idx, n.peak); el.textContent = "✓"; });
    $("#c-addall").onclick = async () => { for (const n of r) await addSteer(n.layer, n.idx, n.peak); $("#c-addall").textContent = "✓ Added"; };
  } catch (e) { out.textContent = e.message; }
  b.disabled = false;
}

// ---- experiment
const STEER_PROMPTS = [
  "Describe your perfect weekend in a few sentences.", "Write a short poem about a cup of coffee.",
  "What did you have for breakfast?", "Tell me a two-sentence story about a robot.", "Give me one tip for staying productive.",
];
$("#s-presets").innerHTML = STEER_PROMPTS.map(p => `<button>${esc(p)}</button>`).join("");
$$("#s-presets button").forEach((b, i) => b.onclick = () => { $("#s-prompt").value = STEER_PROMPTS[i]; });
$("#s-go").onclick = runSteer;

async function runSteer() {
  if (!STEER.length) { alert("Add at least one neuron edit first."); return; }
  const b = $("#s-go"); b.disabled = true; b.innerHTML = '<span class="spin"></span> generating twice…';
  const items = STEER.map(e => ({ layer: e.layer, idx: e.idx, op: e.op, value: e.op === "scale" ? e.value : e.value * strength() }));
  const desc = `${STEER.length} edit${STEER.length > 1 ? "s" : ""} · strength ×${strength()}`;
  const prompt = $("#s-prompt").value;
  try {
    const think = $("#s-think").checked && $("#s-chat").checked;
    if (think && +$("#s-max").value < 800) $("#s-max").value = 800;  // thinking needs room before the answer
    const r = await api("/api/steer", { prompt, items, max_new_tokens: +$("#s-max").value, chat: $("#s-chat").checked, thinking: think });
    const k = r.kl_first;
    const verdict = k < 1e-3 ? "almost no effect on the first word" : k < 0.1 ? "a noticeable shift" : k < 1 ? "a big shift" : "a massive shift";
    $("#s-out").insertAdjacentHTML("afterbegin", `<div class="run"><p><b>${esc(prompt)}</b> <span class="hint">· ${desc} · KL on first token ${k} (${verdict})</span></p>
      ${INFO.neuron_edits_on ? `<p class="hint">Both versions include your ${INFO.neuron_edits_on} permanent neuron edit${INFO.neuron_edits_on > 1 ? "s" : ""} (Edit neurons tab).</p>` : ""}
      <div class="compare"><div><h3>Normal ${MT().mn}</h3>${thoughtBlock(r.baseline_thinking)}${esc(r.baseline)}</div><div class="steered"><h3>Steered ${MT().mn}</h3>${thoughtBlock(r.steered_thinking)}${esc(r.steered)}</div></div></div>`);
  } catch (e) { alert(e.message); }
  b.disabled = false; b.textContent = "Generate normal vs steered ▶";
}
renderSteer();
