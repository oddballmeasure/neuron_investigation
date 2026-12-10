"""FastAPI server for the Neuron Explorer (Gemma 4, Inkling-2-Mini or Qwen3.5).  Run:  python app/server.py

Only one model fits on the GPU at a time, but every browser tab can use its own: requests carry
X-Model, and the server swaps models on demand (parking Gemma/Qwen in CPU RAM for fast swaps).
"""

from __future__ import annotations

import contextvars
import gc
import os
import sys
import threading
from pathlib import Path

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).parent))
import device as hw  # noqa: E402
from corpus import CORPUS  # noqa: E402
from editing import FactEditor  # noqa: E402
from lab import DATA, ROOT  # noqa: E402

STATIC = Path(__file__).parent / "static"
LAST_MODEL = DATA / "last_model.txt"
MODELS = {
    "gemma": {"display": "Gemma 4 12B", "maker": "Google DeepMind", "dir": ROOT / "models" / "gemma-4-12B-it",
              "blurb": "dense transformer · 48 layers · 15,360 neurons per layer", "atlas_wiki": None},
    "inkling": {"display": "Inkling-2-Mini", "maker": "Thinking Machines Lab", "dir": ROOT / "models" / "Inkling-2-Mini",
                "blurb": "looped mixture-of-experts · 24 layers run as 48 · 147,456 neurons per layer",
                "atlas_wiki": 400},  # slower per token, so a smaller atlas corpus
    "qwen": {"display": "Qwen3.5 9B", "maker": "Alibaba Qwen", "dir": ROOT / "models" / "Qwen3.5-9B",
             "blurb": "dense hybrid linear-attention transformer · 32 layers · 12,288 neurons per layer", "atlas_wiki": None},
}


def available(k):
    """Downloaded completely = every shard named in the checkpoint index is there."""
    d = MODELS[k]["dir"]
    idx = d / "model.safetensors.index.json"
    if not idx.exists():
        return (d / "model.safetensors").exists()
    import json
    shards = set(json.loads(idx.read_text())["weight_map"].values())
    return all((d / f).exists() for f in shards)

app = FastAPI(title="Neuron Explorer")

# ---------------------------------------------------------------- several models, one GPU
# Every browser tab says which model it wants (header X-Model). Loaded models live in `labs`:
# the active one is on the GPU, a dense one that was swapped out is "parked" in CPU RAM (moving
# 8 GB back takes ~2 s instead of ~40 s from disk). Requests for the active model run as usual;
# a request for another model waits until the GPU is idle, swaps, then runs.
labs: dict[str, object] = {}
gpu = {"active": None, "users": 0, "busy": None}  # busy = model being moved onto the GPU right now
cond = threading.Condition()
state = {"loading": None, "error": None, "log": []}
atlas_job = {"running": False, "key": None, "done": 0, "total": 0, "error": None}
edit_job = {"running": False, "key": None, "result": None, "error": None}
REQ: contextvars.ContextVar[dict | None] = contextvars.ContextVar("req", default=None)
pending_loads: set[str] = set()
PARK_RESERVE_GB = 4.0  # only park a model in RAM if this much RAM stays free afterwards


def disp(k):
    return MODELS[k]["display"]


@app.middleware("http")
async def model_of_request(request: Request, call_next):
    k = request.headers.get("x-model") or request.query_params.get("model")
    ctx = {"key": k if k in MODELS else None, "held": None}
    REQ.set(ctx)
    try:
        return await call_next(request)
    finally:
        if ctx["held"]:
            release()


def busy_job():
    if atlas_job["running"]:
        return atlas_job["key"], "building its neuron atlas"
    if edit_job["running"]:
        return edit_job["key"], "rewriting a fact"
    return None


def acquire(key, patient=False):
    """Wait until `key` is the model on the GPU (swapping if needed) and register as a user of it.
    Requests fail fast while a disk load or another model's long job is running; `patient`
    (background loads) waits for those instead."""
    while True:
        with cond:
            while True:
                if gpu["busy"] is None and gpu["active"] == key and key in labs:
                    gpu["users"] += 1
                    return labs[key]
                job = busy_job()
                if not patient:
                    if state["loading"]:
                        raise HTTPException(503, f"Loading {disp(state['loading'])} onto the GPU… give it a minute")
                    if job and job[0] != key:
                        raise HTTPException(409, f"{disp(job[0])} is {job[1]} (another tab); "
                                                 f"{disp(key)} gets the GPU as soon as that's done")
                elif job and job[0] != key or state["loading"]:
                    cond.wait(1.0)
                    continue
                if gpu["busy"] is None and gpu["users"] == 0:
                    gpu["busy"] = key
                    break
                cond.wait(1.0)
        try:
            _activate(key)
        finally:
            with cond:
                gpu["busy"] = None
                cond.notify_all()


def hold():
    """An extra user slot on the (already active) model, for a background job."""
    with cond:
        gpu["users"] += 1


def release():
    with cond:
        gpu["users"] -= 1
        cond.notify_all()


def get_lab():
    """The lab of the model this request's tab uses, on the GPU and held until the request ends."""
    ctx = REQ.get()
    if ctx is not None and ctx["held"]:
        return labs[ctx["held"]]
    key = (ctx and ctx["key"]) or gpu["active"] or state["loading"]
    if key is None:
        raise HTTPException(503, state["error"] or "Model is still loading, give it a minute...")
    if not available(key):
        raise HTTPException(400, f"{disp(key)} is not downloaded")
    L = acquire(key)
    if ctx is not None:
        ctx["held"] = key
    else:  # not inside a request (never happens today): don't keep the slot
        release()
    return L


class AnalyzeReq(BaseModel):
    text: str = ""
    chat: bool = False
    ids: list[int] | None = None  # exact token ids (e.g. a chat transcript with its thinking)


class ThoughtMapReq(BaseModel):
    ids: list[int]
    n_prompt: int = 0
    layer_min: int = 0
    clip: float | None = None   # cap on activation / atlas peak (None = no cap)
    pushes_from: int = 0        # first layer that gets "pushes towards" labels
    edits: list[dict] | None = None  # [{layer, idx, op, value}] applied while mapping


class ChatMsg(BaseModel):
    role: str
    content: str


class GenReq(BaseModel):
    prompt: str = ""
    max_new_tokens: int = 200
    messages: list[ChatMsg] | None = None  # whole conversation (multi-turn)
    thinking: bool = False                 # let the model reason first
    trace: bool = False                    # return every token, its section and alternatives


class AblateReq(BaseModel):
    scale: float = 0.0
    pos: int | None = None


class AtlasReq(BaseModel):
    extra: list[str] = []


class ModelReq(BaseModel):
    key: str


@app.get("/api/status")
def status():
    """Status from the point of view of the asking tab's model (?model= / X-Model)."""
    ctx = REQ.get()
    key = (ctx and ctx["key"]) or gpu["active"] or state["loading"] or next(iter(labs), None)
    L = labs.get(key)
    job = busy_job()
    return {"ready": L is not None, "error": state["error"], "loading": state["loading"],
            "log": state["log"][-6:], "atlas_job": atlas_job, "edit_running": edit_job["running"],
            "busy": {"key": job[0], "what": job[1]} if job else None,
            "info": L.info() if L else None, "model": key, "active": gpu["active"], "gpu_users": gpu["users"],
            "parked": [k for k in labs if k != gpu["active"]],
            "models": [{"key": k, "display": m["display"], "maker": m["maker"], "blurb": m["blurb"],
                        "available": available(k)} for k, m in MODELS.items()]}


@app.post("/api/model")
def switch_model(r: ModelReq):
    """Make sure a model is loaded (on the GPU or parked in RAM). Doesn't touch other tabs' models
    beyond what the GPU needs: the next request of a tab using another model swaps back."""
    if r.key not in MODELS:
        raise HTTPException(404, "unknown model")
    if not available(r.key):
        raise HTTPException(400, f"{disp(r.key)} is not downloaded/packed yet")
    if r.key in labs or r.key in pending_loads:
        return {"ok": True}
    state["error"] = None
    pending_loads.add(r.key)  # queued: loads as soon as the GPU is free (after a running load/job)

    def run():
        try:
            acquire(r.key, patient=True)
            release()
        except Exception as e:  # noqa: BLE001
            print("load failed:", e, flush=True)
        finally:
            pending_loads.discard(r.key)
    threading.Thread(target=run, daemon=True).start()
    return {"ok": True}


@app.post("/api/analyze")
def analyze(r: AnalyzeReq):
    if not r.text.strip() and not r.ids:
        raise HTTPException(400, "empty prompt")
    return get_lab().analyze(r.text, r.chat, ids=r.ids)


@app.post("/api/thoughtmap")
def thoughtmap(r: ThoughtMapReq):
    if len(r.ids) < 2:
        raise HTTPException(400, "empty transcript")
    L = get_lab()
    for e in r.edits or []:
        if not (0 <= int(e.get("layer", -1)) < L.n_layers and 0 <= int(e.get("idx", -1)) < L.d_mlp) \
                or e.get("op", "set") not in ("set", "scale", "add"):
            raise HTTPException(400, f"bad edit {e}")
    return L.thought_map(r.ids, r.n_prompt, r.layer_min, clip=r.clip, pushes_from=r.pushes_from, edits=r.edits)


@app.get("/api/neuron/{layer}/{idx}")
def neuron(layer: int, idx: int):
    L = get_lab()
    if not (0 <= layer < L.n_layers and 0 <= idx < L.d_mlp):
        raise HTTPException(404, "no such neuron")
    return L.neuron(layer, idx)


@app.post("/api/neuron/{layer}/{idx}/ablate")
def ablate(layer: int, idx: int, r: AblateReq):
    try:
        return get_lab().ablate(layer, idx, r.scale, r.pos)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@app.post("/api/neuron/{layer}/{idx}/explain")
def explain(layer: int, idx: int):
    return {"text": get_lab().explain(layer, idx)}


@app.get("/api/layer/{layer}")
def layer(layer: int):
    return get_lab().layer_overview(layer)


@app.post("/api/generate")
def generate(r: GenReq):
    L = get_lab()
    if r.messages or r.thinking or r.trace:
        msgs = [m.model_dump() for m in r.messages] if r.messages else [{"role": "user", "content": r.prompt}]
        out = L.chat(msgs, r.thinking, min(r.max_new_tokens, 4096))
        return {"text": out["answer"], **out, "thinking_ok": L.thinking_ok}
    return {"text": L.generate(r.prompt, min(r.max_new_tokens, 1024))}


class SteerItem(BaseModel):
    layer: int
    idx: int
    op: str = "set"  # "set" | "scale" | "add"
    value: float


class SteerReq(BaseModel):
    prompt: str
    items: list[SteerItem]
    max_new_tokens: int = 120
    chat: bool = True
    baseline: bool = True
    thinking: bool = False
    trace: bool = False


class PassEdit(BaseModel):
    layer: int
    idx: int
    op: str = "scale"
    value: float = 0.0
    from_: int = Field(0, alias="from")   # first edited pass (0-based)
    to: int | None = None                 # last edited pass (inclusive); None = to the end
    prompt: bool = False                  # also while the prompt is read

    def as_dict(self):
        return {"layer": self.layer, "idx": self.idx, "op": self.op, "value": self.value,
                "from": self.from_, "to": self.to, "prompt": self.prompt}


class PassReq(BaseModel):
    ids: list[int]
    n_prompt: int
    edits: list[PassEdit] = []
    p: int = 0                      # detail: which pass
    k: int = 6                      # detail: neurons per list per layer
    max_new_tokens: int = 1024      # rerun
    alts: list | None = None        # rerun: the original alternatives (kept for unedited passes)


def _pass_lab(r: PassReq):
    if len(r.ids) < 2 or not (1 <= r.n_prompt < len(r.ids) + 1):
        raise HTTPException(400, "need a transcript with a reply")
    L = get_lab()
    for e in r.edits:
        if not (0 <= e.layer < L.n_layers and 0 <= e.idx < L.d_mlp) or e.op not in ("set", "scale", "add") \
                or e.from_ < 0 or (e.to is not None and e.to < e.from_):
            raise HTTPException(400, f"bad edit {e.as_dict()}")
    return L, [e.as_dict() for e in r.edits]


@app.post("/api/passes/overview")
def passes_overview(r: PassReq):
    L, edits = _pass_lab(r)
    try:
        return L.pass_overview(r.ids, r.n_prompt, edits)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@app.post("/api/passes/detail")
def passes_detail(r: PassReq):
    L, edits = _pass_lab(r)
    try:
        return L.pass_detail(r.ids, r.n_prompt, r.p, edits, max(1, min(r.k, 16)))
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@app.post("/api/passes/rerun")
def passes_rerun(r: PassReq):
    L, edits = _pass_lab(r)
    try:
        return L.pass_rerun(r.ids, r.n_prompt, edits, min(r.max_new_tokens, 4096), r.alts)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


class ConceptReq(BaseModel):
    text: str
    n: int = 20
    layer_min: int = 0
    layer_max: int | None = None


@app.post("/api/steer")
def steer(r: SteerReq):
    L = get_lab()
    for it in r.items:
        if not (0 <= it.layer < L.n_layers and 0 <= it.idx < L.d_mlp) or it.op not in ("set", "scale", "add"):
            raise HTTPException(400, f"bad edit {it}")
    return L.steer(r.prompt, [i.model_dump() for i in r.items], min(r.max_new_tokens, 2048), r.chat, r.baseline,
                   r.thinking, r.trace)


@app.post("/api/concept")
def concept(r: ConceptReq):
    if not r.text.strip():
        raise HTTPException(400, "empty concept")
    return get_lab().concept_neurons(r.text, max(1, min(r.n, 200)), r.layer_min, r.layer_max)


# ---------------------------------------------------------------- permanent neuron edits
class NeuronEditReq(BaseModel):
    name: str
    kind: str = "custom"  # silence | weaken | amplify | invert | clamp | nudge | concept-boost | concept-silence | custom
    note: str = ""
    items: list[SteerItem]


class NeuronEditPatch(BaseModel):
    enabled: bool | None = None
    name: str | None = None


class CompareReq(BaseModel):
    prompt: str
    max_new_tokens: int = 120
    chat: bool = True
    thinking: bool = False


@app.get("/api/neuron_edits")
def list_neuron_edits():
    return get_lab().neuron_edits


@app.post("/api/neuron_edits")
def add_neuron_edit(r: NeuronEditReq):
    L = get_lab()
    if not r.items:
        raise HTTPException(400, "no neurons in this edit")
    if len(r.items) > 1000:
        raise HTTPException(400, "at most 1,000 neurons per edit")
    for it in r.items:
        if not (0 <= it.layer < L.n_layers and 0 <= it.idx < L.d_mlp) or it.op not in ("set", "scale", "add"):
            raise HTTPException(400, f"bad neuron edit {it}")
    L.add_neuron_edit(r.name, r.kind, [i.model_dump() for i in r.items], r.note)
    return L.neuron_edits


@app.patch("/api/neuron_edits/{gid}")
def patch_neuron_edit(gid: str, r: NeuronEditPatch):
    L = get_lab()
    L.update_neuron_edit(gid, enabled=r.enabled, name=r.name)
    return L.neuron_edits


@app.delete("/api/neuron_edits/{gid}")
def delete_neuron_edit(gid: str):
    L = get_lab()
    L.delete_neuron_edit(gid)
    return L.neuron_edits


@app.delete("/api/neuron_edits")
def delete_all_neuron_edits():
    L = get_lab()
    L.delete_neuron_edit(None)
    return []


@app.post("/api/neuron_edits/compare")
def compare_neuron_edits(r: CompareReq):
    if not r.prompt.strip():
        raise HTTPException(400, "empty prompt")
    return get_lab().compare_neuron_edits(r.prompt, min(r.max_new_tokens, 2048), r.chat, r.thinking)


class EditReq(BaseModel):
    subject: str
    prompt: str
    target: str
    layer: int | None = None
    question: str | None = None
    control: str | None = None
    steps: int | None = None


@app.post("/api/edits")
def make_edit(r: EditReq):
    """Starts a weight edit in the background (takes minutes); poll /api/edits/job."""
    L = get_lab()
    layer = L.default_edit_layer if r.layer is None else r.layer
    if layer not in L.editable_layers():
        raise HTTPException(400, f"layer {layer} can't be edited for {L.display}")
    if r.subject not in r.prompt:
        raise HTTPException(400, f"The subject \"{r.subject}\" must appear word-for-word in the prompt.")
    if edit_job["running"]:
        raise HTTPException(409, "an edit is already running")
    edit_job.update(running=True, key=L.key, result=None, error=None)
    L.editor.log = ["Starting…"]
    hold()  # the job keeps the GPU for this model until it's done

    def run():
        try:
            edit_job["result"] = L.editor.rewrite(
                r.subject, r.prompt, r.target, layer, r.question or None, r.control or None,
                steps=max(1, min(r.steps, 100)) if r.steps else None)
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            edit_job["error"] = str(e)
        finally:
            edit_job["running"] = False
            release()

    threading.Thread(target=run, daemon=True).start()
    return {"started": True}


@app.get("/api/edits/job")
def edit_job_status():
    L = labs.get(edit_job["key"])  # just reading progress: don't pull the model onto the GPU
    return {**edit_job, "log": L.editor.log if L and L.editor else []}


@app.get("/api/edits")
def list_edits():
    return get_lab().editor.list()


@app.delete("/api/edits/{edit_id}")
def revert_edit(edit_id: str):
    get_lab().editor.revert(edit_id)
    return get_lab().editor.list()


@app.delete("/api/edits")
def revert_all():
    get_lab().editor.revert(None)
    return []


@app.post("/api/probe_fact")
def probe_fact(r: EditReq):
    return get_lab().editor.probe(r.prompt, r.target if r.target.startswith(" ") else " " + r.target,
                                  r.question or None, r.control or None)


@app.post("/api/atlas/build")
def build_atlas(r: AtlasReq, L=None):
    L = L or get_lab()
    if atlas_job["running"]:
        raise HTTPException(409, "already building")
    wiki = DATA / "wiki.txt"
    snippets = CORPUS + [s for s in r.extra if s.strip()]
    if not wiki.exists():  # not in the repo: fetch it once (~1 MB from Hugging Face)
        import subprocess
        try:
            subprocess.run([sys.executable, str(Path(__file__).parent / "fetch_wiki.py")], check=True, timeout=300)
        except Exception as e:  # noqa: BLE001  (offline: build from the hand-written snippets only)
            print(f"couldn't fetch data/wiki.txt ({e!r}); the atlas uses the built-in snippets only", flush=True)
    if wiki.exists():
        paras = [s for s in wiki.read_text(encoding="utf-8").splitlines() if s.strip()]
        n = MODELS[L.key]["atlas_wiki"]
        snippets += paras[:n] if n else paras
    if L.atlas is not None:  # keep snippets the user added previously
        seen = set(snippets)
        snippets += [s for s in L.atlas["snippets"] if s not in seen]
    atlas_job.update(running=True, key=L.key, done=0, total=len(snippets), error=None)
    hold()

    def run():
        try:
            L.build_atlas(snippets, progress=lambda d, t: atlas_job.update(done=d, total=t))
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            atlas_job["error"] = repr(e)
        finally:
            atlas_job["running"] = False
            release()

    threading.Thread(target=run, daemon=True).start()
    return atlas_job


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")


def drop(key):
    """Free a model completely (GPU and RAM)."""
    old = labs.pop(key, None)
    if old is not None:
        with old.lock:  # wait for any request still using it
            old.editor = old.model = old.last = old.atlas = None
            if hasattr(old, "stores"):
                old.stores = None
            # the adapter also points at layers, norms, the unembedding…: clear every attribute,
            # otherwise a dropped (parked) model keeps ~half its RAM
            lock = old.lock
            old.__dict__.clear()
            old.lock = lock
    del old
    gc.collect()
    hw.empty_cache()
    print(f"{disp(key)} unloaded.", flush=True)


def can_park(L, incoming=None):
    """Parking is for the 4-bit dense models; Inkling is too big (and half of it is in RAM already).
    `incoming` = the parked model about to move to the GPU: the RAM it frees counts."""
    if L.key == "inkling":
        return False
    import psutil
    # Freed CPU memory stays with this process (the allocator reuses it for the next park), so
    # Windows' "available" undercounts our room. Budget = total RAM minus what *other* programs use.
    vm, ours = psutil.virtual_memory(), psutil.Process().memory_info().rss
    others = (vm.total - vm.available - ours) / 1e9
    fp = lambda X: X.model.get_memory_footprint() / 1e9  # noqa: E731
    parked_after = fp(L) + sum(fp(X) for k, X in labs.items() if X is not L and X is not incoming)
    budget = vm.total / 1e9 - others - PARK_RESERVE_GB - 3.0  # ~3 GB for the server itself
    ok = parked_after <= budget
    print(f"RAM: other programs {others:.1f} GB; parking {L.display} → {parked_after:.1f} GB parked, "
          f"budget {budget:.1f} GB → {'park' if ok else 'unload'}", flush=True)
    return ok


def park(L):
    """Move a model off the GPU into CPU RAM (~2 s for 8 GB). Bit-exact: tested on Qwen."""
    import time
    t = time.time()
    with L.lock:
        L.model.to("cpu")
        for m in getattr(L, "_orig_down", {}).values():  # original 4-bit layers kept for reverting edits
            m.to("cpu")
        L.junk = L.junk.cpu()
        if hasattr(L, "_w_cache"):
            L._w_cache.clear()
        if L.editor is not None:
            L.editor.banks = {}
        if L.last is not None:
            L.last["ids"] = L.last["ids"].cpu()
    gc.collect()
    hw.empty_cache()
    print(f"{L.display} parked in RAM ({time.time() - t:.1f} s).", flush=True)


def unpark(L):
    import time
    t = time.time()
    with L.lock:
        L.model.to(L.device)
        for m in getattr(L, "_orig_down", {}).values():
            m.to(L.device)
        L.junk = L.junk.to(L.device)
        L.unembed_w = L.model.get_output_embeddings().weight
        if L.last is not None:
            L.last["ids"] = L.last["ids"].to(L.device)
    hw.synchronize()
    print(f"{L.display} back on the GPU ({time.time() - t:.1f} s).", flush=True)


def _activate(key):
    """Put `key` on the GPU. Caller has exclusive use of the GPU (gpu['busy'] == key, no users)."""
    cur = gpu["active"]
    if cur == key and key in labs:
        return
    if cur in labs:
        if key not in labs and key == "inkling" or not can_park(labs[cur], labs.get(key)):
            drop(cur)
        else:
            park(labs[cur])
    gpu["active"] = None
    if key in labs:
        unpark(labs[key])
    else:
        if key == "inkling":  # Inkling also needs ~8 GB of RAM: free the parked models
            for k in list(labs):
                drop(k)
        load(key)
    gpu["active"] = key
    LAST_MODEL.parent.mkdir(parents=True, exist_ok=True)
    LAST_MODEL.write_text(key)
    if labs[key].atlas is None and not atlas_job["running"]:  # first launch: build the atlas automatically
        build_atlas(AtlasReq(), labs[key])


def load(key: str):
    """Load a model from disk onto the GPU (the GPU must be free)."""
    state.update(loading=key, error=None, log=[f"Loading {disp(key)}…"])
    try:
        if key == "gemma":
            from gemma import GemmaLab
            _lab = GemmaLab()
        elif key == "inkling":
            if hw.DEVICE != "cuda":
                raise RuntimeError("Inkling-2-Mini needs an NVIDIA GPU (its packed NVFP4/MXFP8 experts are "
                                   "unpacked with CUDA); use Gemma or Qwen on this machine")
            from inkling import InklingLab
            _lab = InklingLab(progress=state["log"].append)
        else:
            from qwen import QwenLab
            _lab = QwenLab()
        state["log"].append("re-applying saved weight edits…")
        _lab.editor = FactEditor(_lab)
        labs[key] = _lab
        print(f"{_lab.display} ready.", flush=True)
    except Exception as e:
        import traceback
        traceback.print_exc()
        state["error"] = f"{disp(key)} failed to load: {e!r}"
        gc.collect()
        hw.empty_cache()
        raise HTTPException(500, state["error"]) from e
    finally:
        state["loading"] = None


def load_first(key):
    try:
        acquire(key)
        release()
    except Exception as e:  # noqa: BLE001
        print("load failed:", e, flush=True)


if __name__ == "__main__":
    import psutil
    # unquantised (Mac / CPU), Gemma needs ~24 GB: start with the smaller Qwen on machines under 40 GB
    default = "gemma" if hw.QUANT_4BIT or psutil.virtual_memory().total / 1e9 >= 40 else "qwen"
    first = os.environ.get("NEURON_MODEL") or (LAST_MODEL.read_text().strip() if LAST_MODEL.exists() else default)
    print(f"Running on: {hw.DEVICE} ({hw.quant_text()})", flush=True)
    threading.Thread(target=load_first, args=(first if first in MODELS else default,), daemon=True).start()
    print("Open http://127.0.0.1:8000", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
