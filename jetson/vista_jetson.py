"""
VISTA on the Jetson: the deployed pipeline with the final models, on the test split.

    image -> density estimator (tier) -> captioner (tier prefilled) -> f_s (self check)
                                                                     -> f_p (peer check, + co-observer's caption)

Two modes (run from anywhere; paths are relative to the release root):

    python jetson/vista_jetson.py latency    # 5 warm-up + 50 timed reports: per-stage latency, memory, power
    python jetson/vista_jetson.py accuracy   # captions every test image (resumable), then end-to-end accuracy
                                             # (E1/E3/E5/E6, L1, L2, D_j) next to the A100 results

Results go to jetson/results_jetson/. Power, RAM and temperature are sampled from
tegrastats while the models run (and for 10 s idle beforehand, as the baseline).

Same models, prompt, decoding and pair construction as the A100 evaluation
(full_pipeline_test.py, caption_splits.py, caption_stage2.py, coobserver_experiment.py),
re-implemented here with only the light modules so the Jetson needs no training
dependencies.
"""
import argparse
import json
import os
import platform
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "code"))
import density_classifier as DC  # noqa: E402  (density estimator: model, preprocessing, tier prediction)
import vista_account as va  # noqa: E402       (tiers, account line, tier hint)
import transformers  # noqa: E402
from peft import PeftModel  # noqa: E402
from transformers import (AutoModelForSequenceClassification, AutoProcessor, AutoTokenizer,  # noqa: E402
                          Idefics3ForConditionalGeneration, LogitsProcessor, LogitsProcessorList)

DEVICE = "cuda"
MODEL_ID = "HuggingFaceTB/SmolVLM-256M-Instruct"
PROMPT = "Describe this image accurately for an edge-vision system."   # Stage 1 prompt
CAPTION_TOKENS = 72                                                     # Stage 1 budget (tier account)
# Speed settings (set from the command line; defaults = the A100 configuration)
CAP_EDGE = None          # captioner image longest edge (None = processor default, as trained)
DTYPE = torch.bfloat16   # captioner + estimator precision
GRAPH = False            # greedy decoding with a preallocated KV cache, one token step replayed as a CUDA graph
DECODER = None           # GraphDecoder instance when GRAPH is on
SETTINGS = {}
LAST = {}                # token counts of the last caption (image+prompt tokens, generated tokens)
SELF_MAX_LEN, PEER_MAX_LEN = 256, 384
SWAP_SEED = 42
ADAPTER = REPO / "models/smolvlm-uav-results-tier/adapter_final"
CLASSIFIER = REPO / "models/density_classifier"
F_S = REPO / "models/saved_cross_encoder_model2_mix/seed42"
F_P = REPO / "models/saved_cross_encoder_model3_l2_mix/seed42"
TEST_CSV = REPO / "dataset/splits_clean/AirCop_Text_Telemetry_test.csv"
TEST_BEFORE_CLEAN_CSV = REPO / "dataset/SceneSplit/AirCop_Text_Telemetry_test.csv"
A100_CAPTIONS = sorted((REPO / "dataset/deployed_captions").glob("shard*of*.csv"))
A100_PREDICTIONS = REPO / "results/results_caption_stage2/caption_stage2_test_predictions.csv"
OUT = REPO / "jetson/results_jetson"
REQUIRED = ["telemetry_text", "description_correct", "description_wrong", "next_drone_scene_description"]
TIER_PATTERN = re.compile(r"reports\s+([a-zA-Z]+)\s+density", re.IGNORECASE)


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def telemetry_tier(text) -> str:
    m = TIER_PATTERN.search(str(text))
    return m.group(1).lower() if m else "unknown"


def norm(paths: pd.Series) -> pd.Series:
    return paths.str.replace("\\", "/", regex=False)


# --------------------------------------------------------------------------
# Board monitor (tegrastats)
# --------------------------------------------------------------------------
class Tegrastats:
    """Samples tegrastats in the background: board power (VDD_IN), RAM, GPU load, temperatures."""
    PATTERNS = {"vdd_in_mw": r"VDD_IN (\d+)mW", "ram_used_mb": r"RAM (\d+)/\d+MB",
                "gpu_load_pct": r"GR3D_FREQ (\d+)%", "gpu_temp_c": r"gpu@([\d.]+)C", "cpu_temp_c": r"cpu@([\d.]+)C"}

    def __init__(self, interval_ms=200):
        self.samples, self.mark = [], "idle"
        try:
            self.proc = subprocess.Popen(["tegrastats", "--interval", str(interval_ms)], stdout=subprocess.PIPE,
                                         stderr=subprocess.DEVNULL, text=True)
        except FileNotFoundError:
            self.proc = None
            log("tegrastats not found: power/RAM/temperature will not be recorded")
            return
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            s = {"t": time.perf_counter(), "phase": self.mark}
            for k, p in self.PATTERNS.items():
                m = re.search(p, line)
                s[k] = float(m.group(1)) if m else np.nan
            self.samples.append(s)

    def stop(self) -> pd.DataFrame:
        if self.proc:
            self.proc.terminate()
        return pd.DataFrame(self.samples)

    @staticmethod
    def summary(df: pd.DataFrame, phase: str) -> dict:
        d = df[df.phase == phase] if len(df) else df
        if not len(d):
            return {}
        return {f"{k}_mean": float(d[k].mean()) for k in Tegrastats.PATTERNS} | {
            "vdd_in_mw_max": float(d["vdd_in_mw"].max()), "ram_used_mb_max": float(d["ram_used_mb"].max()),
            "gpu_temp_c_max": float(d["gpu_temp_c"].max()), "n_samples": int(len(d))}


def oc_events() -> dict:
    """Over-current throttle event counters of the board (Orin: hwmon oc*_event_cnt)."""
    out = {}
    for f in Path("/sys/class/hwmon").glob("hwmon*/oc*_event_cnt"):
        try:
            out[f"{f.parent.name}/{f.name}"] = int(f.read_text().strip())
        except (OSError, ValueError):
            pass
    return out


def throttle_report(before: dict, after: dict) -> dict:
    delta = {k: after.get(k, 0) - v for k, v in before.items()}
    events = sum(delta.values())
    log(f"over-current events during the run: {events}" + ("  THROTTLED: timings not clean" if events else "  (clean)"))
    return {"oc_event_delta": delta, "throttled": bool(events)}


def platform_info() -> dict:
    def run(cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception as e:  # noqa: BLE001
            return f"unavailable ({e.__class__.__name__})"
    info = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__, "transformers": transformers.__version__,
            "python": platform.python_version(), "nvpmodel": run(["nvpmodel", "-q"])}
    try:
        info["l4t"] = Path("/etc/nv_tegra_release").read_text().splitlines()[0]
        info["model"] = Path("/proc/device-tree/model").read_text().strip("\x00\n")
    except OSError:
        pass
    return info


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
def gpu_mb():
    torch.cuda.synchronize()
    return torch.cuda.memory_allocated() / 1024 ** 2


def load_models(verifier_dtype):
    weights = {}
    m0 = gpu_mb()
    classifier, clf_processor = DC.load(str(CLASSIFIER), DEVICE)
    classifier = classifier.to(DTYPE)
    weights["density_estimator"] = gpu_mb() - m0

    m0 = gpu_mb()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    captioner = Idefics3ForConditionalGeneration.from_pretrained(MODEL_ID, dtype=DTYPE,
                                                                 _attn_implementation="sdpa").to(DEVICE)
    captioner = PeftModel.from_pretrained(captioner, str(ADAPTER)).merge_and_unload().eval()
    global DECODER
    if GRAPH:
        DECODER = GraphDecoder(captioner)
    weights["captioner"] = gpu_mb() - m0

    verifiers = {}
    for name, path in [("f_s", F_S), ("f_p", F_P)]:
        m0 = gpu_mb()
        model = AutoModelForSequenceClassification.from_pretrained(str(path), dtype=verifier_dtype).to(DEVICE).eval()
        verifiers[name] = (model, AutoTokenizer.from_pretrained(str(path)))
        weights[name] = gpu_mb() - m0
    weights["total"] = sum(weights.values())
    return (classifier, clf_processor), (captioner, processor), verifiers, weights


def _layer_kv(cache, i):
    """(keys, values) of layer i from a transformers cache object (4.5x layouts)."""
    if hasattr(cache, "layers"):
        return cache.layers[i].keys, cache.layers[i].values
    if hasattr(cache, "key_cache"):
        return cache.key_cache[i], cache.value_cache[i]
    return cache[i][0], cache[i][1]


class GraphDecoder:
    """Greedy decoding of the captioner's language model (Llama) without transformers' per-token overhead.

    The image + prompt prefill runs through the unmodified model. Its KV cache is copied into fixed buffers,
    and the one-token decode step (same modules and weights: norms, projections, RoPE, SDPA, MLP, lm_head,
    argmax) is captured once as a CUDA graph and replayed for every token. Greedy, like the deployed captioner.
    """

    def __init__(self, captioner, max_len=1280):
        gc = captioner.generation_config
        assert not gc.do_sample and (gc.repetition_penalty or 1.0) == 1.0 and (gc.num_beams or 1) == 1, \
            "GraphDecoder only reproduces greedy decoding"
        from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
        self.rope = apply_rotary_pos_emb
        self.tm, self.lm_head = captioner.model.text_model, captioner.lm_head
        tc = captioner.config.text_config
        self.nh, self.nkv = tc.num_attention_heads, tc.num_key_value_heads
        self.hd = getattr(tc, "head_dim", None) or tc.hidden_size // self.nh
        w = self.tm.embed_tokens.weight
        self.max_len = max_len
        self.K = [torch.zeros(1, self.nkv, max_len, self.hd, device=w.device, dtype=w.dtype) for _ in self.tm.layers]
        self.V = [torch.zeros_like(k) for k in self.K]
        self.tok = torch.zeros(1, 1, dtype=torch.long, device=w.device)
        self.pos = torch.zeros(1, dtype=torch.long, device=w.device)
        self.arange = torch.arange(max_len, device=w.device)
        self.use_graph = w.device.type == "cuda"
        self.graph, self.next = None, None
        eos = gc.eos_token_id
        self.eos = set(eos if isinstance(eos, (list, tuple)) else [eos])

    def _step(self):
        """One token at position self.pos; writes its K/V into the buffers; returns the argmax next token."""
        h = self.tm.embed_tokens(self.tok)
        cos, sin = self.tm.rotary_emb(h, self.pos.view(1, 1))
        mask = (self.arange <= self.pos).view(1, 1, 1, -1)          # attend to positions 0..pos only
        for i, layer in enumerate(self.tm.layers):
            a = layer.self_attn
            x = layer.input_layernorm(h)
            q = a.q_proj(x).view(1, 1, self.nh, self.hd).transpose(1, 2)
            k = a.k_proj(x).view(1, 1, self.nkv, self.hd).transpose(1, 2)
            v = a.v_proj(x).view(1, 1, self.nkv, self.hd).transpose(1, 2)
            q, k = self.rope(q, k, cos, sin)
            self.K[i].index_copy_(2, self.pos, k)
            self.V[i].index_copy_(2, self.pos, v)
            o = torch.nn.functional.scaled_dot_product_attention(q, self.K[i], self.V[i], attn_mask=mask,
                                                                 enable_gqa=True)
            h = h + a.o_proj(o.transpose(1, 2).reshape(1, 1, self.nh * self.hd))
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        return self.lm_head(self.tm.norm(h))[:, -1].argmax(-1)

    def _run(self):
        if not self.use_graph:
            return self._step()
        if self.graph is None:                                      # capture once (step is idempotent at a fixed pos)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    self._step()
            torch.cuda.current_stream().wait_stream(s)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.next = self._step()
        self.graph.replay()
        return self.next

    @torch.no_grad()
    def generate(self, captioner, inputs, budget, clock=None):
        """New token ids (1-D), or None if the prompt does not fit the buffers (caller falls back)."""
        L = inputs["input_ids"].shape[1]
        if L + budget > self.max_len:
            return None
        out = captioner(**inputs, use_cache=True)
        for i in range(len(self.tm.layers)):
            k, v = _layer_kv(out.past_key_values, i)
            self.K[i][:, :, :L].copy_(k)
            self.V[i][:, :, :L].copy_(v)
        nxt = out.logits[:, -1].argmax(-1)
        del out
        if clock is not None:
            clock.t = sync()
        toks = [nxt]
        self.pos.fill_(L)
        for _ in range(budget - 1):
            if int(nxt) in self.eos:
                break
            self.tok.copy_(nxt.view(1, 1))
            nxt = self._run().clone()
            toks.append(nxt)
            self.pos += 1
        return torch.cat(toks)


_MARK = "\x00PREFILL\x00"


def forced_prompt(processor, tier):
    """Chat prompt whose answer already starts with the tier line (as in training)."""
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]},
                {"role": "assistant", "content": [{"type": "text", "text": f"DENSITY: {tier}.\n{_MARK}"}]}]
    full = processor.apply_chat_template(messages, add_generation_prompt=False)
    return full[:full.index(_MARK)]


class FirstTokenClock(LogitsProcessor):
    """Timestamps the first decoding step (end of vision encoding + prompt prefill). Does not change scores."""
    def __init__(self):
        self.t = None

    def __call__(self, input_ids, scores):
        if self.t is None:
            self.t = sync()
        return scores


@torch.no_grad()
def caption(captioner, processor, image, tier):
    """Deployed caption: answer prefilled with the estimator's tier; budget reduced by its length."""
    t0 = sync()
    plain = processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}], add_generation_prompt=True)
    prompt = forced_prompt(processor, tier)
    n = lambda s: len(processor.tokenizer(s, add_special_tokens=False)["input_ids"])  # noqa: E731
    budget = CAPTION_TOKENS - (n(prompt) - n(plain))
    kw = {"size": {"longest_edge": CAP_EDGE}} if CAP_EDGE else {}
    inputs = processor(text=prompt, images=[[image]], return_tensors="pt", **kw).to(DEVICE)
    inputs["pixel_values"] = inputs["pixel_values"].to(DTYPE)
    t1, clock = sync(), FirstTokenClock()
    L = inputs["input_ids"].shape[1]
    new_ids = DECODER.generate(captioner, inputs, budget, clock) if DECODER is not None else None
    if new_ids is None:
        new_ids = captioner.generate(**inputs, max_new_tokens=budget, logits_processor=LogitsProcessorList([clock]))[0][L:]
    t2 = sync()
    new = int(new_ids.shape[0])
    LAST.update(prompt_tokens=int(inputs["input_ids"].shape[1]), new_tokens=new,
                tiles=int(inputs["pixel_values"].shape[1]),
                cap_preprocess_ms=(t1 - t0) * 1e3,                       # CPU: chat template + image tiling
                cap_prefill_ms=((clock.t or t2) - t1) * 1e3,             # GPU: vision encoder + prompt prefill
                cap_decode_ms=(t2 - (clock.t or t2)) * 1e3,              # GPU: remaining new tokens
                cap_decode_ms_per_token=(t2 - (clock.t or t2)) * 1e3 / max(new - 1, 1))
    raw = f"DENSITY: {tier}.\n" + processor.decode(new_ids, skip_special_tokens=True).strip()
    return raw, va.split_account(raw)[1]          # (raw caption, description without the tier line)


@torch.no_grad()
def match_prob(verifier, text_a, text_b, max_len, batch=32):
    model, tok = verifier
    text_a, text_b, probs = list(text_a), list(text_b), []
    for i in range(0, len(text_a), batch):
        enc = tok(text_a[i:i + batch], text_b[i:i + batch], truncation=True, max_length=max_len,
                  padding=True, return_tensors="pt").to(DEVICE)
        probs.append(torch.softmax(model(**enc).logits.float(), dim=1)[:, 1].cpu().numpy())
    return np.concatenate(probs)


def peer_text_b(telemetry, neighbour_description):
    return f"Telemetry: {telemetry} | Next UAV State: {neighbour_description}"


# --------------------------------------------------------------------------
# Test data (same construction as the A100 evaluation)
# --------------------------------------------------------------------------
def load_test():
    """Stage-2 test rows (344), with C5 swap / C6 donor (same seeded draw), co-observer image."""
    df = pd.read_csv(TEST_CSV).dropna(subset=REQUIRED).reset_index(drop=True)
    df["telemetry_text_wrong"] = df["telemetry_text_wrong"].fillna("")
    rng = np.random.default_rng(SWAP_SEED)
    groups, scenes = df["group"].values, df["scene_key"].values
    tiers = df["telemetry_text"].map(telemetry_tier).values
    donor = []
    for g, s, t in zip(groups, scenes, tiers):
        pool = np.flatnonzero((groups == g) & (scenes != s) & (tiers != t))
        donor.append(int(rng.choice(pool)) if len(pool) else -1)
    df["donor"] = donor
    df["image_path"] = norm(df["image_path"])
    df["neighbour_path"] = df["image_path"].map(neighbour_map())
    return df


def neighbour_map():
    """Lowest-numbered other UAV of the same scene, undegraded image first."""
    full = pd.read_csv(TEST_BEFORE_CLEAN_CSV)
    full["image_path"] = norm(full["image_path"])
    full["uav"] = full["image_path"].str.extract(r"UAV(\d+)(?!.*UAV\d)", flags=re.I)[0].astype(int)
    full["degraded"] = full["image_path"].str.contains(r"-(?:loss|noise)\.", case=False)
    full = full.sort_values(["scene_key", "uav", "degraded", "image_path"])
    out = {}
    for _, scene in full.groupby("scene_key", sort=False):
        for path, uav in zip(scene["image_path"], scene["uav"]):
            others = scene[scene["uav"] != uav]
            out[path] = others["image_path"].iloc[0] if len(others) else ""
    return out


def all_groups():
    full = pd.read_csv(TEST_BEFORE_CLEAN_CSV)
    return dict(zip(norm(full["image_path"]), full["group"]))


def a100_captions():
    caps = pd.concat([pd.read_csv(p) for p in A100_CAPTIONS])
    caps["image_path"] = norm(caps["image_path"])
    caps["description"] = caps["description"].fillna("")
    return caps.set_index("image_path")


def build_pairs(df, caps):
    """E1 / E3 / E5 / E6 pairs from captions indexed by image_path (description, classifier_tier)."""
    def own(paths):
        return [va.with_tier_hint(caps.at[p, "description"], caps.at[p, "classifier_tier"]) for p in paths]
    neigh = [caps.at[p, "description"] for p in df["neighbour_path"]]
    rows = []

    def add(cond, sub, own_text, telemetry, label, nb):
        for i, (r, a, t, n) in enumerate(zip(sub.itertuples(), own_text, telemetry, nb)):
            rows.append({"image_path": r.image_path, "group": r.group, "condition": cond, "label": label,
                         "own_text": a, "telemetry": t, "peer_b": peer_text_b(t, n),
                         "supra": telemetry_tier(t) != telemetry_tier(r.telemetry_text)})
    add("E1", df, own(df.image_path), df.telemetry_text, 1, neigh)
    m = (df.telemetry_text_wrong != "").values
    add("E3", df[m], own(df.image_path[m]), df.telemetry_text_wrong[m], 0, np.array(neigh, dtype=object)[m])
    d = df[df.donor >= 0]
    donor_rows = df.loc[d.donor.values]
    nb = np.array(neigh, dtype=object)[(df.donor >= 0).values]
    add("E5", d, own(d.image_path), donor_rows.telemetry_text.values, 0, nb)
    add("E6", d, own(donor_rows.image_path), donor_rows.telemetry_text.values, 0, nb)
    return pd.DataFrame(rows)


def rates(p: pd.DataFrame, fs="f_s", fp="f_p") -> dict:
    """Per-condition rates (E1: accepted; others: caught), L1 accuracy, L2 caught, for f_s, f_p and D_j."""
    out = {}
    p = p.assign(D_j=p[fs] * p[fp])
    for check in [fs, fp, "D_j"]:
        correct = p[check] == p["label"]
        r = {c: float(correct[p.condition == c].mean()) for c in ["E1", "E3", "E5", "E6"]}
        supra = (p.condition == "E3") & p.supra
        r["E3_supra"] = float(correct[supra].mean())
        r["E3_supra_n"] = int(supra.sum())
        l1 = (p.condition.isin(["E1", "E5"])) | supra
        r["L1_accuracy"] = float(correct[l1].mean())
        r["L2_caught"] = r["E6"]
        out["D_j" if check == "D_j" else {fs: "f_s", fp: "f_p"}[check]] = r
    return out


# --------------------------------------------------------------------------
# Modes
# --------------------------------------------------------------------------
def run_latency(args):
    OUT.mkdir(parents=True, exist_ok=True)
    mon = Tegrastats()
    log("idle baseline (10 s)")
    time.sleep(10)
    mon.mark = "load"
    clf, cap, verifiers, weights = load_models(args.verifier_dtype)
    log(f"models loaded: {weights}")
    df, a100 = load_test(), a100_captions()
    rows = df.sample(n=args.n + args.warmup, random_state=0)

    def one(r):
        t0 = sync()
        image = Image.open(REPO / r.image_path).convert("RGB")
        tier = DC.predict_tier(*clf, image, r.group)
        t1 = sync()
        _, description = caption(*cap, image, tier)
        t2 = sync()
        own = va.with_tier_hint(description, tier)
        match_prob(verifiers["f_s"], [own], [r.telemetry_text], SELF_MAX_LEN)
        t3 = sync()
        # the co-observer's caption is received over the link, not computed here
        match_prob(verifiers["f_p"], [own], [peer_text_b(r.telemetry_text, a100.at[r.neighbour_path, "description"])],
                   PEER_MAX_LEN)
        t4 = sync()
        return {"image_path": r.image_path, **LAST, "estimator_ms": (t1 - t0) * 1e3, "captioner_ms": (t2 - t1) * 1e3,
                "f_s_ms": (t3 - t2) * 1e3, "f_p_ms": (t4 - t3) * 1e3,
                "self_only_ms": (t3 - t0) * 1e3, "peer_corroborated_ms": (t4 - t0) * 1e3}

    mon.mark = "warmup"
    for r in rows.head(args.warmup).itertuples():
        one(r)
    torch.cuda.reset_peak_memory_stats()
    mon.mark = "run"
    oc0 = oc_events()
    lat = []
    for i, r in enumerate(rows.iloc[args.warmup:].itertuples(), 1):
        lat.append(one(r))
        log(f"{i}/{args.n}  {lat[-1]['peer_corroborated_ms'] / 1000:.2f} s")
    peak = torch.cuda.max_memory_allocated() / 1024 ** 2
    throttle = throttle_report(oc0, oc_events())
    mon.mark = "done"
    time.sleep(1)
    tele = mon.stop()
    lat = pd.DataFrame(lat)
    lat.to_csv(OUT / "latency_raw.csv", index=False)
    tele.to_csv(OUT / "tegrastats_latency.csv", index=False)

    idle, run = Tegrastats.summary(tele, "idle"), Tegrastats.summary(tele, "run")
    stats = {c: {"mean": float(lat[c].mean()), "p50": float(lat[c].median()), "p95": float(np.percentile(lat[c], 95))}
             for c in lat.columns if c.endswith("_ms")}
    stats["captioner_ms_per_new_token"] = float((lat["captioner_ms"] / lat["new_tokens"].clip(lower=1)).mean())
    stats["mean_tiles"], stats["mean_prompt_tokens"] = float(lat["tiles"].mean()), float(lat["prompt_tokens"].mean())
    stats["mean_new_tokens"] = float(lat["new_tokens"].mean())
    stats["cap_decode_ms_per_token"] = float(lat["cap_decode_ms_per_token"].mean())
    res = {"platform": platform_info(), "n_timed": args.n, "n_warmup": args.warmup, "verifier_dtype": str(args.verifier_dtype),
           "settings": SETTINGS, "latency_ms": stats, "weights_gpu_mb": weights, "peak_gpu_allocated_mb": peak,
           "power_idle": idle, "power_run": run, "throttle": throttle}
    if not np.isnan(run.get("vdd_in_mw_mean", np.nan)):
        for k in ["self_only_ms", "peer_corroborated_ms"]:
            res[f"energy_per_report_J_{k[:-3]}"] = run["vdd_in_mw_mean"] / 1000 * stats[k]["mean"] / 1000
    (OUT / "latency_results.json").write_text(json.dumps(res, indent=2))
    log("summary:\n" + json.dumps({k: res[k] for k in res if k != "platform"}, indent=2))


def run_accuracy(args):
    OUT.mkdir(parents=True, exist_ok=True)
    df, groups, a100 = load_test(), all_groups(), a100_captions()
    needed = sorted(set(df.image_path) | set(df.neighbour_path) - {""})
    cache = OUT / "captions_jetson.csv"
    done = pd.read_csv(cache) if cache.exists() else pd.DataFrame(columns=["image_path"])
    todo = [p for p in needed if p not in set(done.image_path)]
    log(f"{len(needed)} images needed, {len(todo)} still to caption")

    mon = Tegrastats()
    mon.mark = "run"
    clf, cap, verifiers, weights = load_models(args.verifier_dtype)
    oc0 = oc_events()
    for i, path in enumerate(todo, 1):
        t0 = sync()
        image = Image.open(REPO / path).convert("RGB")
        tier = DC.predict_tier(*clf, image, groups[path])
        t1 = sync()
        raw, description = caption(*cap, image, tier)
        t2 = sync()
        pd.DataFrame([{"image_path": path, "group": groups[path], "classifier_tier": tier, "raw_caption": raw,
                       "description": description, "estimator_ms": (t1 - t0) * 1e3, "captioner_ms": (t2 - t1) * 1e3}]
                     ).to_csv(cache, mode="a", header=not cache.exists(), index=False)
        log(f"{i}/{len(todo)}  {path}  tier={tier}  {(t2 - t0):.1f} s")
    throttle = throttle_report(oc0, oc_events())
    mon.mark = "done"
    tele = mon.stop()
    if len(tele):
        tele.to_csv(OUT / "tegrastats_accuracy.csv", mode="a", header=not (OUT / "tegrastats_accuracy.csv").exists(),
                    index=False)

    caps = pd.read_csv(cache).drop_duplicates("image_path", keep="last")
    caps["description"] = caps["description"].fillna("")
    caps = caps.set_index("image_path")
    pairs = build_pairs(df, caps)
    for name, max_len, col in [("f_s", SELF_MAX_LEN, "telemetry"), ("f_p", PEER_MAX_LEN, "peer_b")]:
        pairs[f"{name}_prob"] = match_prob(verifiers[name], pairs.own_text, pairs[col], max_len)
        pairs[name] = (pairs[f"{name}_prob"] >= 0.5).astype(int)
    pairs.drop(columns=["own_text", "telemetry", "peer_b"]).to_csv(OUT / "predictions_jetson.csv", index=False)

    # A100 reference: the same pairs scored on the A100 (seed 42)
    a = pd.read_csv(A100_PREDICTIONS)
    a = a[a.test_set == "caption"].copy()
    a["image_path"] = norm(a["image_path"])
    a["condition"] = a["condition"].str.replace("C", "E")
    a = a.merge(pairs[["image_path", "condition", "supra"]], on=["image_path", "condition"], how="inner")
    a = a.rename(columns={"model2_mix": "f_s", "model3_l2_mix": "f_p"})
    merged = pairs.merge(a[["image_path", "condition", "f_s", "f_p"]], on=["image_path", "condition"],
                         suffixes=("", "_a100"))

    on = caps.loc[needed]
    off = a100.loc[needed]
    fidelity = {
        "n_images": len(needed), "n_pairs": len(pairs), "n_pairs_matched_to_a100": len(merged),
        "tier_agreement_with_a100": float((on.classifier_tier.values == off.classifier_tier.values).mean()),
        "caption_identical_to_a100": float((on.description.values == off.description.values).mean()),
        "f_s_decision_agreement": float((merged.f_s == merged.f_s_a100).mean()),
        "f_p_decision_agreement": float((merged.f_p == merged.f_p_a100).mean()),
    }
    timing = {c: {"mean": float(caps[c].mean()), "p50": float(caps[c].median()), "p95": float(np.percentile(caps[c], 95))}
              for c in ["estimator_ms", "captioner_ms"] if c in caps}
    res = {"platform": platform_info(), "verifier_dtype": str(args.verifier_dtype), "settings": SETTINGS,
           "weights_gpu_mb": weights,
           "jetson": rates(pairs), "a100_seed42": rates(a), "fidelity": fidelity,
           "per_image_stage1_ms": timing, "power_run": Tegrastats.summary(tele, "run"), "throttle": throttle}
    (OUT / "accuracy_results.json").write_text(json.dumps(res, indent=2))
    log("summary:\n" + json.dumps({k: res[k] for k in ["jetson", "a100_seed42", "fidelity"]}, indent=2))


def run_decodercheck(args):
    """GPU check of the CUDA-graph decoder: each image captioned twice, with transformers' generate and with
    GraphDecoder, same inputs. Also compares both with the A100 captions."""
    global DECODER
    assert GRAPH, "run with --graph"
    OUT.mkdir(parents=True, exist_ok=True)
    clf, cap, _, _ = load_models(args.verifier_dtype)
    decoder = DECODER
    df, a100 = load_test(), a100_captions()
    rows = []
    for i, r in enumerate(df.sample(n=args.n, random_state=1).itertuples(), 1):
        image = Image.open(REPO / r.image_path).convert("RGB")
        tier = DC.predict_tier(*clf, image, r.group)
        DECODER = None
        t0 = sync()
        _, hf = caption(*cap, image, tier)
        t1 = sync()
        DECODER = decoder
        _, gr = caption(*cap, image, tier)
        t2 = sync()
        ref = a100.at[r.image_path, "description"]
        first = next((k for k, (u, v) in enumerate(zip(hf.split(), gr.split())) if u != v), None)
        rows.append({"image_path": r.image_path, "tier": tier, "graph_equals_hf": hf == gr,
                     "hf_equals_a100": hf == ref, "graph_equals_a100": gr == ref, "first_diff_word_graph_vs_hf": first,
                     "hf_s": t1 - t0, "graph_s": t2 - t1, "caption_hf": hf, "caption_graph": gr})
        log(f"{i}/{args.n}  graph==hf {hf == gr}  hf==A100 {hf == ref}  hf {t1 - t0:.1f}s graph {t2 - t1:.1f}s")
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "decodercheck.csv", index=False)
    summary = {"n": len(res), "settings": SETTINGS, "graph_identical_to_hf": float(res.graph_equals_hf.mean()),
               "hf_identical_to_a100": float(res.hf_equals_a100.mean()),
               "graph_identical_to_a100": float(res.graph_equals_a100.mean()),
               "mean_hf_s": float(res.hf_s.mean()), "mean_graph_s": float(res.graph_s.mean())}
    (OUT / "decodercheck.json").write_text(json.dumps(summary, indent=2))
    log("summary: " + json.dumps(summary, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["latency", "accuracy", "decodercheck"])
    ap.add_argument("--n", type=int, default=50, help="timed reports (latency mode)")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--verifier-dtype", choices=["float32", "bfloat16"], default="float32",
                    help="f_s / f_p precision (float32 = as evaluated on the A100)")
    ap.add_argument("--cap-tokens", type=int, default=72, help="caption budget in tokens (A100: 72)")
    ap.add_argument("--cap-edge", type=int, default=None, help="captioner image longest edge, e.g. 1024 or 512 "
                    "(default: processor default, as trained)")
    ap.add_argument("--fp16", action="store_true", help="captioner + estimator in float16 instead of bfloat16")
    ap.add_argument("--graph", action="store_true",
                    help="greedy decoding with a fixed KV cache, token step replayed as a CUDA graph")
    args = ap.parse_args()
    global CAPTION_TOKENS, CAP_EDGE, DTYPE, GRAPH, OUT, SETTINGS
    CAPTION_TOKENS, CAP_EDGE, GRAPH = args.cap_tokens, args.cap_edge, args.graph
    DTYPE = torch.float16 if args.fp16 else torch.bfloat16
    SETTINGS = {"cap_tokens": CAPTION_TOKENS, "cap_edge": CAP_EDGE, "dtype": str(DTYPE), "graph": GRAPH,
                "verifier_dtype": args.verifier_dtype}
    tag = "_".join(t for t in [f"tok{CAPTION_TOKENS}" if CAPTION_TOKENS != 72 else "",
                               f"edge{CAP_EDGE}" if CAP_EDGE else "", "fp16" if args.fp16 else "",
                               "graph" if GRAPH else "",
                               "vbf16" if args.verifier_dtype == "bfloat16" else ""] if t)
    if tag:                       # each setting gets its own folder; the A100 configuration stays in results_jetson/
        OUT = OUT / tag
    log(f"settings {SETTINGS} -> {OUT}")
    args.verifier_dtype = getattr(torch, args.verifier_dtype)
    assert torch.cuda.is_available(), "CUDA not available"
    {"latency": run_latency, "accuracy": run_accuracy, "decodercheck": run_decodercheck}[args.mode](args)


if __name__ == "__main__":
    main()
