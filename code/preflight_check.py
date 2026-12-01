"""
preflight_check.py

Run ONCE in a short GPU job (job_preflight.slurm) before the real runs.
It checks the GPU, packages, data and model cache, then runs a tiny
version of every GPU step the real scripts use, through the scripts' own
code. The real scripts hide some failures (a missing image becomes a
black image, a failed CLIP score is skipped), so this checks for them
explicitly.

On success it writes PREFLIGHT_PASSED.
"""
import os
import sys
import time
import traceback

RESULTS = []


def check(name):
    def run(fn):
        start = time.time()
        try:
            msg = fn() or ""
            RESULTS.append((name, True))
            print(f"[PASS] {name} ({time.time() - start:.0f}s) {msg}", flush=True)
        except Exception as e:  # report and continue with the next check
            RESULTS.append((name, False))
            print(f"[FAIL] {name}: {e!r}", flush=True)
            traceback.print_exc()
        return fn
    return run


@check("GPU supports bf16/tf32 (A100 or newer)")
def gpu():
    import torch
    assert torch.cuda.is_available(), "no CUDA GPU visible: did the job request --gpus=1?"
    major, minor = torch.cuda.get_device_capability(0)
    name = torch.cuda.get_device_name(0)
    assert major >= 8, (f"{name} is sm_{major}{minor}: no bf16/tf32. "
                        "Request an A100 with --constraint=a100")
    return f"{name}, torch {torch.__version__}, CUDA {torch.version.cuda}"


@check("Python packages")
def packages():
    import importlib
    versions = {}
    for mod in ["transformers", "peft", "datasets", "accelerate", "torchao",
                "sentencepiece", "qwen_vl_utils", "sklearn", "scipy", "pandas", "matplotlib"]:
        versions[mod] = getattr(importlib.import_module(mod), "__version__", "ok")
    from torchao.quantization import quantize_, int4_weight_only  # noqa: F401  (Stage 2 QoS)
    return str(versions)


@check("Split CSVs and all 2527 images (splits before cleaning: co-observers included)")
def data():
    import pandas as pd
    from PIL import Image
    paths, broken = [], []
    for split in ("train", "val", "test"):
        df = pd.read_csv(f"AirCop_Text_Telemetry_{split}_before_clean.csv")
        paths += df["image_path"].str.replace("\\", "/", regex=False).tolist()
    for p in paths:
        try:
            with Image.open(p) as im:
                im.verify()
        except Exception:
            broken.append(p)
    assert not broken, f"{len(broken)} images missing/unreadable, e.g. {broken[:3]}"
    assert len(paths) == 2527, f"expected 2527 images, found {len(paths)}"
    return f"{len(paths)} images OK"


@check("TrainingArguments with bf16 + tf32 + fused AdamW")
def training_args():
    import torch
    from transformers import TrainingArguments
    TrainingArguments(output_dir="./tmp_preflight", bf16=True, tf32=True,
                      optim="adamw_torch_fused", report_to="none")
    torch.backends.cuda.matmul.allow_tf32 = False


@check("Stage 1: SmolVLM bf16 + LoRA, one training step")
def stage1_train_step():
    import pandas as pd
    import torch
    from peft import LoraConfig, get_peft_model
    import SmolVLM_withDataSplit as S1
    model, processor = S1.load_base("bf16")
    model = get_peft_model(model, LoraConfig(
        r=S1.Config.LORA_R, lora_alpha=S1.Config.LORA_ALPHA,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        task_type="CAUSAL_LM", lora_dropout=0.05))
    df = pd.read_csv("AirCop_Text_Telemetry_train.csv").head(2)
    df["image_path"] = df["image_path"].str.replace("\\", "/", regex=False)
    batch = S1.SmolVLMServiceCollator(processor)(df.to_dict("records"))
    batch = {k: v.to(model.device) for k, v in batch.items()}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = model(**batch).loss
    loss.backward()
    S1.free(model)
    return f"loss={loss.item():.3f}"


@check("Stage 1: SmolVLM bf16 caption + CLIPScore")
def stage1_caption():
    import pandas as pd
    from PIL import Image
    import SmolVLM_withDataSplit as S1
    path = pd.read_csv("AirCop_Text_Telemetry_test.csv")["image_path"].iloc[0].replace("\\", "/")
    model, processor = S1.load_base("bf16")
    evaluator = S1.QualityEvaluator(device="cuda")
    caption = evaluator.generate(model, processor, path)
    assert caption, "empty caption"
    S1.free(model)
    import Smol_Baselines_Comparisions as B
    score = B.ClipScorer(device="cuda").score(Image.open(path).convert("RGB"), caption)
    assert score is not None, "CLIPScore failed"
    return f"caption='{caption[:60]}...' clip={score:.3f}"


@check("Stage 1 baselines: SmolVLM, Moondream2, Qwen2.5-VL caption one image")
def stage1_baselines():
    import pandas as pd
    from PIL import Image
    import Smol_Baselines_Comparisions as B
    path = pd.read_csv("AirCop_Text_Telemetry_test.csv")["image_path"].iloc[0].replace("\\", "/")
    image = Image.open(path).convert("RGB")
    out = []
    for cls in (B.SmolVLMBaseline, B.MoondreamBaseline, B.Qwen25VLBaseline):
        adapter = cls()
        adapter.load()
        caption = adapter.caption(image)
        assert caption, f"{cls.__name__}: empty caption"
        adapter.free()
        out.append(cls.__name__)
    return ", ".join(out)


@check("Stage 2: data, DeBERTa forward, int4 + torch.compile, SmolLM2")
def stage2():
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    import Model2Model3BaselinesComparisions as M
    assert M.AO_AVAILABLE, "torchao import failed in the Stage 2 script"
    test = M.load_split(M.Config.TEST_CSV)
    pairs = M.build_pairs(test, M.TEST_CONDITIONS, M.model3_text_b)
    assert set(pairs["condition"]) == {"C1", "C2", "C3", "C4", "C5"}
    train = M.load_split(M.Config.TRAIN_CSV)
    train_pairs = M.balance_positives(M.build_pairs(train, M.TRAIN_CONDITIONS, M.model2_text_b))
    assert set(train_pairs["condition"]) == {"C1", "C2", "C5"}
    swapped = set(train["telemetry_text_swapped"]) - {""}
    assert swapped <= set(train["telemetry_text"]), "swapped telemetry not from the train split"
    tok = AutoTokenizer.from_pretrained(M.Config.MODEL_NAME)
    enc = tok(pairs["text_a"].head(2).tolist(), pairs["text_b"].head(2).tolist(),
              truncation=True, max_length=M.Config.MODEL3_MAX_LEN, padding=True,
              return_tensors="pt").to("cuda")
    model = AutoModelForSequenceClassification.from_pretrained(
        M.Config.MODEL_NAME, num_labels=2, dtype=torch.bfloat16,
        attn_implementation="eager").to("cuda")
    with torch.no_grad():
        model(**enc)
        M.quantize_(model, M.int4_weight_only())
        model = torch.compile(model, mode="reduce-overhead")
        model(**enc)
    del model
    torch.cuda.empty_cache()
    slm = M.GenerativeSLMBaseline()
    pred = slm.predict_one(pairs["text_a"].iloc[0], pairs["text_b"].iloc[0])
    slm.free()
    return f"{len(pairs)} test pairs, SmolLM2 answer parsed as {pred}"


def main():
    failed = [name for name, ok in RESULTS if not ok]
    print("\n" + "=" * 60)
    if failed:
        if os.path.exists("PREFLIGHT_PASSED"):
            os.remove("PREFLIGHT_PASSED")
        print(f"PREFLIGHT FAILED: {len(failed)} check(s): {failed}")
        print("Fix them and rerun:  sbatch job_preflight.slurm")
        sys.exit(1)
    with open("PREFLIGHT_PASSED", "w") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    print(f"ALL {len(RESULTS)} CHECKS PASSED. Next: the jobs in slurm/, in the order of code/README.md")


if __name__ == "__main__":
    main()
