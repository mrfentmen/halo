# Halo SFT v4 run + eval on Modal — CellGemma E4B + Tahoe PANC-1 POOLED
# pack (cell-pack-v3: v1 + iteration-2 harvests pooled, raw-LFC targets,
# v1 recipe exactly; improvement loop iteration 3).
#
# Image definition is the PROVEN v1 image verbatim (cell-run/modal_app.py,
# app ap-Ep1o3cav3fFjX4UV1SiMN4) so every expensive layer hits the Modal
# cache; only the add_local_file payloads differ (v3 data + v3 config).
#
# Run ONLY through the sandbox bridge:
#   ~/workspace/modal-bridge/modal.sh run modal_app.py                       # train v4
#   ~/workspace/modal-bridge/modal.sh run modal_app.py --mode eval \
#       --which v4 --dataset eval_panc1 --seed 20261206                     # eval pass
#
# Train: Halo sft.py with cell_full_v4.yaml (identical hyper-parameters to
# v1: 3 epochs, LoRA r64/a128, lr 1e-4, seed 20261206; fresh adapter from
# the base checkpoint, NOT from v1/v2/v3). The adapter is copied to the
# Modal volume "halo-cell-adapter-v4" (/adapter).
# Eval: which in {"base", "v1", "v4"}; v1 reads the adapter from the v1
# volume "halo-cell-adapter", v4 from "halo-cell-adapter-v4". Generation
# protocol identical to v1 (temp 0.8, top_p 0.95, 384 new tokens, batch 8).

import json
import os

import modal

HERE = os.path.dirname(os.path.abspath(__file__))

app = modal.App("halo-cell-full-v4")

volume_v1 = modal.Volume.from_name("halo-cell-adapter", create_if_missing=True)
volume_v4 = modal.Volume.from_name("halo-cell-adapter-v4", create_if_missing=True)
V1_MOUNT = "/adapter_v1"
V4_MOUNT = "/adapter_v4"

image = (
    modal.Image.from_registry("nvcr.io/nvidia/pytorch:26.03-py3")
    .env(
        {
            "PYTHONUNBUFFERED": "1",
            "PIP_NO_CACHE_DIR": "1",
            "PIP_DISABLE_PIP_VERSION_CHECK": "1",
            "UV_SYSTEM_PYTHON": "1",
            "UV_BREAK_SYSTEM_PACKAGES": "1",
            "UV_LINK_MODE": "copy",
            "UV_CACHE_DIR": "/tmp/uv_cache",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "TOKENIZERS_PARALLELISM": "false",
            # NGC defaults fp32 matmuls to TF32; Halo's Dockerfile disables it.
            "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": "0",
        }
    )
    .run_commands(
        "apt-get update && apt-get install -y --no-install-recommends git curl && rm -rf /var/lib/apt/lists/*",
        "pip install --upgrade pip uv==0.10.12 ninja && (pip uninstall -y numba notebook grpcio torchvision scikit-learn matplotlib pytest || true)",
        "pip install --ignore-installed --no-deps PyYAML pygments wheel",
        'pip install "torch~=2.11.0" --index-url https://download.pytorch.org/whl/cu130',
        "git clone --depth 1 --branch competition https://github.com/mrfentmen/halo.git /workspace/halo",
        # Source-built deps against the system torch, exact uv.lock versions (Dockerfile step).
        'cd /workspace/halo && TORCH_CUDA_ARCH_LIST=9.0 MAX_JOBS=8 CPATH=/usr/local/cuda/targets/x86_64-linux/include/cccl:$CPATH pip install --no-build-isolation --no-deps "causal-conv1d==1.6.2.post1" "flash-linear-attention==0.6.0"',
        # Remaining locked deps, flat export, no extras (Dockerfile step, extras skipped: not needed for SFT).
        # NOTE: --locked dropped — pyproject pulls gram-newton-schulz from git HEAD, which has
        # moved since uv.lock was written, so uv refuses --locked. Export re-resolves in-container;
        # the version ranges that matter (torch/transformers/trl/peft) are tightly pinned in pyproject.
        "cd /workspace/halo && uv export --no-emit-project --no-hashes --format requirements-txt -o /tmp/requirements.txt && uv pip install --system --break-system-packages --no-deps -r /tmp/requirements.txt",
        # gram-newton-schulz re-pins cutlass-dsl 4.4.2 in the export; restore the pinned set (Dockerfile step).
        'pip install --force-reinstall --no-deps "nvidia-cutlass-dsl==4.6.2" "nvidia-cutlass-dsl-libs-base==4.6.2" "nvidia-cutlass-dsl-libs-core==4.6.2" "nvidia-cutlass-dsl-libs-cu13==4.6.2" "quack-kernels==0.6.4"',
        "cd /workspace/halo && uv pip install --system --break-system-packages -e . --no-deps",
        "python3 -c \"import torch, transformers, trl, peft; print('stack ok, torch', torch.__version__)\" && test -f /workspace/halo/scripts/training/sft.py && echo SFT_ENTRY_OK",
    )
    .add_local_file(
        os.path.join(HERE, "data/train_conv.jsonl"), "/workspace/data/train_conv.jsonl"
    )
    .add_local_file(
        os.path.join(HERE, "data/eval_panc1_conv.jsonl"),
        "/workspace/data/eval_panc1_conv.jsonl",
    )
    .add_local_file(
        os.path.join(HERE, "data/eval_aspc1_conv.jsonl"),
        "/workspace/data/eval_aspc1_conv.jsonl",
    )
    .add_local_file(
        os.path.join(HERE, "cell_full_v4.yaml"), "/workspace/config/cell_full_v4.yaml"
    )
)

MODEL_DIR = "/workspace/model/cellgemma-e4b"


def _fetch_model():
    import shutil
    import time

    from huggingface_hub import hf_hub_download, snapshot_download

    t0 = time.time()
    snapshot_download("google/cellgemma-e4b", local_dir=MODEL_DIR)
    tpl = hf_hub_download("google/gemma-4-E4B-it", "chat_template.jinja")
    shutil.copy(tpl, os.path.join(MODEL_DIR, "chat_template.jinja"))
    print(f"[cell] model + template ready in {time.time() - t0:.0f}s", flush=True)


@app.function(
    image=image,
    gpu="H100",
    timeout=60 * 180,
    memory=65536,
    cpu=8.0,
    volumes={V4_MOUNT: volume_v4},
)
def train():
    import glob
    import shutil
    import subprocess
    import sys
    import time

    t0 = time.time()
    _fetch_model()
    subprocess.run(["nvidia-smi"], check=False)

    env = dict(os.environ)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["PYTHONPATH"] = "/workspace/halo"
    proc = subprocess.Popen(
        [sys.executable, "scripts/training/sft.py", "/workspace/config/cell_full_v4.yaml"],
        cwd="/workspace/halo",
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    log_lines = []
    for line in proc.stdout:
        print(line, end="", flush=True)
        log_lines.append(line)
    rc = proc.wait()
    wall = round(time.time() - t0)
    print(f"[train] sft.py exited rc={rc} after {wall}s", flush=True)

    result = {"returncode": rc, "wall_s": wall, "adapter_files": []}
    if rc != 0:
        result["log_tail"] = "".join(log_lines[-100:])
        return result

    # Locate the final adapter (adapter_model.safetensors) under output_dir:
    # prefer the highest-numbered checkpoint dir, else the output root.
    out_root = "/workspace/output/cell-full-v4"
    hits = glob.glob(
        os.path.join(out_root, "**", "adapter_model.safetensors"), recursive=True
    )
    if not hits:
        result["error"] = "no adapter_model.safetensors under output_dir"
        result["log_tail"] = "".join(log_lines[-100:])
        result["output_listing"] = subprocess.run(
            ["find", out_root, "-maxdepth", "3"], capture_output=True, text=True
        ).stdout
        return result

    def ckpt_num(path):
        parts = path.split(os.sep)
        for p in parts:
            if p.startswith("checkpoint-"):
                try:
                    return int(p.split("-", 1)[1])
                except ValueError:
                    pass
        return -1

    hits.sort(key=ckpt_num)
    adapter_dir = os.path.dirname(hits[-1])
    result["adapter_source"] = adapter_dir

    dest = os.path.join(V4_MOUNT, "adapter")
    if os.path.exists(dest):
        shutil.rmtree(dest)
    shutil.copytree(adapter_dir, dest)
    with open(os.path.join(V4_MOUNT, "train_log.txt"), "w") as f:
        f.writelines(log_lines)
    volume_v4.commit()
    result["adapter_files"] = sorted(os.listdir(dest))
    result["log_tail"] = "".join(log_lines[-60:])
    print(f"[train] adapter saved from {adapter_dir}: {result['adapter_files']}", flush=True)
    return result


@app.function(
    image=image,
    gpu="H100",
    timeout=60 * 150,
    memory=65536,
    cpu=8.0,
    volumes={V1_MOUNT: volume_v1, V4_MOUNT: volume_v4},
)
def eval_pass(which: str, dataset: str, seed: int):
    """Generate the assistant turn for every row of one eval file.

    which: "base", "v1" (adapter from the v1 volume) or "v4" (v4 volume).
    Returns the raw generated texts, in file order."""
    import json
    import random
    import time

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    _fetch_model()

    torch.manual_seed(seed)
    random.seed(seed)

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    if which in ("v1", "v4"):
        from peft import PeftModel

        mount = V1_MOUNT if which == "v1" else V4_MOUNT
        model = PeftModel.from_pretrained(model, os.path.join(mount, "adapter"))
    model = model.cuda().eval()

    path = f"/workspace/data/{dataset}_conv.jsonl"
    rows = [json.loads(l) for l in open(path)]
    prompts = []
    for r in rows:
        user = next(m["content"] for m in r["prompt"] if m["role"] == "user")
        prompts.append(
            tok.apply_chat_template(
                [{"role": "user", "content": user}],
                tokenize=False,
                add_generation_prompt=True,
            )
        )
    print(
        f"[eval] {which}/{dataset} seed={seed}: {len(prompts)} rows, "
        f"model ready in {time.time() - t0:.0f}s",
        flush=True,
    )

    turn_end = tok.convert_tokens_to_ids("<turn|>")
    eos_ids = [turn_end, tok.eos_token_id]
    gens = []
    B = 8
    with torch.no_grad():
        for i in range(0, len(prompts), B):
            batch = prompts[i : i + B]
            enc = tok(batch, return_tensors="pt", padding=True).to("cuda")
            out = model.generate(
                **enc,
                max_new_tokens=384,
                do_sample=True,
                temperature=0.8,
                top_p=0.95,
                eos_token_id=eos_ids,
                pad_token_id=tok.pad_token_id,
            )
            new = out[:, enc["input_ids"].shape[1] :]
            gens.extend(tok.batch_decode(new, skip_special_tokens=True))
            print(
                f"[eval] {i + len(batch)}/{len(prompts)} in {time.time() - t0:.0f}s",
                flush=True,
            )
    return {"generations": gens, "wall_s": round(time.time() - t0), "n": len(gens)}


@app.local_entrypoint()
def main(
    mode: str = "train",
    which: str = "v4",
    dataset: str = "eval_panc1",
    seed: int = 20261206,
    out: str = "",
):
    if mode == "train":
        result = train.remote()
        print("=== TRAIN RESULT ===")
        print("returncode:", result["returncode"])
        print("wall_s:", result["wall_s"])
        print("adapter_source:", result.get("adapter_source"))
        print("adapter_files:", result.get("adapter_files"))
        if result.get("error"):
            print("ERROR:", result["error"])
            print(result.get("output_listing", ""))
        print("--- log tail ---")
        print(result["log_tail"])
    else:
        result = eval_pass.remote(which, dataset, seed)
        dest = out or os.path.join(
            HERE, "gens", f"{dataset}_{which}_s{seed}.json"
        )
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest, "w") as f:
            json.dump(result, f)
        print(f"=== EVAL DONE {which}/{dataset} seed={seed}: "
              f"n={result['n']} wall_s={result['wall_s']} -> {dest}")
