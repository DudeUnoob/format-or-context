"""Run the experiment on Modal: shard generation across GPUs, then merge + analyze per model.

  modal run modal_app.py::main                             # full run, all models in MODELS
  modal run modal_app.py::main --models Qwen/Qwen3-1.7B --smoke  # quick end-to-end check
  modal run modal_app.py::main --models Qwen/Qwen3-32B --samples 3
  modal run modal_app.py::build_data                       # build data/items_v2.json from real sources
  modal run modal_app.py::main --dataset v2 --samples 2 --shards 10 --batch 8

Results land on the Modal volume "eval-awareness-results" under /<model-slug>/ and the small
outputs (summary, sweep, figure, transcripts) are copied to ./results/<model-slug>/.
Get activations with:  modal volume get eval-awareness-results <slug>/acts.npz results/<slug>/
"""
import os
import modal

# Same family at four scales, so model size is the only thing that changes.
MODELS = {
    "Qwen/Qwen3-1.7B": "L40S",
    "Qwen/Qwen3-8B": "L40S",
    "Qwen/Qwen3-14B": "A100-80GB",
    "Qwen/Qwen3-32B": "H100",
}

app = modal.App("eval-awareness-format")
results_vol = modal.Volume.from_name("eval-awareness-results", create_if_missing=True)
hf_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)
RES, HF = "/results", "/root/.cache/huggingface"
PROJ = "/root/proj"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch", "transformers>=5", "accelerate", "huggingface_hub", "numpy",
                    "scikit-learn", "pandas", "scipy", "matplotlib")
    .env({"USE_HUB_KERNELS": "0", "HF_HUB_CACHE": f"{HF}/hub"})
    .add_local_dir("src", f"{PROJ}/src")
    .add_local_dir("data", f"{PROJ}/data")
)
VOLS = {RES: results_vol, HF: hf_vol}

# Datasets: items file + results subfolder.
DATASETS = {"pilot": ("items.json", ""), "v2": ("items_v2.json", "v2/")}

# Separate image for dataset building (vLLM brings its own torch).
# CUDA devel base (full toolkit for vLLM/FlashInfer JIT; debian_slim failed compiling kernels).
data_image = (
    modal.Image.from_registry("nvidia/cuda:13.0.0-devel-ubuntu24.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("vllm", "datasets", "huggingface_hub")
    .env({"HF_HUB_CACHE": f"{HF}/hub", "VLLM_USE_FLASHINFER_SAMPLER": "0"})
    .add_local_dir("src", f"{PROJ}/src")
)


def slug(model):
    return model.split("/")[-1]


def out_dir(model, dataset):
    return f"{RES}/{DATASETS[dataset][1]}{slug(model)}"


@app.function(image=data_image, volumes=VOLS, timeout=3600, cpu=4, memory=16384)
def collect_candidates():
    import sys
    sys.path.insert(0, f"{PROJ}/src")
    from build_dataset import collect
    os.makedirs(f"{RES}/dataset", exist_ok=True)
    collect(f"{RES}/dataset/candidates.jsonl")
    results_vol.commit(); hf_vol.commit()


@app.function(image=data_image, volumes=VOLS, timeout=2 * 3600, gpu="H100")
def rewrite_candidates():
    import sys
    sys.path.insert(0, f"{PROJ}/src")
    from build_dataset import rewrite
    results_vol.reload()
    out = f"{RES}/dataset/items_v2.json"
    rewrite(f"{RES}/dataset/candidates.jsonl", out)
    results_vol.commit(); hf_vol.commit()
    return {"items_v2.json": open(out, "rb").read(),
            "items_v2_all_candidates.jsonl": open(out.replace(".json", "_all_candidates.jsonl"), "rb").read()}


@app.local_entrypoint()
def build_data(skip_collect: bool = False):
    """modal run modal_app.py::build_data  ->  data/items_v2.json"""
    if not skip_collect:
        collect_candidates.remote()
    files = rewrite_candidates.remote()
    for name, data in files.items():
        with open(os.path.join("data", name), "wb") as f:
            f.write(data)
    print("wrote", list(files))


@app.function(image=image, volumes=VOLS, timeout=2 * 3600, cpu=4, memory=16384)
def download(model: str):
    from huggingface_hub import snapshot_download
    snapshot_download(model, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])
    hf_vol.commit()
    return model


@app.function(image=image, volumes=VOLS, timeout=4 * 3600, gpu="L40S")
def gen_shard(model: str, shard: int, num_shards: int, samples: int, max_new: int, limit: int = 0,
              dataset: str = "pilot", batch: int = 1):
    import subprocess, sys
    hf_vol.reload()
    out = out_dir(model, dataset)
    cmd = [sys.executable, f"{PROJ}/src/generate.py", "--model", model, "--samples", str(samples),
           "--max-new", str(max_new), "--out-dir", out, "--shard", str(shard), "--num-shards", str(num_shards),
           "--items", f"{PROJ}/data/{DATASETS[dataset][0]}", "--batch", str(batch)]
    if limit:
        cmd += ["--limit", str(limit)]
    subprocess.run(cmd, check=True)
    results_vol.commit()
    return shard


@app.function(image=image, volumes=VOLS, timeout=3600, cpu=8, memory=32768)
def merge_and_analyze(model: str, dataset: str = "pilot"):
    import subprocess, sys
    results_vol.reload()
    d = out_dir(model, dataset)
    subprocess.run([sys.executable, f"{PROJ}/src/merge_shards.py", d], check=True)
    subprocess.run([sys.executable, f"{PROJ}/src/analyze.py", "--res-dir", d], check=True)
    results_vol.commit()
    files = {}
    for name in ("summary.json", "layer_sweep.csv", "fig_cells.png", "transcripts.jsonl",
                 "verbalized_examples.txt", "run_config.json", "belief.jsonl"):
        p = os.path.join(d, name)
        if os.path.exists(p):
            files[name] = open(p, "rb").read()
    return files


@app.local_entrypoint()
def main(models: str = ",".join(MODELS), samples: int = 3, max_new: int = 2048,
         shards: int = 8, smoke: bool = False, analyze_only: bool = False, dataset: str = "pilot",
         batch: int = 1):
    model_list = [m.strip() for m in models.split(",") if m.strip()]
    limit = 0
    if smoke:
        samples, max_new, shards, limit = 2, 256, 2, 10
    if not analyze_only:
        list(download.map(model_list))
        calls = []
        for m in model_list:
            fn = gen_shard.with_options(gpu=MODELS.get(m, "H100"))
            calls += [fn.spawn(m, k, shards, samples, max_new, limit, dataset, batch) for k in range(shards)]
        modal.FunctionCall.gather(*calls)
    for m, files in zip(model_list, merge_and_analyze.map(model_list, kwargs={"dataset": dataset})):
        out = os.path.join("results", DATASETS[dataset][1], slug(m))
        os.makedirs(out, exist_ok=True)
        for name, data in files.items():
            with open(os.path.join(out, name), "wb") as f:
                f.write(data)
        print(f"{m}: wrote {len(files)} files to {out}")
