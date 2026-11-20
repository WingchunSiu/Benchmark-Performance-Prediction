import json
from pathlib import Path
import modal

LOCAL = Path(__file__).resolve().parent if modal.is_local() else Path("/root/experiment")
app = modal.App("cs467-predictor-scale-20261101")
data = modal.Volume.from_name("cs467-public-outcomes-20261023")
cache = modal.Volume.from_name("cs467-self-success-cache")
base = (modal.Image.debian_slim(python_version="3.11")
 .pip_install("torch==2.6.0", "transformers==4.51.3", "numpy==2.2.6", "safetensors==0.5.3", "accelerate==1.6.0", "huggingface-hub==0.30.2")
 .env({"HF_HOME": "/cache/hf", "HF_HUB_DISABLE_XET": "1", "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "6", "OPENBLAS_NUM_THREADS": "6", "MKL_NUM_THREADS": "6", "PYTHONPATH": "/root/experiment"}))
cpu = base.pip_install("pandas==2.2.3", "pyarrow==19.0.1", "math-verify[antlr4_13_2]==0.8.0", "scikit-learn==1.6.1", "scipy==1.15.2", "joblib==1.4.2")
gpu = (base.pip_install("vllm==0.8.5", "numpy==1.26.4", "fastapi==0.115.12", "starlette==0.46.2")
 .env({"VLLM_USE_V1": "0", "VLLM_WORKER_MULTIPROC_METHOD": "spawn", "DO_NOT_TRACK": "1"}))
features = base
if modal.is_local():
    def mount(image):
        return (image.add_local_dir(LOCAL, "/root/experiment", ignore=["*.log", "__pycache__"])
                .add_local_dir(LOCAL.parents[2] / "predictor", "/root/predictor", ignore=["*.log", "__pycache__"]))
    cpu, gpu, features = mount(cpu), mount(gpu), mount(features)


@app.function(image=cpu, cpu=6, memory=24576, timeout=7200, volumes={"/runs": data, "/cache": cache})
def cpu_run(stage):
    import experiment
    data.reload(); return getattr(experiment, stage)(data.commit)


@app.function(image=gpu, gpu="H100", cpu=8, memory=49152, timeout=10800, retries=0,
              max_containers=2, scaledown_window=5, volumes={"/runs": data, "/cache": cache})
def generate(shard):
    import experiment
    data.reload(); return experiment.generate(shard, data.commit)


@app.function(image=features, gpu="H100", cpu=8, memory=49152, timeout=1800, retries=0,
              max_containers=1, scaledown_window=5, volumes={"/runs": data, "/cache": cache})
def extract():
    import experiment
    data.reload(); return experiment.extract(data.commit)


@app.function(image=cpu, cpu=.25, memory=1024, timeout=21600)
def collect():
    generated = list(generate.map(range(2)))
    feature_result = extract.remote()
    grades = cpu_run.remote("grade_train")
    return {"generation": generated, "features": feature_result, "training_grading": grades}


@app.local_entrypoint()
def main(stage: str = "prepare"):
    if stage == "collect": result = collect.remote()
    elif stage == "extract": result = extract.remote()
    else: result = cpu_run.remote(stage)
    if not stage.startswith("audit"):
        (LOCAL / (stage + ".json")).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
