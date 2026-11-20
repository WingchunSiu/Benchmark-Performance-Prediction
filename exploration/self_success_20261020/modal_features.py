"""Bounded Modal prefill experiment. Uploads public prompts only, no answers/labels."""
import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
app = modal.App("cs467-self-success-pilot")
cache = modal.Volume.from_name("cs467-self-success-cache", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", "transformers==4.51.3", "numpy==2.2.6", "safetensors==0.5.3", "accelerate==1.6.0", "huggingface-hub==0.30.2")
    .env({"HF_HOME": "/cache/hf", "HF_HUB_DISABLE_XET": "1", "TOKENIZERS_PARALLELISM": "false"})
)


@app.function(image=image, gpu="L4", cpu=4, memory=24576, timeout=1200, retries=0, max_containers=1, volumes={"/cache": cache})
def extract(model_key: str, model_spec: dict, rows: list, run_id: str, prompts_hash: str):
    import hashlib
    import io
    import time

    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    start = time.monotonic()
    torch.manual_seed(4671020)
    tokenizer = AutoTokenizer.from_pretrained(model_spec["id"], revision=model_spec["revision"])
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_spec["id"], revision=model_spec["revision"], torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    depth = model.config.num_hidden_layers
    layers = sorted(set([0, depth // 4, depth // 2, 3 * depth // 4, depth]))
    hidden_size = model.config.hidden_size
    n = len(rows)
    eoi = np.empty((n, len(layers), hidden_size), dtype=np.float16)
    mean = np.empty_like(eoi)
    controls = np.empty((n, 3), dtype=np.float32)
    batch_size = 12 if hidden_size <= 2048 else 4
    batches = 0
    for offset in range(0, n, batch_size):
        batch = rows[offset:offset + batch_size]
        inputs = tokenizer([r["prompt"] for r in batch], add_special_tokens=False, padding=True, return_tensors="pt")
        if inputs.input_ids.shape[1] > 4096:
            raise ValueError("Input exceeds explicit 4096-token prefill bound; refusing silent truncation")
        inputs = {k: v.to("cuda") for k, v in inputs.items()}
        with torch.inference_mode():
            out = model.model(**inputs, use_cache=False, output_hidden_states=True, return_dict=True)
            mask = inputs["attention_mask"].unsqueeze(-1)
            lengths = mask.sum(1)
            for j, layer in enumerate(layers):
                h = out.hidden_states[layer]
                eoi[offset:offset + len(batch), j] = h[:, -1].float().cpu().numpy()
                mean[offset:offset + len(batch), j] = ((h * mask).sum(1) / lengths).float().cpu().numpy()
            logits = model.lm_head(out.last_hidden_state[:, -1]).float()
            lp = logits.log_softmax(-1)
            entropy = -(lp.exp() * lp).sum(-1)
            top = lp.topk(2, dim=-1).values
            controls[offset:offset + len(batch)] = torch.stack([lengths[:, 0].float(), entropy, top[:, 0] - top[:, 1]], dim=1).cpu().numpy()
        del out, h, logits, lp, inputs
        batches += 1
        if batches % 25 == 0 or offset + len(batch) == n:
            print(json.dumps({"model": model_key, "processed": offset + len(batch), "total": n, "seconds": round(time.monotonic() - start, 1)}), flush=True)
    result_dir = Path("/cache/results") / run_id
    result_dir.mkdir(parents=True, exist_ok=True)
    dest = result_dir / f"{model_key}.npz"
    np.savez_compressed(dest, eoi=eoi, mean=mean, controls=controls, layers=np.array(layers), indices=np.array([r["index"] for r in rows]))
    meta = {"model_key": model_key, **model_spec, "run_id": run_id, "prompts_sha256": prompts_hash, "rows": n, "layers": layers, "hidden_size": hidden_size, "seconds": time.monotonic() - start, "gpu": torch.cuda.get_device_name(), "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9, "feature_bytes": dest.stat().st_size, "feature_sha256": hashlib.sha256(dest.read_bytes()).hexdigest(), "torch_version": str(torch.__version__), "pooling": ["eoi", "mean"], "labels_or_answers_received": False}
    (result_dir / f"{model_key}.json").write_text(json.dumps(meta, indent=2))
    cache.commit()
    return {"path": str(dest.relative_to("/cache")), "meta": meta}


@app.local_entrypoint()
def main(model_keys: str = "math15,generic15,math7"):
    protocol = json.loads((ROOT / "protocol.json").read_text())
    manifest = json.loads((ROOT / "data_manifest.json").read_text())
    rows = [json.loads(line) for line in (ROOT / "prompts.jsonl").read_text().splitlines()]
    (ROOT / "features").mkdir(exist_ok=True)
    for key in model_keys.split(","):
        destination = ROOT / "features" / f"{key}.npz"
        if destination.exists() and destination.with_suffix(".json").exists():
            print(f"Reusing completed local feature artifact: {key}", flush=True)
            continue
        try:
            cached_path = f"results/{protocol['run_id']}/{key}"
            cached_meta = json.loads(b"".join(cache.read_file(cached_path + ".json")))
            assert cached_meta["prompts_sha256"] == manifest["prompts_sha256"]
            assert cached_meta["revision"] == protocol["feature_models"][key]["revision"]
            result = {"path": cached_path + ".npz", "meta": cached_meta}
            print(f"Recovering committed GPU artifact without recomputing: {key}", flush=True)
        except FileNotFoundError:
            result = extract.remote(key, protocol["feature_models"][key], rows, protocol["run_id"], manifest["prompts_sha256"])
        with destination.with_suffix(".npz.partial").open("wb") as f:
            for chunk in cache.read_file(result["path"]):
                f.write(chunk)
        destination.with_suffix(".npz.partial").rename(destination)
        destination.with_suffix(".json").write_text(json.dumps(result["meta"], indent=2))
        print(json.dumps(result["meta"], indent=2), flush=True)
