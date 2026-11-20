"""Phase 2: bounded fresh rollouts from a pinned solver, public prompts only."""
import json
from pathlib import Path

import modal
from modal_features import cache, image as prefill_image

ROOT = Path(__file__).resolve().parent
app = modal.App("cs467-self-success-live-audit")
image = prefill_image.pip_install("vllm==0.8.5", "numpy==1.26.4").env({"VLLM_USE_V1": "0", "VLLM_WORKER_MULTIPROC_METHOD": "spawn", "DO_NOT_TRACK": "1"}).add_local_python_source("modal_features")


@app.function(image=image, gpu="L4", cpu=4, memory=24576, timeout=1200, retries=0, max_containers=1, volumes={"/cache": cache})
def generate(rows: list, spec: dict, run_id: str, sampling: dict):
    import hashlib
    import time
    import torch
    import vllm
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    start = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(spec["id"], revision=spec["revision"])
    llm = LLM(model=spec["id"], revision=spec["revision"], tokenizer_revision=spec["revision"], dtype="bfloat16", tensor_parallel_size=1, max_model_len=4096, gpu_memory_utilization=0.85, max_num_seqs=64, max_num_batched_tokens=8192, enforce_eager=True, seed=sampling["seed"], generation_config="vllm")
    token_inputs = [{"prompt_token_ids": tokenizer.encode(r["prompt"], add_special_tokens=False)} for r in rows]
    assert all(len(r["prompt_token_ids"]) <= 512 for r in token_inputs)
    outputs = llm.generate(token_inputs, SamplingParams(**sampling))
    result_dir = Path("/cache/results") / run_id
    result_dir.mkdir(parents=True, exist_ok=True)
    dest = result_dir / "live_rollouts.jsonl"
    output_tokens = 0
    with dest.open("w") as f:
        for row, output in zip(rows, outputs):
            samples = []
            for s in output.outputs:
                output_tokens += len(s.token_ids)
                samples.append({"text": s.text, "output_tokens": len(s.token_ids), "finish_reason": s.finish_reason, "stop_reason": s.stop_reason})
            f.write(json.dumps({"index": row["index"], "samples": samples}, ensure_ascii=False) + "\n")
    meta = {"model": spec, "sampling": sampling, "rows": len(rows), "output_tokens": output_tokens, "seconds": time.monotonic() - start, "vllm_version": str(vllm.__version__), "torch_version": str(torch.__version__), "gpu": torch.cuda.get_device_name(), "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(), "answers_received": False}
    (result_dir / "live_rollouts_metadata.json").write_text(json.dumps(meta, indent=2))
    cache.commit()
    return meta


@app.local_entrypoint()
def main():
    protocol = json.loads((ROOT / "protocol.json").read_text())
    plan = json.loads((ROOT / "live_plan.json").read_text())
    rows = {r["index"]: r for r in map(json.loads, (ROOT / "prompts.jsonl").read_text().splitlines())}
    prompts = [rows[i] for i in plan["indices"]]
    try:
        meta = json.loads(b"".join(cache.read_file(f"results/{protocol['run_id']}/live_rollouts_metadata.json")))
        print("Recovering completed fresh-rollout artifact", flush=True)
    except FileNotFoundError:
        meta = generate.remote(prompts, protocol["feature_models"]["math15"], protocol["run_id"], plan["sampling"])
    assert meta["model"] == protocol["feature_models"]["math15"]
    assert meta["sampling"] == plan["sampling"]
    assert meta["rows"] == len(prompts)
    with (ROOT / "live_rollouts.jsonl").open("wb") as f:
        for chunk in cache.read_file(f"results/{protocol['run_id']}/live_rollouts.jsonl"):
            f.write(chunk)
    (ROOT / "live_rollouts_metadata.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
