"""Runtime-only recovery for the registered prefill study; do not change its locked code."""
import sys

import modal

if not modal.is_local():
    sys.path.insert(0, '/root/prefill')
from runner import HERE, app, cache, cpu, data, export, gpu

fast_image = (modal.Image.debian_slim(python_version='3.11')
              .pip_install('numpy==2.2.6', 'scipy==1.15.2', 'scikit-learn==1.6.1', 'joblib==1.4.2')
              .env({'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4'})
              .pip_install('torch==2.8.0', 'transformers==5.22.1', 'accelerate==1.12.0')
              .env({'HF_HOME': '/cache/hf', 'HF_HUB_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false'})
              # 0.6.0 imported a Gluon namespace absent from torch 2.8's Triton.
              .pip_install('flash-linear-attention==0.4.2'))
if modal.is_local():
    fast_image = fast_image.add_local_dir(HERE, '/root/prefill',
                                          ignore=['__pycache__', '*.log', 'results.json', 'fit.json',
                                                  'register.json', 'extraction_*.json'])


@app.function(image=fast_image, cpu=8, memory=32768, gpu='A100-80GB', timeout=2700,
              max_containers=1, volumes={'/runs': data, '/cache': cache}, scaledown_window=5, retries=0)
def scout_fast():
    import importlib.metadata

    import torch
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule
    from transformers.utils.import_utils import is_flash_linear_attention_available

    sys.path.insert(0, str(HERE))
    import study

    assert torch.__version__.split('+')[0] == '2.8.0'
    # Verify library dispatch and check finite BF16 results against the reference before model load.
    assert is_flash_linear_attention_available()
    rng = torch.Generator(device='cuda').manual_seed(467)
    q, k, v = (torch.randn(1, 128, 4, 64, dtype=torch.bfloat16, device='cuda', generator=rng) / 8
               for _ in range(3))
    g = torch.full((1, 128, 4), -.5, device='cuda')
    beta = torch.full_like(g, .5)
    with torch.inference_mode():
        y, _ = chunk_gated_delta_rule(q, k, v, g, beta, use_qk_l2norm_in_kernel=True)
        ref, _ = torch_chunk_gated_delta_rule(q, k, v, g, beta, use_qk_l2norm_in_kernel=True)
    torch.testing.assert_close(y, ref, rtol=.03, atol=.002)
    print(f'FLA runtime verified: {importlib.metadata.version("flash-linear-attention")}, '
          f'kernel max absolute error {(y.float() - ref.float()).abs().max().item():.6f}', flush=True)
    data.reload()
    return study.extract('scout', data.commit)


@app.local_entrypoint()
def optimized():
    export('register', cpu.remote('register'))
    scout = scout_fast.remote()
    export('extraction_scout', scout)
    export('extraction_target', gpu.remote('target'))
    export('fit', cpu.remote('fit'))
    export('results', cpu.remote('evaluate'))
