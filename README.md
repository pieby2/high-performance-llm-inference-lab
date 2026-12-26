# High-performance LLM Inference Lab

An ML systems portfolio project demonstrating precision tradeoffs, KV caching, demand-driven batching, concurrent inference, streaming and performance/quality measurement on open-weight models.

[Colab v2 notebook](Inference_Lab_v2.ipynb) · [Measured results](benchmarks/) · [Deployment instructions](START.md)

## Measured results — original Colab study

| Configuration | Tokens/s | Peak allocated MiB | P95 latency (ms) |
|---|---:|---:|---:|
| FP32 | 76.88 | 5956.57 | 2036.34 |
| FP16 | 86.61 | 2987.50 | 1801.94 |
| INT8 | 21.82 | 1754.61 | 6249.19 |
| INT4 | 63.96 | 1149.60 | 2450.00 |

At matched concurrency 4 and batch cap 4, INT4 used about 81% less allocated GPU memory than FP32. All four precisions scored 15/16 on the small sanity check; this is not evidence of unchanged general accuracy. Long-prompt FP16 throughput rose from 22.93 to 139.17 tokens/s with KV caching (6.07x). At concurrency 8, increasing batch cap from 1 to 8 raised throughput from 27.95 to 139.17 tokens/s (4.98x). Original run: 720 successful timed requests across 30 configurations.

V2 additionally implements preallocated decoding buffers, streaming FastAPI gateway, serving study, profiling, standardized evaluation hooks, and Docker Compose monitoring. Local/Colab tests passed; production vLLM, ONNX and llama.cpp comparisons are **not yet validated**. See [measurement notes](benchmarks/README.md).

## Deploy

The GitHub Pages demo uses ONNX/Transformers.js for client-side generation (separate from the CUDA benchmark); no paid GPU server required. The Python service is designed for a Linux GPU Docker host; see START.md. Do not expose the unauthenticated service directly to the internet.
# LLM Inference Lab

A reproducible inference-systems portfolio project: build a greedy transformer decoder, compare numerical precision, switch the key/value cache, dynamically microbatch concurrent requests, and benchmark production serving engines. The project does not train a model from scratch.

## Architecture

```text
Concurrent clients --> deadline-based microbatch scheduler --> HF PyTorch/ONNX decoder
                  \--> streaming HTTP --> vLLM / llama.cpp (server-owned scheduler)
                                     |
                 Raw request data, quality check, GPU memory --> CSV / JSON / HTML
```

### Windows / laptop

Python 3.10+; keep a CUDA-compatible PyTorch installation. Your RTX 3050 (4 GB) can start with Qwen2.5-0.5B. Use FP32/FP16 first; bitsandbytes support depends on your installed CUDA/PyTorch/wheel combination. Do not force a large model into insufficient memory.

```powershell
cd llm-inference-lab
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
# Install CUDA-enabled PyTorch following https://pytorch.org/get-started/locally/
python -m pip install -e ".[hf,quant,gpu,dev]"
python -m pytest
llm-lab --backend mock --concurrency 1 4 --batch-size 1 4 --requests 12 --output results/smoke
llm-lab --model Qwen/Qwen2.5-0.5B-Instruct --precision fp32 fp16 --cache on off --concurrency 1 4 --batch-size 1 4 --requests 24 --max-tokens 32 --gpu-index 0 --output results/laptop
```

Open `results/laptop/dashboard.html`. Mock mode validates the harness only and is explicitly labelled synthetic. It cannot support any performance claims.

### Colab / larger GPU

Open `colab_benchmark.ipynb` in Google Colab, pick Runtime > Change runtime type > GPU and execute the cells. The notebook includes its own copy of the source and chooses a conservative model from available VRAM. Set `MODEL` manually for your GPU. A 1.5B checkpoint has about 6 GB of FP32 weights before activation/cache overhead; a 7B checkpoint would need about 28 GB for FP32 weights alone, so don't use it for an all-precision comparison on a 16 GB GPU.

Run a consistent checkpoint, context, greedy algorithm, output budget, and workload for each precision:

```bash
llm-lab --model Qwen/Qwen2.5-1.5B-Instruct --precision fp32 fp16 int8 int4 --cache on --concurrency 1 4 8 --batch-size 4 --requests 48 --max-tokens 48 --repeats 2 --gpu-index 0 --output results/precision
llm-lab --model Qwen/Qwen2.5-1.5B-Instruct --precision fp16 --cache on off --concurrency 1 4 8 --batch-size 1 4 8 --requests 48 --max-tokens 48 --prompt-repeats 16 --gpu-index 0 --output results/cache_batch
```

The same output folder with `--append` combines runs. Use separate folders across machines to preserve environment context. Local quantization uses bitsandbytes LLM.int8 and NF4 INT4 with FP16 compute; they are not interchangeable with every server quantization format.

### vLLM (Linux/compatible GPU, separate environment)

Install vLLM following https://docs.vllm.ai/en/latest/getting_started/installation/ . Serve its OpenAI-compatible endpoint; use a small enough model for the VRAM. Continuous batching is handled by the server, rather than the local scheduler. On Colab prefer an interactive notebook and localhost only, not public tunnels.

```bash
vllm serve Qwen/Qwen2.5-1.5B-Instruct --dtype float16 --max-model-len 1024 --port 8000
# In a second shell:
llm-lab --backend vllm --url http://127.0.0.1:8000/v1 --model Qwen/Qwen2.5-1.5B-Instruct --precision fp16 --concurrency 1 4 8 --requests 48 --gpu-index 0 --output results/vllm
```

### llama.cpp (optional GGUF)

Build or download `llama-server` from https://github.com/ggml-org/llama.cpp. Supply a GGUF checkpoint corresponding to the same base model, and record its exact file/checksum and quantization (e.g. Q4_K_M is a mixed-bit format). For a fair GPU comparison, specify offload layers explicitly; CPU/GPU offload changes measured results.

```bash
llama-server -m /path/to/model.gguf -ngl 99 -c 4096 -np 4 --host 127.0.0.1 --port 8080
llm-lab --backend llamacpp --model qwen-gguf --url http://127.0.0.1:8080/v1 --tokenizer Qwen/Qwen2.5-1.5B-Instruct --precision int4 --concurrency 1 4 8 --requests 48 --gpu-index 0 --output results/gguf
```

### ONNX Runtime (optional)

In a separate environment install `.[hf,onnx]`, export a compatible causal model with past key values, then benchmark. For CUDA provider use compatible ONNX Runtime GPU package rather than both CPU/GPU packages. The `--precision` flag is metadata for an already-quantized export, not an ONNX quantizer. Use a separately exported/quantized checkpoint for each comparison.

```bash
optimum-cli export onnx --model Qwen/Qwen2.5-0.5B-Instruct --task text-generation-with-past models/qwen-onnx
llm-lab --backend onnx --device cpu --model models/qwen-onnx --precision fp32 --cache on --concurrency 1 4 --batch-size 1 4 --output results/onnx
```

## Benchmark methodology

| Metric | Definition |
|---|---|
| TTFT | Request submission to first generated token timestamp (local decoder) or first nonempty streamed text delta (HTTP). |
| P50/P95 latency | Interpolated percentile of client-observed end-to-end request time among successes. |
| Throughput | Total generated token count / measured workload wall time; counts generated internal EOS token locally. |
| Concurrency | Number of closed-loop worker requests in flight. |
| Batch size | Maximum coalesced microbatch; measured mean/max show actual achieved size. |
| KV cache | Local decoder reuses past key/value tensors or recomputes entire sequence. No paged attention or continuous slot replacement locally. |
| GPU memory | Peak PyTorch allocated bytes incl. model weights; optional NVML max device-wide sampled usage (includes other processes). |
| Quality | Accuracy on 16 original, fixed multiple-choice items by greedy answer-letter exact match; FP32 accuracy minus configuration accuracy in percentage points. |

The harness excludes model load and warmup from timed benchmarks, but weight memory remains included. It records individual successes/errors, token counts, quality outputs, timestamps and package versions; never substitutes fabricated metrics for unsupported or failed configurations. The accuracy sanity check is intentionally small, not evidence of production-grade model quality. For a stronger portfolio use a standardized task via lm-evaluation-harness, fixed seed, 100+ prompts per configuration, 3+ trials, consistent prompt/output length buckets, exact checkpoint revision and server flags. Server metrics may not be directly comparable with local token counts and TTFT; compare like-for-like and report fallback retokenization. Local batch workers only return completion after the batch has ended, so TTFT measures internal first-token availability, not actual client streaming.

## Deliverables

- `src/inference_lab`: decoder, scheduler, load generator, backend adapters, CLI, dashboard.
- `tests`: unit and integration smoke tests (no model download required).
- `colab_benchmark.ipynb`: self-contained Colab runner with exportable results.
- Each executed run produces `results.json`, `summary.csv`, `dashboard.html`.

**Resume bullet after real measurements:** Implemented a reproducible LLM inference engine benchmarking FP32/FP16/INT8/INT4, KV-cache reuse, concurrent requests and dynamic microbatching; compared P95 latency, token throughput, VRAM and accuracy across PyTorch and serving backends. Add measured improvements only after running and validating results.

## Current limitations

The HF backend is a learning-oriented explicit greedy decoder; it is not a replacement for optimized CUDA kernels, speculative decoding, paged attention, or production vLLM. ONNX export and external server setup are optional integration paths whose hardware/package combinations must be validated in the target runtime. Results for a large model are not included until actually executed.

