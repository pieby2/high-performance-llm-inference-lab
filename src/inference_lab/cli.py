import argparse
import csv
import gc
import itertools
import json
import os
import platform
import sys
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError
from .backends import LocalBackend, ServerBackend, MockBackend
from .benchmark import run_workload, accuracy
from .dashboard import render_dashboard


def versions():
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for package in ["torch", "transformers", "bitsandbytes", "onnxruntime", "optimum", "vllm"]:
        try:
            out[package] = version(package)
        except PackageNotFoundError:
            pass
    return out


def write_results(directory, experiments):
    directory.mkdir(parents=True, exist_ok=True)
    summaries = [e["summary"] for e in experiments]
    # Compare only the same model/backend/cache state, not unlike models or runtimes.
    baselines = {(r["model"], r["backend"], r["kv_cache"]): r["accuracy_pct"] for r in summaries if r.get("precision")=="fp32" and r.get("accuracy_pct") is not None}
    for r in summaries:
        baseline = baselines.get((r["model"], r["backend"], r["kv_cache"]))
        r["accuracy_drop_pp_vs_fp32"] = baseline-r["accuracy_pct"] if baseline is not None and r.get("accuracy_pct") is not None else None
    (directory/"results.json").write_text(json.dumps({"environment": versions(), "experiments": experiments}, indent=2), encoding="utf-8")
    cols = sorted(set().union(*(r.keys() for r in summaries))) if summaries else []
    with (directory/"summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=cols)
        writer.writeheader()
        writer.writerows(summaries)
    render_dashboard(directory/"dashboard.html", summaries)


def main(argv=None):
    p = argparse.ArgumentParser(description="Benchmark inference latency, throughput, cache, batching, memory and quality")
    p.add_argument("--backend", choices=["hf", "onnx", "vllm", "llamacpp", "mock"], default="hf")
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--precision", nargs="+", choices=["fp32", "fp16", "int8", "int4"], default=["fp16"])
    p.add_argument("--cache", nargs="+", choices=["on", "off", "server"], default=["on"])
    p.add_argument("--concurrency", type=int, nargs="+", default=[1, 4])
    p.add_argument("--batch-size", type=int, nargs="+", default=[1, 4])
    p.add_argument("--batch-wait-ms", type=float, default=4)
    p.add_argument("--requests", type=int, default=24)
    p.add_argument("--max-tokens", type=int, default=32)
    p.add_argument("--max-context", type=int, default=1024)
    p.add_argument("--prompt-repeats", type=int, default=1)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--device", default="auto")
    p.add_argument("--gpu-index", type=int, default=None, help="NVML device index for optional device-wide memory sampling")
    p.add_argument("--url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--tokenizer", help="HF tokenizer ID, used if a server omits usage")
    p.add_argument("--offline", action="store_true")
    p.add_argument("--skip-accuracy", action="store_true")
    p.add_argument("--output", type=Path, default=Path("results/run"))
    p.add_argument("--append", action="store_true", help="Append to existing results in output directory")
    a = p.parse_args(argv)
    if min(a.requests, a.max_tokens, a.repeats, a.prompt_repeats, *a.concurrency, *a.batch_size) <= 0 or a.warmup < 0 or a.batch_wait_ms < 0:
        p.error("positive sizes required, nonnegative warmup/wait")
    remote = a.backend in {"vllm", "llamacpp"}
    if remote and len(a.precision) != 1:
        p.error("For server backends precision is a label: restart server for each precision")
    if a.backend == "onnx" and len(a.precision) != 1:
        p.error("ONNX precision is a label: supply a separate exported model directory per run")
    if not remote and "server" in a.cache:
        p.error("cache=server only for remote backends")
    caches = ["server"] if remote else a.cache
    batch_sizes = [1] if remote else a.batch_size
    experiments = []
    if a.append and (a.output/"results.json").exists():
        experiments = json.loads((a.output/"results.json").read_text(encoding="utf-8"))["experiments"]
    failures = 0
    for precision, cache in itertools.product(a.precision, caches):
        backend = None
        base = {"backend": a.backend, "model": a.model, "precision": precision, "kv_cache": cache, "device_requested": a.device,
                "synthetic": a.backend=="mock", "precision_control": "user-labelled-server/export" if remote or a.backend=="onnx" else "backend-configured"}
        try:
            if a.backend=="mock":
                backend = MockBackend()
            elif remote:
                backend = ServerBackend(a.backend, a.url, a.model, a.tokenizer, os.environ.get("LLM_API_KEY"), offline=a.offline)
            else:
                backend = LocalBackend(a.model, precision, a.device, cache=="on", a.backend, a.max_context, a.offline)
                base["actual_device"] = backend.device
            score, quality = (None, []) if a.skip_accuracy or a.backend=="mock" else accuracy(backend)
            for concurrency, batch, repeat in itertools.product(a.concurrency, batch_sizes, range(1, a.repeats+1)):
                row_base = {**base, "repeat": repeat, "concurrency": concurrency, "batch_size": batch if not remote else None, "accuracy_pct": score, "accuracy_n": len(quality)}
                try:
                    stats, samples = run_workload(backend, concurrency, batch, a.batch_wait_ms, a.requests, a.max_tokens, a.warmup, a.gpu_index, a.prompt_repeats)
                    summary = {**row_base, **stats}
                except Exception as exc:
                    summary, samples = {**row_base, "status": "failed", "error_message": f"{type(exc).__name__}: {exc}"}, []
                experiments.append({"summary": summary, "requests": samples, "quality": quality})
                failures += summary["status"] != "ok"
                print(json.dumps(summary), flush=True)
                write_results(a.output, experiments)
        except Exception as exc:
            summary = {**base, "status": "load_or_quality_failed", "error_message": f"{type(exc).__name__}: {exc}"}
            experiments.append({"summary": summary, "requests": [], "quality": []})
            print(json.dumps(summary), file=sys.stderr, flush=True)
            failures += 1
        finally:
            if backend is not None:
                backend.close()
                del backend
            gc.collect()
            write_results(a.output, experiments)
    print(f"Results: {a.output.resolve()} ({failures} incomplete configurations)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
