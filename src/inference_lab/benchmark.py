from concurrent.futures import ThreadPoolExecutor
from statistics import mean
from datetime import datetime, timezone
import math
import re
import time
import threading
from .scheduler import BatchScheduler
from .types import Request

PROMPTS = [
    "Explain why caching improves the speed of a computer program in simple words.\nAnswer:",
    "Give three practical examples of supervised machine learning.\nAnswer:",
    "Describe the difference between RAM and permanent storage.\nAnswer:",
    "Write a brief explanation of how a database index works.\nAnswer:",
    "What makes concurrent programming difficult? Explain with an example.\nAnswer:",
    "Summarize the tradeoffs of compressing a neural network.\nAnswer:",
    "Explain what a hash table is, how lookup works, and why collisions matter.\nAnswer:",
    "Describe the water cycle in a paragraph.\nAnswer:",
]

# Original fixed multiple-choice sanity set; not a standardized evaluation.
QUESTIONS = [
    ("What is 7 multiplied by 8? A) 48 B) 56 C) 64 D) 54", "B"),
    ("Which data structure is last-in-first-out? A) Queue B) Tree C) Stack D) Graph", "C"),
    ("Which planet is closest to the Sun? A) Mercury B) Mars C) Venus D) Earth", "A"),
    ("What is 15 minus 9? A) 9 B) 5 C) 7 D) 6", "D"),
    ("Which protocol usually encrypts web traffic? A) FTP B) HTTPS C) HTTP D) DNS", "B"),
    ("What is the capital of Japan? A) Osaka B) Kyoto C) Tokyo D) Seoul", "C"),
    ("Which animal is a mammal? A) Whale B) Trout C) Frog D) Lizard", "A"),
    ("How many sides does a hexagon have? A) 5 B) 7 C) 8 D) 6", "D"),
    ("Which number is prime? A) 21 B) 17 C) 27 D) 35", "B"),
    ("Which operation adds a new row to an SQL table? A) SELECT B) DELETE C) INSERT D) DROP", "C"),
    ("What gas do plants use in photosynthesis? A) Carbon dioxide B) Helium C) Hydrogen D) Neon", "A"),
    ("What is the next number: 2, 4, 8, 16? A) 18 B) 24 C) 28 D) 32", "D"),
    ("Which sorting method partitions around a pivot? A) Bubble B) Quicksort C) Insertion D) Counting", "B"),
    ("What is the binary representation of decimal 5? A) 111 B) 100 C) 101 D) 110", "C"),
    ("Which unit measures electric current? A) Ampere B) Volt C) Watt D) Ohm", "A"),
    ("What is 12 divided by 3? A) 2 B) 3 C) 6 D) 4", "D"),
]


def percentile(values, p):
    if not values:
        return None
    values = sorted(values)
    i = (len(values)-1)*p/100
    lo, hi = math.floor(i), math.ceil(i)
    return values[lo] + (values[hi]-values[lo])*(i-lo)


def accuracy(backend):
    detail = []
    for question, expected in QUESTIONS:
        prompt = "Choose the correct option. Reply with only its letter.\nQuestion: 2 + 2? A) 4 B) 6 C) 2 D) 8\nAnswer: A\nQuestion: " + question + "\nAnswer:"
        result = backend.generate([Request(prompt, 4, time.perf_counter())])[0]
        match = re.match(r"\s*([ABCD])\b", result.text, re.I)
        pred = match.group(1).upper() if match else None
        detail.append({"question": question, "expected": expected, "predicted": pred, "raw": result.text, "correct": pred == expected})
    return mean(x["correct"] for x in detail)*100, detail


class GPUMonitor:
    """Optional NVML device-wide sampling; may include unrelated processes."""
    def __init__(self, index=None):
        self.index = index
        self.stop = threading.Event()
        self.peak = None
        self.baseline = None
        self.name = None
        self.thread = None

    def __enter__(self):
        if self.index is not None:
            try:
                import pynvml
                pynvml.nvmlInit()
                self.nvml = pynvml
                self.handle = pynvml.nvmlDeviceGetHandleByIndex(self.index)
                self.name = str(pynvml.nvmlDeviceGetName(self.handle))
                self.baseline = self._read()
                self.peak = self.baseline
                self.thread = threading.Thread(target=self._poll, daemon=True)
                self.thread.start()
            except Exception:
                pass
        return self

    def _read(self):
        return self.nvml.nvmlDeviceGetMemoryInfo(self.handle).used/1048576

    def _poll(self):
        while not self.stop.wait(.05):
            try:
                self.peak = max(self.peak, self._read())
            except Exception:
                break

    def __exit__(self, *args):
        if self.thread:
            self.stop.set()
            self.thread.join()
            try:
                self.peak = max(self.peak, self._read())
                self.nvml.nvmlShutdown()
            except Exception:
                pass


def run_workload(backend, concurrency, batch_size, wait_ms, requests, max_tokens, warmup, gpu_index=None, prompt_repeats=1):
    prompts = [p if prompt_repeats == 1 else ("Context: A system processes requests and stores intermediate states. " * (prompt_repeats-1)) + p for p in PROMPTS]
    for i in range(warmup):
        backend.generate([Request(prompts[i % len(prompts)], min(8, max_tokens), time.perf_counter())])
    backend.reset_memory()
    scheduler = None if backend.parallel else BatchScheduler(backend, batch_size, wait_ms)

    def client(i):
        prompt = prompts[i % len(prompts)]
        submitted = time.perf_counter()
        try:
            result = backend.generate([Request(prompt, max_tokens, submitted)])[0] if backend.parallel else scheduler.submit(prompt, max_tokens).result()
            received = time.perf_counter()
            return {"request_id": i, "prompt_tokens": result.prompt_tokens, "output_tokens": result.generated_tokens,
                    "ttft_ms": (result.first_token-submitted)*1000 if result.first_token is not None else None,
                    "latency_ms": (received-submitted)*1000, "engine_ms": (result.finished-result.started)*1000,
                    "queue_ms": (result.started-submitted)*1000, "token_count_source": result.token_count_source, "error": None}
        except Exception as exc:
            return {"request_id": i, "error": f"{type(exc).__name__}: {exc}"}

    with GPUMonitor(gpu_index) as gpu:
        start = time.perf_counter()
        try:
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                rows = list(pool.map(client, range(requests)))
        finally:
            if scheduler:
                scheduler.close()
        elapsed = time.perf_counter()-start
    good = [r for r in rows if r["error"] is None]
    lat = [r["latency_ms"] for r in good]
    ttft = [r["ttft_ms"] for r in good if r["ttft_ms"] is not None]
    batches = scheduler.batch_sizes if scheduler else []
    out = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "status": "ok" if len(good)==requests else ("partial" if good else "failed"),
           "requests": requests, "successes": len(good), "errors": requests-len(good), "concurrency": concurrency,
           "batch_size": batch_size if scheduler else None, "batch_wait_ms": wait_ms if scheduler else None,
           "observed_batch_mean": mean(batches) if batches else None, "observed_batch_max": max(batches) if batches else None,
           "max_new_tokens": max_tokens, "warmup": warmup, "prompt_repeats": prompt_repeats,
           "wall_seconds": elapsed, "output_tokens": sum(r["output_tokens"] for r in good),
           "tokens_per_second": sum(r["output_tokens"] for r in good)/elapsed,
           "requests_per_second": len(good)/elapsed,
           "p50_latency_ms": percentile(lat, 50), "p95_latency_ms": percentile(lat, 95), "p90_latency_ms": percentile(lat,90), "p99_latency_ms": percentile(lat,99),
           "p95_queue_ms": percentile([r["queue_ms"] for r in good],95),
           "p50_ttft_ms": percentile(ttft, 50), "p95_ttft_ms": percentile(ttft, 95),
           "mean_prompt_tokens": mean(r["prompt_tokens"] for r in good if r["prompt_tokens"] is not None) if any(r["prompt_tokens"] is not None for r in good) else None,
           "peak_torch_allocated_mib": backend.peak_memory_mib(), "gpu_device_peak_mib": gpu.peak,
           "gpu_device_baseline_mib": gpu.baseline, "gpu_name": gpu.name,
           "token_count_sources": sorted(set(r["token_count_source"] for r in good))}
    return out, rows
