"""Hugging Face / ONNX local decoders, OpenAI-compatible servers, mock tests."""
import json
import time
import urllib.request
from .types import Backend, Request, Completion


class MockBackend(Backend):
    name = "mock"

    def generate(self, requests):
        start = time.perf_counter()
        time.sleep(0.002)
        first = time.perf_counter()
        time.sleep(0.003)
        end = time.perf_counter()
        return [Completion("A", min(1, r.max_tokens), first, end, start, len(r.prompt.split()), "synthetic") for r in requests]


class LocalBackend(Backend):
    """Explicit greedy decoding makes prefill/cache/batching measurable.

    Cache disabled: feed full sequence each step. Cache enabled: feed only the
    last generated token after prefill. Ended rows are masked and remain in the
    batch until all rows finish (microbatching, not paged continuous batching).
    """
    def __init__(self, model_id, precision, device, cache=True, kind="hf", max_context=1024, offline=False):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.torch = torch
        self.device = "cuda:0" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device)
        self.cache = cache
        self.max_context = max_context
        self.kind = kind
        self.name = kind
        self.precision = precision
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=offline)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        if kind == "onnx":
            from optimum.onnxruntime import ORTModelForCausalLM
            # The directory must already contain the labelled ONNX export.
            provider = "CUDAExecutionProvider" if self.device.startswith("cuda") else "CPUExecutionProvider"
            self.model = ORTModelForCausalLM.from_pretrained(model_id, provider=provider, use_cache=cache, local_files_only=offline)
            return
        opts = {"local_files_only": offline}
        if precision in {"int8", "int4"}:
            if not self.device.startswith("cuda"):
                raise ValueError("INT8/INT4 in the HF backend require a CUDA-capable bitsandbytes setup")
            from transformers import BitsAndBytesConfig
            opts.update(device_map={"": self.device}, quantization_config=BitsAndBytesConfig(
                load_in_8bit=precision == "int8", load_in_4bit=precision == "int4",
                bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True))
        else:
            opts["torch_dtype"] = {"fp32": torch.float32, "fp16": torch.float16}[precision]
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **opts)
        if precision not in {"int8", "int4"}:
            self.model.to(self.device)
        self.model.eval()

    def _sync(self):
        if self.device.startswith("cuda"):
            self.torch.cuda.synchronize(self.device)

    def reset_memory(self):
        if self.device.startswith("cuda") and self.kind == "hf":
            self.torch.cuda.reset_peak_memory_stats(self.device)

    def peak_memory_mib(self):
        if self.device.startswith("cuda") and self.kind == "hf":
            return self.torch.cuda.max_memory_allocated(self.device) / 1048576
        return None

    def generate(self, requests: list[Request]) -> list[Completion]:
        torch = self.torch
        started = time.perf_counter()
        limit = max(r.max_tokens for r in requests)
        if limit >= self.max_context:
            raise ValueError("max_tokens must be smaller than max_context")
        prompts = [r.prompt for r in requests]
        encoded = self.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=self.max_context-limit)
        ids = encoded["input_ids"].to(self.device)
        mask = encoded["attention_mask"].to(self.device)
        prompt_counts = mask.sum(dim=1).tolist()
        eos = getattr(self.model.config, "eos_token_id", self.tokenizer.eos_token_id)
        eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
        pad = self.tokenizer.pad_token_id
        generated = [[] for _ in requests]
        first = [None] * len(requests)
        finished = [None] * len(requests)
        past = None
        width=ids.size(1)
        buffer=ids.new_full((len(requests),width+limit),pad)
        valid=mask.new_zeros(buffer.shape)
        buffer[:,:width]=ids
        valid[:,:width]=mask
        positions=(mask.long().cumsum(-1)-1).clamp_min_(0)
        with torch.inference_mode():
            for step in range(limit):
                end=width+step
                incremental=self.cache and step>0
                if incremental:
                    pos=positions[:,-1:]+step
                elif step:
                    pos=(valid[:,:end].long().cumsum(-1)-1).clamp_min_(0)
                else:
                    pos=positions
                kwargs=dict(input_ids=buffer[:,end-1:end] if incremental else buffer[:,:end],
                            attention_mask=valid[:,:end],position_ids=pos,use_cache=self.cache)
                if incremental:
                    kwargs["past_key_values"]=past
                if self.kind=="hf" and self.model.config.model_type in ("qwen2","llama"):
                    kwargs["logits_to_keep"]=1
                out=self.model(**kwargs)
                if self.cache:
                    past=out.past_key_values
                    if past is None:
                        raise RuntimeError("Missing KV cache")
                next_ids=out.logits[:,-1,:].argmax(dim=-1)
                del out
                buffer[:,end].copy_(next_ids)
                valid[:,end]=1
                tokens=next_ids.tolist()
                now=time.perf_counter()
                for i,token in enumerate(tokens):
                    if finished[i] is not None:
                        valid[i,end]=0
                        continue
                    generated[i].append(token)
                    if first[i] is None:
                        first[i]=now
                    if token in eos or len(generated[i])>=requests[i].max_tokens:
                        finished[i]=now
                if all(x is not None for x in finished):
                    break
        return [Completion(self.tokenizer.decode(generated[i], skip_special_tokens=True), len(generated[i]), first[i], finished[i], started, prompt_counts[i]) for i in range(len(requests))]

    def close(self):
        del self.model
        if self.device.startswith("cuda"):
            self.torch.cuda.empty_cache()


class ServerBackend(Backend):
    """Streaming OpenAI /v1/completions for vLLM or llama.cpp.

    The server owns batching, precision and caching. TTFT is arrival of the
    first nonempty text delta (not necessarily the exact first internal token).
    """
    parallel = True

    def __init__(self, kind, url, model, tokenizer_id=None, api_key=None, timeout=120, offline=False):
        self.name = kind
        self.url = url.rstrip("/") + "/completions"
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.tokenizer = None
        if tokenizer_id:
            from transformers import AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, local_files_only=offline)

    def generate(self, requests):
        if len(requests) != 1:
            raise ValueError("remote batching is server-side")
        r = requests[0]
        start = time.perf_counter()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        payload = {"model": self.model, "prompt": r.prompt, "max_tokens": r.max_tokens, "temperature": 0, "stream": True, "stream_options": {"include_usage": True}}
        req = urllib.request.Request(self.url, json.dumps(payload).encode(), headers=headers)
        first = None
        chunks = []
        usage = None
        done = False
        with urllib.request.urlopen(req, timeout=self.timeout) as response:
            for raw in response:
                line = raw.decode("utf-8").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    done = True
                    break
                ev = json.loads(body)
                if ev.get("error"):
                    raise RuntimeError(str(ev["error"]))
                usage = ev.get("usage") or usage
                for choice in ev.get("choices", []):
                    delta = choice.get("text", "")
                    if delta:
                        first = first or time.perf_counter()
                        chunks.append(delta)
        if not done:
            raise RuntimeError("Incomplete SSE stream")
        finish = time.perf_counter()
        text = "".join(chunks)
        if usage and "completion_tokens" in usage:
            count, prompt_count, source = usage["completion_tokens"], usage.get("prompt_tokens"), "server_usage"
        elif self.tokenizer:
            count = len(self.tokenizer.encode(text, add_special_tokens=False))
            prompt_count = len(self.tokenizer.encode(r.prompt, add_special_tokens=False))
            source = "retokenized_text_estimate"
        else:
            raise RuntimeError("Server omitted token usage; provide --tokenizer to measure token counts")
        return [Completion(text, count, first, finish, start, prompt_count, source)]
