"""Run from the repository root. Separate output directories keep workloads distinct."""
import argparse, csv, json, random, statistics, subprocess, sys, time
from pathlib import Path
from inference_lab.backends import LocalBackend
from inference_lab.types import Request
from inference_lab.benchmark import percentile

def interval(values):
    if len(values)<3:
        return None,None
    rng=random.Random(42)
    samples=[statistics.mean(rng.choices(values,k=len(values))) for _ in range(2000)]
    return percentile(samples,2.5),percentile(samples,97.5)

def report(root):
    rows=[]
    for path in root.glob("*/results.json"):
        groups={}
        for exp in json.loads(path.read_text(encoding="utf8"))["experiments"]:
            r=exp["summary"]
            key=tuple(r.get(k) for k in ("model","backend","precision","kv_cache","concurrency","batch_size","max_new_tokens","prompt_repeats"))
            groups.setdefault(key,[]).append(r)
        for key,runs in groups.items():
            good=[r for r in runs if r["status"]=="ok"]
            for metric in ["tokens_per_second","p50_ttft_ms","p95_latency_ms","p99_latency_ms","peak_torch_allocated_mib"]:
                values=[r[metric] for r in good if r.get(metric)!=None]
                rows.append([path.parent.name,*key,metric,len(values),len(runs)-len(good),statistics.mean(values) if values else None,*interval(values)])
    with (root/"intervals.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow("workload model backend precision cache concurrency batch tokens context_repeats metric trials failures mean lower95 upper95".split())
        w.writerows(rows)

def profile(a,root):
    import torch
    engine=LocalBackend(a.model,a.precision,"cuda")
    req=[Request("Describe how attention works.",16,0)]*4
    engine.generate(req)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],record_shapes=True,profile_memory=True) as prof:
        with torch.profiler.record_function("batch_decode"):
            engine.generate(req)
    prof.export_chrome_trace(str(root/(a.precision+".trace.json")))
    table=prof.key_averages().table(sort_by="self_cuda_time_total",row_limit=30)
    print(table)
    (root/(a.precision+".txt")).write_text(table,encoding="utf8")
    engine.close()

def quality(a,root):
    import lm_eval
    from lm_eval.models.huggingface import HFLM
    engine=LocalBackend(a.model,a.precision,"cuda")
    model=HFLM(pretrained=engine.model,tokenizer=engine.tokenizer,batch_size=1,device="cuda:0")
    for task in a.tasks:
        result=lm_eval.simple_evaluate(model=model,tasks=[task],limit=a.limit,num_fewshot=0,random_seed=42,log_samples=True)
        (root/(a.precision+"-"+task+".json")).write_text(json.dumps(result,default=str),encoding="utf8")
        print(result["results"])
    engine.close()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["quick","full","profile","quality","report"])
    p.add_argument("--model",default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--precision",default="fp16")
    p.add_argument("--backend",default="hf")
    p.add_argument("--url",default="http://127.0.0.1:8100/v1")
    p.add_argument("--root",type=Path,default=Path("results/study"))
    p.add_argument("--tasks",nargs="+",default=["arc_challenge","hellaswag","gsm8k","wikitext","mmlu"])
    p.add_argument("--limit",type=int,default=500)
    a=p.parse_args()
    root=a.root
    root.mkdir(exist_ok=True,parents=True)
    if a.mode=="report": return report(root)
    if a.mode=="profile": return profile(a,root)
    if a.mode=="quality": return quality(a,root)
    full=a.mode=="full"
    failed=[]
    for length in ([32,128,256] if full else [32]):
        for context in ([1,16] if full else [1]):
            label=f"{a.mode}-{a.model.split('/')[-1]}-{a.backend}-{a.precision}-{length}-{context}"
            cmd=[sys.executable,"-m","inference_lab.cli","--backend",a.backend,"--model",a.model,"--precision",a.precision,"--url",a.url,"--requests","100" if full else "12","--repeats","5" if full else "1","--max-tokens",str(length),"--prompt-repeats",str(context),"--gpu-index","0","--output",str(root/label),"--concurrency",*(["1","4","8","16","32"] if full else ["1","8"]),"--batch-size","1","8"]
            if a.backend=="hf" and full: cmd.extend(["--cache","on","off"])
            if subprocess.run(cmd).returncode: failed.append(label)
            report(root)
    if failed: raise SystemExit("Incomplete runs: "+str(failed))

if __name__=="__main__": main()

