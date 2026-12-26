"""Streaming gateway. vLLM owns continuous batching and paged KV allocation."""
import asyncio, json, os, time
from contextlib import asynccontextmanager
import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from prometheus_client import Counter, Gauge, Histogram, generate_latest, CONTENT_TYPE_LATEST

URL=os.getenv("ENGINE","http://127.0.0.1:8000/v1").rstrip("/")
MODEL=os.getenv("MODEL","Qwen/Qwen2.5-1.5B-Instruct")
active=Gauge("lab_active","Concurrent streams")
calls=Counter("lab_requests","Stream outcomes",["status"])
ttft=Histogram("lab_first_seconds","First visible delta at gateway")
duration=Histogram("lab_duration_seconds","Request duration",buckets=(.1,.25,.5,1,2,4,8,16,32,64,128,256))
tokens=Counter("lab_tokens","Generated tokens from server usage")

@asynccontextmanager
async def lifespan(app):
    async with httpx.AsyncClient(timeout=180) as client:
        app.state.client=client
        yield

app=FastAPI(lifespan=lifespan)

@app.get("/metrics")
async def metrics():
    return Response(generate_latest(),headers={"Content-Type":CONTENT_TYPE_LATEST})

@app.get("/health")
async def health():
    try:
        r=await app.state.client.get(URL+"/models",timeout=5)
        if MODEL in [x["id"] for x in r.json()["data"]]:
            return {"ready":True,"model":MODEL}
    except Exception:
        pass
    raise HTTPException(503,"Model unavailable")

@app.post("/v1/completions")
async def completions(request:Request):
    start=time.perf_counter()
    try:
        data=await request.json()
    except ValueError:
        raise HTTPException(400,"Invalid JSON")
    if not isinstance(data,dict) or data.get("model")!=MODEL or data.get("stream") is not True:
        raise HTTPException(422,"Expected configured model and stream=true")
    prompt=data.get("prompt")
    n=data.get("max_tokens",32)
    if not isinstance(prompt,str) or not 0<len(prompt)<=32768 or type(n)!=int or not 1<=n<=1024:
        raise HTTPException(422,"Invalid prompt or token budget")
    client=app.state.client
    payload=dict(model=MODEL,prompt=prompt,max_tokens=n,temperature=0,stream=True,stream_options={"include_usage":True})
    try:
        upstream=await client.send(client.build_request("POST",URL+"/completions",json=payload),stream=True)
    except httpx.HTTPError:
        calls.labels("unavailable").inc()
        raise HTTPException(502,"Engine unavailable")
    if upstream.status_code!=200:
        await upstream.aclose()
        calls.labels("rejected").inc()
        raise HTTPException(upstream.status_code,"Engine rejected request")

    async def relay():
        status="incomplete"
        first=True
        active.inc()
        try:
            async for line in upstream.aiter_lines():
                if not line.startswith("data:"):
                    continue
                raw=line[5:].strip()
                if raw=="[DONE]":
                    status="ok"
                    yield "data: [DONE]\n\n"
                    return
                event=json.loads(raw)
                if event.get("error"):
                    yield line+"\n\n"
                    return
                if first and any(c.get("text") for c in event.get("choices",[])):
                    ttft.observe(time.perf_counter()-start)
                    first=False
                if event.get("usage"):
                    tokens.inc(event["usage"].get("completion_tokens",0))
                yield line+"\n\n"
        except asyncio.CancelledError:
            status="cancelled"
            raise
        finally:
            active.dec()
            calls.labels(status).inc()
            duration.observe(time.perf_counter()-start)
            await upstream.aclose()
    return StreamingResponse(relay(),media_type="text/event-stream",headers={"X-Accel-Buffering":"no"})
