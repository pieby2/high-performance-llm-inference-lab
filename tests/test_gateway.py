import httpx
from fastapi.testclient import TestClient
from gateway import app,MODEL
from inference_lab.backends import ServerBackend
from inference_lab.types import Request
from io import BytesIO
import pytest

stream=b'data: {"choices":[{"text":"hello"}]}\n\ndata: {"usage":{"completion_tokens":1},"choices":[]}\n\ndata: [DONE]\n\n'

def test_stream(monkeypatch):
    with TestClient(app) as c:
        async def send(*args,**kwargs):
            return httpx.Response(200,content=stream)
        monkeypatch.setattr(app.state.client,"send",send)
        assert c.post("/v1/completions",json={}).status_code==422
        r=c.post("/v1/completions",json=dict(model=MODEL,prompt="test",stream=True))
        assert r.content==stream
        assert "lab_tokens_total 1.0" in c.get("/metrics").text

def test_truncation(monkeypatch):
    engine=ServerBackend("vllm","http://localhost/v1",MODEL)
    for data in [stream,stream[:-15]]:
        monkeypatch.setattr("urllib.request.urlopen",lambda *a,**k:BytesIO(data))
        if data==stream:
            assert engine.generate([Request("x",4,0)])[0].text=="hello"
        else:
            with pytest.raises(RuntimeError):
                engine.generate([Request("x",4,0)])

