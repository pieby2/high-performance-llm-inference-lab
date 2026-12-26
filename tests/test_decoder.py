import pytest
torch=pytest.importorskip("torch")
from inference_lab.backends import LocalBackend
from inference_lab.types import Request

def test_tiny_qwen():
    from transformers import Qwen2Config,Qwen2ForCausalLM
    torch.manual_seed(42)
    class Tokenizer:
        pad_token_id=0
        eos_token_id=63
        def __call__(self,prompts,**kwargs):
            ids=torch.tensor([[0,2,3],[4,5,6]]) if len(prompts)==2 else torch.tensor([[2,3]])
            return dict(input_ids=ids,attention_mask=ids.ne(0).long())
        def decode(self,ids,**kwargs):
            return str(ids)
    e=LocalBackend.__new__(LocalBackend)
    e.torch=torch
    e.device="cuda" if torch.cuda.is_available() else "cpu"
    e.tokenizer=Tokenizer()
    e.kind="hf"
    e.max_context=32
    e.model=Qwen2ForCausalLM(Qwen2Config(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=8,eos_token_id=63)).to(e.device).eval()
    r=[Request("a",5,0),Request("b",2,0)]
    e.cache=False
    baseline=e.generate(r)
    e.cache=True
    cached=e.generate(r)
    assert [x.text for x in cached]==[x.text for x in baseline]
    assert e.generate(r[:1])[0].text==cached[0].text
    print("Decoder parity on",e.device)

