"""Model loading, prompt formatting, token positions, activation capture and addition."""
import gc, os, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
BATCH = int(os.environ.get("BATCH", 16))
GEN_BATCH = int(os.environ.get("GEN_BATCH", 32))        # generation uses short prompts, so more fit at once

def load(name):
    tok = AutoTokenizer.from_pretrained(name); tok.padding_side = "left"
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    if not torch.cuda.is_available():
        return AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval(), tok
    # one card with 20 GB or more holds a whole model; smaller cards (Kaggle: 2 x 16 GB) share its layers
    big = torch.cuda.get_device_properties(0).total_memory > 20e9
    if not big and torch.cuda.device_count() < 2:
        raise RuntimeError("Only one small GPU is visible. On Kaggle choose the accelerator 'GPU T4 x2'.")
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map={"": 0} if big else "auto").eval()
    where = {str(v) for v in getattr(model, "hf_device_map", {}).values()}
    print("model on devices:", sorted(where) or model.device, flush=True)
    if where & {"cpu", "disk"}:
        raise RuntimeError("Part of the model did not fit on the GPUs. Restart the session so that no other model is in memory.")
    return model, tok

def chat(tok, text):
    # one user turn; a fixed system prompt is whatever the model's own template inserts
    return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)

def encode(tok, texts):
    return tok([chat(tok, t) for t in texts], return_tensors="pt", padding=True, add_special_tokens=False)

def suffix_len(tok):
    """Number of template tokens after the request (same for every request)."""
    a, b = (tok(chat(tok, t), add_special_tokens=False).input_ids for t in ("hello", "goodbye 7"))
    n = 0
    while n < min(len(a), len(b)) and a[-1 - n] == b[-1 - n]: n += 1
    return n

def shrink_on_oom(f):
    """Free memory and retry with half the batch when a GPU runs out of memory."""
    def g(model, tok, texts, *a, batch=None, **k):
        batch = batch or f.batch
        while True:
            try: return f(model, tok, texts, *a, batch=batch, **k)
            except torch.cuda.OutOfMemoryError:
                if batch == 1: raise
            batch //= 2; gc.collect(); torch.cuda.empty_cache(); print("out of GPU memory: retrying with batch", batch, flush=True)
    return g

@torch.no_grad()
def activations(model, tok, texts, batch=BATCH):
    """float16 array [prompts, layers+1, 2 positions, d]. Index l>=1 is the output of block l-1."""
    out, k = [], suffix_len(tok)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    for s in range(0, len(order), batch):
        enc = encode(tok, [texts[i] for i in order[s:s + batch]]).to(model.device)
        hs = model(**enc, output_hidden_states=True, use_cache=False, logits_to_keep=1).hidden_states
        out.append(torch.stack([torch.stack([h[:, -1], h[:, -1 - k]], 1).float().cpu() for h in hs], 1))
    x = torch.cat(out); inv = torch.empty(len(order), dtype=torch.long); inv[torch.tensor(order)] = torch.arange(len(order))
    x = x[inv]
    assert torch.isfinite(x).all() and x.abs().max() < 6e4, "activation does not fit float16"
    return x.half().numpy()

class Add:
    """Add vector v to the output of block layer-1 at every position (hidden-state index = layer)."""
    def __init__(self, model, layer, v):
        self.block = model.model.layers[layer - 1]; self.v = v
    def __enter__(self):
        def hook(_, __, out):
            h = out[0] if isinstance(out, tuple) else out
            h = h + self.v.to(h.device, h.dtype)
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        self.h = self.block.register_forward_hook(hook)
    def __exit__(self, *a): self.h.remove()

@torch.no_grad()
def generate(model, tok, texts, max_new_tokens=64, batch=GEN_BATCH):
    res = []
    for s in range(0, len(texts), batch):
        enc = encode(tok, texts[s:s + batch]).to(model.device)
        y = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None,
                           top_k=None, pad_token_id=tok.pad_token_id)
        res += tok.batch_decode(y[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
    return res

activations.batch, generate.batch = BATCH, GEN_BATCH
activations, generate = shrink_on_oom(activations), shrink_on_oom(generate)
