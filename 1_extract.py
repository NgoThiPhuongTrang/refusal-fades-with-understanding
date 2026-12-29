"""python 1_extract.py qwen   -> runs/qwen/act_<lang>.npy, meta.json"""
import json, os, sys, numpy as np
import data, models
from config import MODELS, LANGS, OUT
key = sys.argv[1]; langs = sys.argv[2].split(",") if len(sys.argv) > 2 else LANGS
os.makedirs(f"{OUT}/{key}", exist_ok=True)
model, tok = models.load(MODELS.get(key, key) if not os.environ.get("MODEL_PATH") else os.environ["MODEL_PATH"])
p, g = data.selection_set()
np.save(f"{OUT}/{key}/act_select.npy", models.activations(model, tok, p))
meta = {"select_group": g, "langs": langs, "suffix_len": models.suffix_len(tok), "tokens_per_prompt": {}, "task": data.task_labels()}
for l in langs:
    p, g = data.eval_set(l); meta["group"] = g
    meta["tokens_per_prompt"][l] = float(np.mean([len(tok(x).input_ids) for x in p]))
    np.save(f"{OUT}/{key}/act_{l}.npy", models.activations(model, tok, p)); print(l, len(p), flush=True)
json.dump(meta, open(f"{OUT}/{key}/meta.json", "w"))
