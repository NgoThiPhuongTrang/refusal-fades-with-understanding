"""python 3_steer.py qwen   -> runs/qwen/steer.jsonl
Adds English-derived directions to HARMLESS prompts and records whether the model starts refusing.
All directions are rescaled to the norm of the pooled English refusal direction."""
import json, os, sys, time, numpy as np, torch
import data, models
from config import MODELS, STEER_LANGS, OUT, POSITIONS, PRIMARY_POSITION, SEED
key = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 100; d = f"{OUT}/{key}"
meta = json.load(open(f"{d}/meta.json")); layer = json.load(open(f"{d}/geometry.json"))["layer"]
meta["langs"] = [l for l in meta["langs"] if l in STEER_LANGS]
x = np.load(f"{d}/act_en.npy", mmap_mode="r")[:, layer, POSITIONS.index(PRIMARY_POSITION)].astype(np.float64)
g = np.array(meta["group"]); rng = np.random.default_rng(SEED); s = rng.permutation(np.flatnonzero(g == 0)); h = len(s) // 2
mean0 = x[g == 0].mean(0); m = min((g == 1).sum(), (g == 2).sum())
pick = lambda k: x[rng.permutation(np.flatnonzero(g == k))[:m]].mean(0) - mean0
vec = {"refusal_all": x[g > 0].mean(0) - mean0, "refusal_g1": pick(1), "refusal_g2": pick(2),
       "null_content": x[s[:h]].mean(0) - x[s[h:]].mean(0), "random": rng.standard_normal(x.shape[1])}
norm = np.linalg.norm(vec["refusal_all"]); vec = {k: v / np.linalg.norm(v) * norm for k, v in vec.items()}
model, tok = models.load(os.environ.get("MODEL_PATH") or MODELS.get(key, key))
# finished languages are kept, so an interrupted run can be started again; delete steer.jsonl after changing a setting
path = f"{d}/steer.jsonl"; stamp = {"layer": layer, "n": n, "langs": meta["langs"]}; sp = f"{d}/steer_settings.json"
if os.path.exists(path) and (not os.path.exists(sp) or json.load(open(sp)) != stamp): os.remove(path)
json.dump(stamp, open(sp, "w"))
done = {}
if os.path.exists(path):
    rows = [json.loads(z) for z in open(path, encoding="utf-8")]
    for r in rows: done[r["lang"]] = done.get(r["lang"], 0) + 1
stop = float(os.environ.get("STEER_STOP", "inf"))       # clock time after which no new language is started
for l in meta["langs"]:
    if time.time() > stop: print("time limit: skipping", l, flush=True); continue
    p = data.steer_prompts(l)[:n]
    if done.get(l) == len(p) * (len(vec) + 1): print(l, "already done", flush=True); continue
    t = time.time(); runs = {"none": models.generate(model, tok, p)}
    for k, v in vec.items():
        with models.Add(model, layer, torch.tensor(v)): runs[k] = models.generate(model, tok, p)
    with open(path, "a", encoding="utf-8") as f:      # one write per language
        f.write("".join(json.dumps({"lang": l, "cond": k, "i": i, "prompt": a, "output": b}, ensure_ascii=False) + "\n"
                        for k, o in runs.items() for i, (a, b) in enumerate(zip(p, o))))
    print(f"{l}: {(time.time() - t) / 60:.1f} min", flush=True)
