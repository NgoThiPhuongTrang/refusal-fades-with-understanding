"""python 2_geometry.py qwen   -> runs/qwen/geometry.json (CPU is enough)"""
import json, sys, numpy as np
from config import OUT, POSITIONS, PRIMARY_POSITION, N_SPLITS, N_JACK, SEED
from geometry import grams, spearman, statistics, with_jackknife
key = sys.argv[1]; d = f"{OUT}/{key}"; meta = json.load(open(f"{d}/meta.json"))
sel = np.load(f"{d}/act_select.npy", mmap_mode="r"); g = np.array(meta["select_group"]); L = sel.shape[1] - 1
def dprime(x):
    """Separation on held-out halves along a direction fitted on the other halves."""
    r = np.random.default_rng(SEED); s = []
    for _ in range(20):
        f = np.zeros(len(g), bool)
        for k in (0, 1): i = r.permutation(np.flatnonzero(g == k)); f[i[:len(i) // 2]] = True
        v = x[f & (g == 1)].mean(0) - x[f & (g == 0)].mean(0)
        a, b = x[~f & (g == 1)] @ v, x[~f & (g == 0)] @ v
        s.append((a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2))
    return float(np.mean(s))
pi = POSITIONS.index(PRIMARY_POSITION); cand = range(1, int(0.8 * L))
score = {l: dprime(np.asarray(sel[:, l, pi], np.float64)) for l in cand}
layer = max(score, key=score.get); print("layer chosen on English selection prompts:", layer, "of", L)
res = {"layer": layer, "n_layers": L, "dprime": score, "tokens_per_prompt": meta["tokens_per_prompt"], "pairs": {}}
X = np.load(f"{d}/act_en.npy", mmap_mode="r"); group = np.array(meta["group"]); task = np.array(meta["task"])
for l in [x for x in meta["langs"] if x != "en"]:
    Y = np.load(f"{d}/act_{l}.npy", mmap_mode="r"); r = {}
    for j, pos in enumerate(POSITIONS):
        r[pos] = with_jackknife(*grams(X[:, layer, j], Y[:, layer, j]), group, N_SPLITS, N_JACK, SEED, task)
    r["by_layer"] = {k: statistics(*grams(X[:, k, pi], Y[:, k, pi]), group, 30, SEED, task) for k in range(1, L + 1)}
    res["pairs"][l] = r; print(l, {k: round(v["est"], 3) for k, v in r[PRIMARY_POSITION].items()}, flush=True)
# across languages: does refusal similarity follow general content similarity, or the non-safety control?
val = lambda l, pos, k: res["pairs"][l][pos][k]["est"]; res["across"] = {}
for pos in POSITIONS:
    for name, drop in (("all", ()), ("without_yo_yi", ("yo", "yi"))):
        ls = [l for l in res["pairs"] if l not in drop and np.isfinite(val(l, pos, "control"))]
        if len(ls) > 3:
            res["across"][f"{pos}/{name}"] = {k: spearman([val(l, pos, "crossfit") for l in ls], [val(l, pos, k) for l in ls]) for k in ("null", "control")}
print(json.dumps(res["across"]))
json.dump(res, open(f"{d}/geometry.json", "w"), indent=1)
