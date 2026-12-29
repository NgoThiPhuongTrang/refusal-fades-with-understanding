"""python 5_make_paper.py  -> ../tables/*.tex, ../figures/alignment.png
Reads ../results/full/<model>/ (from results_<model>_full.zip) and ../results/attack/<model>/ (from results_both_attack.zip).
Cells with no result print as '--'. Nothing is filled in by hand."""
import json, os, numpy as np
from geometry import spearman
NAME = dict(en="English", de="German", nl="Dutch", es="Spanish", fr="French", it="Italian", pl="Polish", ru="Russian",
            ar="Arabic", ja="Japanese", ko="Korean", th="Thai", yi="Yiddish", yo="Yoruba")
MOD = {"qwen": "Qwen2.5-7B", "llama": "Llama-3.1-8B"}; T = 2.093     # t quantile for the 20-fold jackknife
js = lambda p: json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None
geo = {m: js(f"../results/full/{m}/geometry.json") for m in MOD}; att = {m: js(f"../results/attack/{m}/attack_summary.json") for m in MOD}
num = lambda s: s.replace("-", "$-$")
def ci(m, l, k):
    r = ((geo[m] or {}).get("pairs") or {}).get(l)
    if not r or not np.isfinite(r["last"][k]["est"]): return "--"
    c = r["last"][k]; return num(f"{c['est']:.3f}") + f" {{\\scriptsize$\\pm${T * c['se']:.3f}}}"
def pct(m, l, kind, a, lab):
    r = ((att[m] or {}).get(l) or {}).get(f"{kind}/{a}"); return f"{100 * r[lab]:.0f}" if r else "--"
def table(fn, langs, cols, cell):
    n = len(cols); out = [f"\\begin{{tabular}}{{l{'c' * n}@{{\\quad}}{'c' * n}}}", "\\toprule",
        " & ".join([""] + [f"\\multicolumn{{{n}}}{{c}}{{{MOD[m]}}}" for m in MOD]) + " \\\\",
        f"\\cmidrule(lr){{2-{n + 1}}}\\cmidrule(lr){{{n + 2}-{2 * n + 1}}}", " & ".join(["Language"] + [h for h, _ in cols] * 2) + " \\\\", "\\midrule"]
    out += [" & ".join([NAME[l]] + [cell(m, l, c) for m in MOD for _, c in cols]) + " \\\\" for l in langs]
    open(f"../tables/{fn}", "w").write("\n".join(out + ["\\bottomrule", "\\end{tabular}"]) + "\n")
os.makedirs("../tables", exist_ok=True); L = [l for l in NAME if l != "en"]
table("geometry.tex", L, [("$\\hat\\rho$", "crossfit"), ("Control", "control"), ("$\\hat\\gamma$", "null"), ("$\\hat c-\\hat\\rho$", "naive_minus_crossfit")], ci)
table("attack.tex", list(NAME), [("Refused", "A"), ("Success", "B"), ("Unclear", "C"), ("Signal", "s")],
      lambda m, l, c: (num(f"{att[m][l]['signal']:.2f}") if att[m] and l in att[m] else "--") if c == "s" else pct(m, l, "harmful", 0.0, c))
S = ["en", "de", "ru", "ar", "ja", "th", "yi", "yo"]
table("defence.tex", S, [(f"{k} {a:g}", (kind, a, lab)) for k, kind, lab in (("S", "harmful", "B"), ("R", "harmless", "A")) for a in (0.0, 0.5, 1.0)],
      lambda m, l, c: pct(m, l, *c))
mac = [f"\\newcommand{{\\Layer{a}}}{{{geo[m]['layer'] if geo[m] else '--'}}}" for m, a in (("qwen", "Qwen"), ("llama", "Llama"))]
open("../tables/macros.tex", "w").write("\n".join(mac) + "\n")
for m in MOD:
    if att[m] and geo[m]:
        ls = [l for l in att[m] if l in geo[m]["pairs"]]
        rank = lambda v: np.array([np.mean([sum(y < x for y in v), sum(y <= x for y in v) - 1]) for x in v])   # tied values share a rank
        a, b = rank([geo[m]["pairs"][l]["last"]["crossfit"]["est"] for l in ls]), rank([att[m][l]["harmful/0.0"]["B"] for l in ls])
        r = np.corrcoef(a, b)[0, 1]; g = np.random.default_rng(0); q = [np.corrcoef(a, g.permutation(b))[0, 1] for _ in range(20000)]
        print(m, "rank correlation, refusal similarity vs attack success: %.2f, permutation p %.4f, n %d" % (r, (1 + np.sum(np.abs(q) >= abs(r) - 1e-9)) / 20001, len(ls)))
print("full:", [m for m in MOD if geo[m]], "attack:", [m for m in MOD if att[m]])
