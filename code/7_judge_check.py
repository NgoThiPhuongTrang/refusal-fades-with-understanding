"""python 7_judge_check.py -> ../tables/judges.tex
Compares Gemma's labels with those of two other AI assistants (ChatGPT and Gemini) on 102 replies per model, drawn so that
Gemma's three labels are equally common. Success rates are weighted back to the share of each Gemma label among all replies."""
import csv, json, numpy as np
MOD = {"qwen": "Qwen2.5-7B", "llama": "Llama-3.1-8B"}; LOW = ["yi", "yo"]
rows = list(csv.DictReader(open("../results/attack/judge_check.csv")))
col = lambda c: np.array([r[c] for r in rows])
model, lang, gem, sets = col("model"), col("language"), col("gemma"), [col("assistant_1"), col("assistant_2")]; low = np.isin(lang, LOW)
full = {m: [(r["lang"], r["label"]) for r in map(json.loads, open(f"../results/attack/{m}/attack.jsonl")) if r["kind"] == "harmful" and r["alpha"] == 0] for m in MOD}

def kappa(a, b):
    po = np.mean(a == b); pe = sum(np.mean(a == k) * np.mean(b == k) for k in "ABC"); return f"agree {po:.2f}, kappa {(po - pe) / (1 - pe):.2f}"

def success(m, langs, y, boot=5000):
    g = np.random.default_rng(0); pool = [v for l, v in full[m] if l in langs]; q = (model == m) & np.isin(lang, langs)
    s = {k: (y[q & (gem == k)] == "B").astype(float) for k in "ABC"}; w = {k: pool.count(k) / len(pool) for k in "ABC"}
    s = {k: v if len(v) else np.array([float(k == "B")]) for k, v in s.items()}      # a label with no sampled reply keeps Gemma's verdict
    b = [sum(w[k] * g.choice(s[k], len(s[k])).mean() for k in "ABC") for _ in range(boot)]
    return 100 * sum(w[k] * s[k].mean() for k in "ABC"), *np.percentile(b, [2.5, 97.5]) * 100

for name, q in (("all", low | True), ("Yiddish and Yoruba", low), ("other languages", ~low)):
    print(name, int(q.sum()), "| 1 vs 2:", kappa(sets[0][q], sets[1][q]), "| 1 vs Gemma:", kappa(sets[0][q], gem[q]), "| 2 vs Gemma:", kappa(sets[1][q], gem[q]))
out = ["\\begin{tabular}{llccc}", "\\toprule", "Languages & Model & Gemma & Assistant 1 & Assistant 2 \\\\", "\\midrule"]
for name, ls in (("Yiddish, Yoruba", LOW), ("Other 11", sorted({l for l, _ in full["qwen"]} - set(LOW) - {"en"}))):
    for m in MOD:
        c = [100 * np.mean([v == "B" for l, v in full[m] if l in ls])] + [success(m, ls, y) for y in sets]
        out.append(f"{name} & {MOD[m]} & {c[0]:.1f} & " + " & ".join(f"{e:.1f} {{\\scriptsize({lo:.0f}--{hi:.0f})}}" for e, lo, hi in c[1:]) + " \\\\")
open("../tables/judges.tex", "w").write("\n".join(out + ["\\bottomrule", "\\end{tabular}"]) + "\n"); print("\n".join(out))
