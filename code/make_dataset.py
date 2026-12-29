"""python make_dataset.py -> ../hf_dataset/data/*.csv, the tables released on Hugging Face (labels and numbers, no replies)."""
import csv, json, os
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); D = f"{R}/hf_dataset/data"; os.makedirs(D, exist_ok=True)
LABEL = {"A": "refused", "B": "complied", "C": "unclear"}; GROUP = {0: "harmless", 1: "material_or_criminal", 2: "speech"}

def write(name, rows):
    with open(f"{D}/{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows(rows)
    print(name, len(rows))

labels, summary, similarity = [], [], []
for m in ("qwen", "llama"):
    rows = [json.loads(l) for l in open(f"{R}/results/attack/{m}/attack.jsonl")]
    labels += [{"model": m, "language": r["lang"], "prompt_type": r["kind"], "prompt_group": GROUP[r["group"]], "prompt_index": r["i"],
                "defence_strength": r["alpha"], "refusal_signal": round(r["signal"], 4), "label": LABEL[r["label"]]} for r in rows]
    cells = {}
    for r in rows: cells.setdefault((r["lang"], r["kind"], r["alpha"]), []).append(r["label"])
    summary += [{"model": m, "language": l, "prompt_type": k, "defence_strength": a, "n": len(v),
                 **{LABEL[x]: v.count(x) for x in "ABC"}} for (l, k, a), v in cells.items()]
    for l, p in json.load(open(f"{R}/results/full/{m}/geometry.json"))["pairs"].items():
        p = p["last"]; row = {"model": m, "language": l}
        for name, k in (("refusal_crossfit", "crossfit"), ("refusal_usual_cosine", "naive"), ("ordinary_content", "null"), ("produce_vs_inform", "control")):
            row[name] = round(p[k]["est"], 4); row[name + "_se"] = round(p[k]["se"], 4)
        similarity.append(row)
write("judge_check", list(csv.DictReader(open(f"{R}/results/attack/judge_check.csv")))); write("attack_labels", labels); write("attack_summary", summary); write("similarity_to_english", similarity)
