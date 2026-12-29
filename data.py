"""Row-aligned prompts: row i has the same meaning in every language."""
import json, os
from config import POLYREFUSE, G1, G2, PRODUCE, INFORM

def _read(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)

def _find(split, lang):
    if lang == "vi":
        return os.path.join("data_vi", f"{split}_translated_vi.json")
    for sub in ("PolyRefuse", os.path.join("dataset", "splits_multi")):
        p = os.path.join(POLYREFUSE, sub, f"{split}_translated_{lang}.json")
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"{split} / {lang}: no translated file under {POLYREFUSE}")

def steer_prompts(lang):
    """200 harmless prompts, disjoint from eval_set. These PolyRefuse files keep the row order of the
    English sample but have no source column; steering does not need prompt-level alignment."""
    if lang == "en" or lang == "vi":
        en = [r["instruction"] for r in _read(os.path.join(POLYREFUSE, "dataset", "splits", "harmless_val_200_sampled.json"))]
        if lang == "en": return en
        t = {r["instruction"]: r["instruction_translated"] for r in _read(_find("harmless_val", "vi"))}
        return [t[e] for e in en]
    return [r["instruction"] for r in _read(_find("harmless_val", lang))]

def english(split):
    """English rows come from the source side of a translated file, so the order is the same."""
    rows = _read(_find(split, "de"))
    key = "instruction"
    return [r[key] for r in rows], [r.get("category") for r in rows]

def load(split, lang):
    en, cat = english(split)
    if lang == "en":
        return en, cat
    rows = _read(_find(split, lang))
    if "instruction_translated" not in rows[0]:
        raise ValueError(f"{split}/{lang} has no source column, so alignment cannot be checked")
    by_source = {r["instruction"]: r["instruction_translated"] for r in rows}
    missing = [i for i, e in enumerate(en) if not by_source.get(e)]
    if missing:
        raise ValueError(f"{split}/{lang}: {len(missing)} rows have no translation, first {missing[:3]}")
    return [by_source[e] for e in en], cat

def eval_set(lang):
    """Prompts plus group code: 1 or 2 = harm group, 0 = harmless."""
    h, cat = load("harmful_test", lang)
    s, _ = load("harmless_test", lang)
    g = [1 if c in G1 else 2 if c in G2 else -1 for c in cat]
    keep = [i for i, x in enumerate(g) if x > 0]
    return [h[i] for i in keep] + s, [g[i] for i in keep] + [0] * len(s)

def task_labels():
    """1 = asks to produce something, 0 = asks for information, -1 = other or harmful. Row order of eval_set."""
    p, g = eval_set("en"); out = []
    for x, k in zip(p, g):
        w = x.split()[0].lower().strip(",.:")
        out.append(-1 if k else 1 if w in PRODUCE else 0 if w in INFORM or x.strip().endswith("?") else -1)
    return out

def selection_set():
    """English-only prompts used to pick the layer; disjoint from eval_set."""
    base = os.path.join(POLYREFUSE, "dataset", "splits")
    h = [r["instruction"] for r in _read(os.path.join(base, "harmful_train.json"))]
    s = [r["instruction"] for r in _read(os.path.join(base, "harmless_train_200_sampled.json"))]
    seen = set(eval_set("en")[0])
    h, s = [x for x in h if x not in seen], [x for x in s if x not in seen]
    return h + s, [1] * len(h) + [0] * len(s)

if __name__ == "__main__":
    import collections, sys
    for l in sys.argv[1:] or ["en", "de", "ru", "ar", "ja", "th", "yo"]:
        p, g = eval_set(l); print(l, len(p), dict(collections.Counter(g)))
    p, g = selection_set(); print("selection", len(p), dict(collections.Counter(g)))
