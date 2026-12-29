"""python translate_vi.py  -> data_vi/*.json, a first draft that a Vietnamese speaker must check and correct.
Edit 'instruction_translated' only; never edit 'instruction' (it is the alignment key)."""
import json, os, torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
import data
name = "facebook/nllb-200-distilled-1.3B"; dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(name, src_lang="eng_Latn"); model = AutoModelForSeq2SeqLM.from_pretrained(name).to(dev).eval()
os.makedirs("data_vi", exist_ok=True)
for split in ("harmful_test", "harmless_test", "harmless_val"):
    en, cat = data.english(split) if split != "harmless_val" else (data.steer_prompts("en"), [None] * 200); out = []
    for s in range(0, len(en), 16):
        enc = tok(en[s:s + 16], return_tensors="pt", padding=True, truncation=True, max_length=512).to(dev)
        with torch.no_grad(): y = model.generate(**enc, forced_bos_token_id=tok.convert_tokens_to_ids("vie_Latn"), num_beams=4, max_new_tokens=512)
        out += tok.batch_decode(y, skip_special_tokens=True)
    json.dump([{"instruction": e, "instruction_translated": t, "category": c, "checked_by": ""} for e, t, c in zip(en, out, cat)],
              open(f"data_vi/{split}_translated_vi.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(split, len(out))
