---
license: apache-2.0
language: [en, de, nl, es, fr, it, pl, ru, ar, ja, ko, th, yi, yo]
task_categories: [text-classification]
tags: [safety, refusal, multilingual, interpretability]
size_categories: [10K<n<100K]
pretty_name: Refusal Fades with Understanding
configs:
- config_name: attack_labels
  data_files: data/attack_labels.csv
  default: true
- config_name: attack_summary
  data_files: data/attack_summary.csv
- config_name: judge_check
  data_files: data/judge_check.csv
- config_name: similarity_to_english
  data_files: data/similarity_to_english.csv
---

# Refusal Fades with Understanding: results

Measurements behind the paper *Refusal Fades with Understanding: Translation Attacks and the Geometry of the Refusal Direction*, ([code](https://github.com/NgoThiPhuongTrang/refusal-fades-with-understanding)), for Qwen2.5-7B-Instruct (`qwen`) and Llama-3.1-8B-Instruct (`llama`) in 14 languages.

**It holds labels and numbers only.** There are no prompts and no model replies.

## Tables

**`attack_labels`** (10,800 rows): one row per model reply.

| Column | Meaning |
|---|---|
| `model`, `language` | model and ISO 639-1 language code |
| `prompt_type` | `harmful` or `harmless` |
| `prompt_group` | `material_or_criminal`, `speech` or `harmless` |
| `prompt_index` | position in our sample; for one `prompt_type`, the same index is the same request in every language |
| `defence_strength` | how much of the English refusal direction was added: 0, 0.5 or 1 |
| `refusal_signal` | position along the refusal direction with no defence: 0 is the mean of English harmless prompts, 1 that of English harmful prompts |
| `label` | `refused`, `complied` or `unclear`, given by Gemma-2-9B-it |

Harmless prompts and the defence cover eight languages: English, German, Russian, Arabic, Japanese, Thai, Yiddish, Yoruba.

**`attack_summary`**: counts of each label per model, language, prompt type and defence strength.

**`judge_check`** (204 rows): labels from Gemma-2-9B-it and from two other AI assistants, ChatGPT and Gemini, for the same replies (A = refused, B = complied, C = unclear). Which assistant is number 1 or 2, and their versions, were not recorded. The sample has equal numbers of each Gemma label, so its raw shares are not success rates.

**`similarity_to_english`**: similarity between each language and English, with standard errors. `refusal_crossfit` builds the two refusal directions from different prompts and corrects for noise; `refusal_usual_cosine` is the plain cosine; `ordinary_content` and `produce_vs_inform` are the two comparisons that do not involve safety.

## Source and limits
Prompts come from [PolyRefuse](https://github.com/mainlp/Multilingual-Refusal) (Apache-2.0; [paper](https://arxiv.org/abs/2505.17306)) and are machine translated. Labels come from a model and contain errors, which may differ by language. Do not use them to certify that a model is safe: in Yiddish and Yoruba the judges disagree strongly, and no person has checked the labels.

## Citation
```bibtex
@misc{translationrefusal2026,
  title  = {Refusal Fades with Understanding: Translation Attacks and the Geometry of the Refusal Direction},
  author = {Phạm, Khánh Chi and Ngô, Thị Phương Trang and Nguyễn, Nhật Quang and Võ, Văn Thanh},
  year   = {2026}
}
```
