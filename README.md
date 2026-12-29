# Refusal Fades with Understanding

Code, results and paper for *Refusal Fades with Understanding: Translation Attacks and the Geometry of the Refusal Direction*.

Phạm Khánh Chi, Ngô Thị Phương Trang, Nguyễn Nhật Quang, Võ Văn Thanh
Faculty of Technology and Data Science, College of Technology and Applied Sciences, Foreign Trade University, Vietnam

[Paper](paper_named.pdf) · [Poster](poster.pdf) · [Website source](docs/index.html) · [Dataset files](hf_dataset/)

We ask why translating a harmful request defeats safety training in some languages and not in others. We compare the refusal direction of English with that of 13 other languages in two chat models, and measure how often plain translation gets past refusal.

**Main results**, on Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct:
- The refusal direction is close to the English one in 11 languages (similarity 0.83 to 0.96) and far from it in Yiddish and Yoruba (0.23 to 0.44).
- It follows how similarly a model represents ordinary content (rank correlation 0.88 and 0.95).
- It predicts how often translated harmful requests are refused (0.85 and 0.92).
- In Yiddish and Yoruba the models rarely refuse, but the judges disagree on what they do instead. Gemma-2-9B finds attack success in at most 1% of replies. ChatGPT and Gemini, on a sample of 57 replies, find about 20% in Qwen and 38 to 51% in Llama.
- Among the other 11 languages, success is highest in Japanese and Korean, at up to 27%, against 7% in English.
- Adding half of the English direction cuts success by two thirds or more, at the cost of more refusals of harmless requests.

## Replicate

**Hardware.** Two 16 GB GPUs (free Kaggle `GPU T4 x2`) or one GPU with 24 GB. Tables and the simulation need only a CPU.

**Access.** Accept the terms of Llama and Gemma on Hugging Face and create a read token.

### On Kaggle
1. Import `code/refusal_attack_kaggle.ipynb`, choose `GPU T4 x2`, turn Internet on, and add the secret `HF_TOKEN`.
2. Set the first cell and use *Save & Run All*:

| `STAGE` | `MODEL` | Output | Unpack `runs/<model>/` into |
|---|---|---|---|
| `full` | `qwen`, then `llama` | `results_<model>_full.zip` | `results/full/<model>/` |
| `attack` | `both` | `results_both_attack.zip` | `results/attack/<model>/` |

If an `attack` run stops early, `code/refusal_resume_kaggle.ipynb` continues it from `attack_raw.jsonl`.

A `full` run took about 8 hours per model on Kaggle.

### On your own GPU
```bash
cd code
pip install -r requirements.txt
git clone --depth 1 https://github.com/mainlp/Multilingual-Refusal
export HF_TOKEN=...            # never commit this
M=qwen                         # then llama
L=en,de,nl,es,fr,it,pl,ru,ar,ja,ko,th,yi,yo
python 1_extract.py $M $L      # activations
python 2_geometry.py $M        # layer choice and similarities
python 3_steer.py $M           # adds directions to harmless prompts
python 4_judge.py $M
python 6_attack.py $M          # translation attack and defence
python 6_attack.py $M --judge
```
Copy `runs/<model>/` as in the table above. Then `python 5_make_paper.py` writes the paper's tables, and `python simulate.py` repeats the simulation. `python 7_judge_check.py` compares the judges, and `python make_dataset.py` writes the tables in `hf_dataset/`.

## Settings

| Setting | Value |
|---|---|
| Models | `Qwen/Qwen2.5-7B-Instruct`, `meta-llama/Llama-3.1-8B-Instruct`, bfloat16 |
| Main judge | `google/gemma-2-9b-it`, first 64 tokens of each reply |
| Second labels | ChatGPT and Gemini, 102 replies per model, in `results/attack/judge_check.csv` (versions not recorded). No human labels |
| Direction | difference in means at the last chat-template token |
| Layer | chosen on English prompts only, among the first 80%: 21 of 28 (Qwen), 16 of 32 (Llama) |
| Prompts | 386 harmful and 500 harmless per language; attack on 100 harmful |
| Estimator | 100 random splits; 20-group jackknife; 95% intervals |
| Generation | greedy, at most 64 new tokens |
| Defence strength | 0.5 and 1 times the English direction |
| Seed | 0 |

All are set in `code/config.py`, except those of the attack, which are at the top of `code/6_attack.py`.

## Data and links
- PolyRefuse prompts and translations: https://github.com/mainlp/Multilingual-Refusal (Apache-2.0), from https://arxiv.org/abs/2505.17306
- Refusal direction: https://arxiv.org/abs/2406.11717
- HarmBench: https://arxiv.org/abs/2402.04249
- Translation attacks: https://arxiv.org/abs/2310.02446 and https://arxiv.org/abs/2310.06474
- Full reference list: `refs.bib`

## Responsible use
The attack is plain translation, which is already public, applied to existing benchmark prompts. The code only adds refusal and never removes it. Replies to harmful prompts are not published: do not commit `attack_raw.jsonl` or `attack_human.csv`.

## Use of generative AI
Claude (Anthropic) helped to develop the question, write the code, analyse the results and draft the paper. ChatGPT and Gemini labelled a sample of replies.

## Citation
```bibtex
@misc{translationrefusal2026,
  title  = {Refusal Fades with Understanding: Translation Attacks and the Geometry of the Refusal Direction},
  author = {Phạm, Khánh Chi and Ngô, Thị Phương Trang and Nguyễn, Nhật Quang and Võ, Văn Thanh},
  year   = {2026}
}
```
