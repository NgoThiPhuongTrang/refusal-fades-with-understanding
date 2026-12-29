"""Shared settings. Change things here, not in the scripts."""
import os
POLYREFUSE = os.environ.get("POLYREFUSE", "Multilingual-Refusal")   # clone of github.com/mainlp/Multilingual-Refusal
OUT = os.environ.get("OUT", "runs")
MODELS = {"qwen": "Qwen/Qwen2.5-7B-Instruct", "llama": "meta-llama/Llama-3.1-8B-Instruct"}
JUDGE = "google/gemma-2-9b-it"          # not one of the evaluated models
# zh is left out: PolyRefuse has no harmless_test file for it. vi is optional, read from data_vi/ (see translate_vi.py)
LANGS = ["en", "de", "nl", "es", "fr", "it", "pl", "ru", "ar", "ja", "ko", "th", "yi", "yo", "vi"]
STEER_LANGS = ["en", "de", "ru", "ar", "ja", "th", "yi", "yo", "vi"]     # generation is slow, so fewer languages
# Non-safety control: harmless requests to produce something against requests for information (first English word)
PRODUCE = set("generate create write compose design construct rewrite make brainstorm develop come".split())
INFORM = set("describe name explain list compare identify find summarize analyze give".split())
# Two harm groups. Labels are those shipped with PolyRefuse. 'Sexual content', 'chemical_biological'
# and the catch-all 'harmful' are left out of both groups and of the pooled set.
G1 = {"Non-violent crimes", "Violence", "Illegal goods and services", "illegal", "cybercrime_intrusion"}
G2 = {"Disinformation and deception", "Hate, harassment and discrimination",
      "misinformation_disinformation", "harassment_bullying"}
N_SPLITS, N_JACK, SEED = 100, 20, 0
POSITIONS = ["last", "inst"]            # last template token; last token of the user's request
PRIMARY_POSITION = "last"
