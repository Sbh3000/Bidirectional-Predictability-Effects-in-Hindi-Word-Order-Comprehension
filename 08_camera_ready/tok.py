# -*- coding: utf-8 -*-
import os, sys, json, collections, statistics
try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass
from transformers import AutoTokenizer
SC = os.path.dirname(os.path.abspath(__file__))

d = json.load(open('Data/Reference_Variants/Eval_Ref-Var_HUTB.json', encoding='utf-8'))
refs = [v['reference'] for v in d.values() if v.get('reference')]
print("reference sentences:", len(refs))

freq = collections.Counter()
for s in refs:
    freq.update(s.split())
print("word tokens:", sum(freq.values()), "word types:", len(freq))

mur = AutoTokenizer.from_pretrained("MURIL/muril_chk")
from tokenizers import ByteLevelBPETokenizer
_bl = ByteLevelBPETokenizer(SC + "/gpt2hi/vocab.json", SC + "/gpt2hi/merges.txt")
class _G:
    vocab_size = _bl.get_vocab_size()
    def encode(self, t, add_special_tokens=False): return _bl.encode(t).ids
    def tokenize(self, t): return _bl.encode(t).tokens
gpt = _G()
print("vocab: MuRIL", mur.vocab_size, "| GPT-2-hindi", gpt.vocab_size)

def nsub(tok, w, bpe):
    return len(tok.encode((" " + w) if bpe else w, add_special_tokens=False))

def pieces(tok, w, bpe):
    return tok.tokenize((" " + w) if bpe else w)

CASE = {"ने": "ERG", "को": "ACC/DAT", "से": "INST/ABL", "में": "LOC.in", "पर": "LOC.on",
        "का": "GEN.m", "के": "GEN.obl", "की": "GEN.f", "तक": "until", "लिए": "for", "द्वारा": "by"}

print("\n=== A. CASE MARKERS / POSTPOSITIONS AS STANDALONE WORDS ===")
print(f"{'marker':<10}{'gloss':<10}{'corpus freq':>12}{'MuRIL':>8}{'GPT-2':>8}   GPT-2 pieces")
rowsM, rowsG = [], []
for w, g in CASE.items():
    m, gp = nsub(mur, w, False), nsub(gpt, w, True)
    rowsM.append(m); rowsG.append(gp)
    print(f"{w:<10}{g:<10}{freq[w]:>12,}{m:>8}{gp:>8}   {pieces(gpt, w, True)}")
print(f"{'MEAN':<20}{'':>12}{statistics.mean(rowsM):>8.2f}{statistics.mean(rowsG):>8.2f}")

print("\n=== B. FERTILITY BY CORPUS-FREQUENCY BAND (all word types) ===")
bands = [("hapax (f=1)", lambda f: f == 1), ("rare (2-9)", lambda f: 2 <= f <= 9),
         ("mid (10-99)", lambda f: 10 <= f <= 99), ("frequent (100+)", lambda f: f >= 100)]
print(f"{'band':<18}{'types':>8}{'MuRIL':>9}{'GPT-2':>9}{'ratio':>8}")
for name, pred in bands:
    ws = [w for w, f in freq.items() if pred(f)]
    if not ws: continue
    mm = statistics.mean(nsub(mur, w, False) for w in ws)
    gg = statistics.mean(nsub(gpt, w, True) for w in ws)
    print(f"{name:<18}{len(ws):>8,}{mm:>9.2f}{gg:>9.2f}{gg/mm:>8.2f}")

print("\n=== C. NOUN+CASE-MARKER SEQUENCES: head noun by frequency ===")
core = {"ने", "को", "से", "में", "पर", "का", "के", "की"}
heads = collections.Counter()
for s in refs:
    t = s.split()
    for i in range(len(t) - 1):
        if t[i + 1] in core:
            heads[t[i]] += 1
print("distinct case-marked head nouns:", len(heads), "| tokens:", sum(heads.values()))
print(f"{'head-noun band':<22}{'types':>8}{'MuRIL':>9}{'GPT-2':>9}{'ratio':>8}")
for name, pred in bands:
    ws = [w for w in heads if pred(freq[w])]
    if not ws: continue
    mm = statistics.mean(nsub(mur, w, False) for w in ws)
    gg = statistics.mean(nsub(gpt, w, True) for w in ws)
    print(f"{name:<22}{len(ws):>8,}{mm:>9.2f}{gg:>9.2f}{gg/mm:>8.2f}")

print("\n=== D. WHOLE-CORPUS FERTILITY (token-weighted, reference sentences) ===")
mt = gt = wt = 0
for s in refs:
    for w in s.split():
        wt += 1; mt += nsub(mur, w, False); gt += nsub(gpt, w, True)
print(f"words {wt:,} | MuRIL {mt/wt:.3f} sub-tokens/word | GPT-2 {gt/wt:.3f} | ratio {gt/mt:.2f}")

print("\n=== E. EXAMPLES ===")
for w in ["सरकार", "इंस्पेक्टर", "क्रान्तिलाल", "कौशल्ये"]:
    if w in freq:
        print(f"{w}  (freq {freq[w]})  MuRIL {pieces(mur, w, False)}  ||  GPT-2 {pieces(gpt, w, True)}")
