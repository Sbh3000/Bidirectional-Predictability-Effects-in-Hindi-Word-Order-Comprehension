import io
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForMaskedLM, AutoTokenizer

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

BASE = Path(__file__).resolve().parent
HV = BASE.parent
ROOT = HV.parent
MODEL_DIR = ROOT / "MURIL" / "muril_chk"
GPU_BATCH_SIZE = 16

LOG_LINES = []
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG_LINES.append(s)

DIG = str.maketrans("०१२३४५६७८९", "0123456789")
def ckey(s):
    toks = [re.sub(r"[^\w]", "", t.translate(DIG), flags=re.UNICODE) for t in str(s).split()]
    return " ".join(t for t in toks if t)

# verbatim port of MURIL/Muril_code/run_surprisal.py, on CPU
def calculate_word_surprisals(text, tokenizer, model, device):
    if not text or not isinstance(text, str):
        return []
    inputs = tokenizer(text, return_tensors="pt", return_offsets_mapping=True,
                       add_special_tokens=True)
    input_ids = inputs["input_ids"][0]
    offsets = inputs["offset_mapping"][0]
    special_mask = [t in tokenizer.all_special_ids for t in input_ids.tolist()]
    token_positions = [i for i, s in enumerate(special_mask) if not s]
    if not token_positions:
        return []
    results = []
    mask_id = tokenizer.mask_token_id
    for i in range(0, len(token_positions), GPU_BATCH_SIZE):
        batch_pos = token_positions[i:i + GPU_BATCH_SIZE]
        batch = input_ids.repeat(len(batch_pos), 1)
        for b, pos in enumerate(batch_pos):
            batch[b, pos] = mask_id
        batch = batch.to(device)
        with torch.no_grad():
            logits = model(batch).logits
        for b, pos in enumerate(batch_pos):
            probs = F.softmax(logits[b, pos], dim=0)
            p = probs[input_ids[pos]].item()
            results.append({"offset": offsets[pos].tolist(),
                            "surprisal": -np.log2(p + 1e-12)})
    words = text.split()
    char_map, idx = {}, 0
    for wi, w in enumerate(words):
        start = text.find(w, idx)
        start = start if start != -1 else idx
        end = start + len(w)
        for c in range(start, end):
            char_map[c] = wi
        idx = end
    word_scores = {i: {"word": w, "score": 0.0, "count": 0} for i, w in enumerate(words)}
    for r in results:
        start, _ = r["offset"]
        if start in char_map:
            wi = char_map[start]
            word_scores[wi]["score"] += r["surprisal"]
            word_scores[wi]["count"] += 1
    return list(word_scores.values())

pairs = pd.read_csv(BASE / "HumanVal_pairs.csv")
mur = pd.read_csv(HV / "Muril Surprisal" / "sentence_surprisals.csv.tsv", sep="\t")
mur["_s"] = mur["Sentence"].astype(str).str.strip()

need_stripped = set(pairs["Ref_Text"].str.strip()) | set(pairs["Var_Text"].str.strip())
raw_texts = sorted({r for r, s in zip(mur["Sentence"].astype(str), mur["_s"]) if s in need_stripped})
log(f"Pair sentences to score (unique raw texts): {len(raw_texts)}")

device = torch.device("cpu")
log(f"Loading MuRIL from {MODEL_DIR} ...")
tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), strip_accents=False,
                                          keep_accents=True, do_lower_case=False)
model = AutoModelForMaskedLM.from_pretrained(str(MODEL_DIR)).to(device)
model.eval()
log("Model loaded (fp32, CPU).")

out, t0 = {}, time.time()
for n, text in enumerate(raw_texts, 1):
    out[text] = calculate_word_surprisals(text, tokenizer, model, device)
    if n % 20 == 0 or n == len(raw_texts):
        el = time.time() - t0
        log(f"  scored {n}/{len(raw_texts)}  ({el/60:.1f} min elapsed, "
            f"{el/n:.1f}s/sentence)")

with open(BASE / "MURIL_HumanVal_PerOccurrence.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False)
log("Saved MURIL_HumanVal_PerOccurrence.json")

log("\nValidation vs Muril_Clean_Surprisal.json (same-text golds) ...")
want = {}
for t in pairs["Ref_Text"].str.strip().unique():
    want[ckey(t)] = t
main_metrics = {}
with open(ROOT / "MURIL" / "Post_Processing" / "MURIL" / "Muril_Clean_Surprisal.json",
          encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        for gid, content in obj.items():
            ref = content.get("reference", {})
            k = ckey(ref.get("text", ""))
            if k in want and k not in main_metrics:
                main_metrics[k] = (ref["text"], ref["metrics"])

n_sent = n_word = 0
diffs, count_bad = [], 0
for k, (mtext, mmet) in main_metrics.items():
    local_text = next((rt for rt in raw_texts if rt.strip() == mtext.strip()), None)
    if local_text is None or local_text not in out:
        continue
    lmet = out[local_text]
    if len(lmet) != len(mmet):
        log(f"  LENGTH MISMATCH for '{mtext[:40]}...' local {len(lmet)} vs main {len(mmet)}")
        continue
    n_sent += 1
    for a, b in zip(lmet, mmet):
        n_word += 1
        diffs.append(abs(a["score"] - b["score"]))
        count_bad += int(a["count"] != b["count"])
d = np.array(diffs) if diffs else np.array([np.nan])
log(f"Sentences compared per-occurrence: {n_sent} | words: {n_word}")
log(f"|score diff| median {np.median(d):.5f}  p99 {np.percentile(d,99):.5f}  max {d.max():.5f}")
log(f"count mismatches: {count_bad}")

(BASE / "05_fix_muril_log.txt").write_text("\n".join(LOG_LINES), encoding="utf-8")
print("done")
