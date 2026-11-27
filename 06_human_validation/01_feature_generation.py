import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tokenizers import Tokenizer

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

BASE = Path(__file__).resolve().parent
HV = BASE.parent
ROOT = HV.parent
TOKENIZER_JSON = ROOT / "MURIL" / "muril_chk" / "tokenizer.json"

LOG_LINES = []
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG_LINES.append(s)

STRIP = lambda s: str(s).strip()
VALID_PID = re.compile(r"^(Gold|P\d+)$")

FEATURE_COLS = [
    "Total Surprisal (Sum)", "Max Surprisal (Max)", "Std Dev", "Mean Surprisal",
    "Mean_Q1", "Max_2", "Max_3", "Max_Adj_Sum", "Max_Norm_Score", "Peak_ZScore",
]

def calculate_features_gpt(score_dict):
    if not score_dict:
        return {c: 0 for c in FEATURE_COLS}
    scores_array = np.array(list(score_dict.values()), dtype=float)
    n = len(scores_array)
    total_surprisal = np.sum(scores_array)
    max_surprisal = np.max(scores_array)
    mean_surprisal = np.mean(scores_array)
    std_dev = np.std(scores_array)
    scores_sorted = np.sort(scores_array)[::-1]
    q1_count = max(1, int(np.ceil(n * 0.25)))
    mean_q1 = np.mean(scores_sorted[:q1_count])
    max_2 = scores_sorted[1] if n > 1 else 0
    max_3 = scores_sorted[2] if n > 2 else 0
    if n > 1:
        max_adj_sum = np.max(scores_array[:-1] + scores_array[1:])
    else:
        max_adj_sum = max_surprisal
    max_norm_score = max_surprisal / total_surprisal if total_surprisal != 0 else 0
    peak_zscore = (max_surprisal - mean_surprisal) / std_dev if std_dev != 0 else 0
    return {
        "Total Surprisal (Sum)": total_surprisal, "Max Surprisal (Max)": max_surprisal,
        "Std Dev": std_dev, "Mean Surprisal": mean_surprisal, "Mean_Q1": mean_q1,
        "Max_2": max_2, "Max_3": max_3, "Max_Adj_Sum": max_adj_sum,
        "Max_Norm_Score": max_norm_score, "Peak_ZScore": peak_zscore,
    }

def calculate_features_muril(metrics_list):
    if not metrics_list:
        return {c: 0 for c in FEATURE_COLS}
    scores = np.array([m.get("score", 0) for m in metrics_list], dtype=float)
    counts = np.array([m.get("count", 1) for m in metrics_list], dtype=float)
    n = len(scores)
    total_surprisal = np.sum(scores)
    max_surprisal = np.max(scores)
    mean_surprisal = np.mean(scores)
    std_dev = np.std(scores)
    scores_sorted = np.sort(scores)[::-1]
    q1_count = max(1, int(np.ceil(n * 0.25)))
    mean_q1 = np.mean(scores_sorted[:q1_count])
    max_2 = scores_sorted[1] if n > 1 else 0
    max_3 = scores_sorted[2] if n > 2 else 0
    if n > 1:
        max_adj_sum = np.max(scores[:-1] + scores[1:])
    else:
        max_adj_sum = max_surprisal
    epsilon = 1e-8
    max_norm_score = np.max(scores / (counts + epsilon))
    peak_zscore = (max_surprisal - mean_surprisal) / std_dev if std_dev > 0 else 0
    return {
        "Total Surprisal (Sum)": float(total_surprisal), "Max Surprisal (Max)": float(max_surprisal),
        "Std Dev": float(std_dev), "Mean Surprisal": float(mean_surprisal), "Mean_Q1": float(mean_q1),
        "Max_2": float(max_2), "Max_3": float(max_3), "Max_Adj_Sum": float(max_adj_sum),
        "Max_Norm_Score": float(max_norm_score), "Peak_ZScore": float(peak_zscore),
    }

_tok = Tokenizer.from_file(str(TOKENIZER_JSON))

def word_subtoken_counts(text):
    enc = _tok.encode(text)
    words = text.split()
    char_map = {}
    idx = 0
    for wi, w in enumerate(words):
        start = text.find(w, idx)
        start = start if start != -1 else idx
        end = start + len(w)
        for c in range(start, end):
            char_map[c] = wi
        idx = end
    occ_counts = [0] * len(words)
    for (start, _end), special in zip(enc.offsets, enc.special_tokens_mask):
        if special:
            continue
        if start in char_map:
            occ_counts[char_map[start]] += 1
    form_counts = {}
    for w, c in zip(words, occ_counts):
        form_counts[w] = form_counts.get(w, 0) + c
    return form_counts

log("Loading GPT surprisal sets ...")
gpt = pd.concat(
    [pd.read_csv(HV / "GPT Surprisal" / f"set{i}_surprisal.csv").assign(Set=i) for i in range(1, 5)],
    ignore_index=True,
)
log("Loading MuRIL surprisal TSV ...")
muril = pd.read_csv(HV / "Muril Surprisal" / "sentence_surprisals.csv.tsv", sep="\t")

for df in (gpt, muril):
    df["_pid"] = df["Participant_ID"].map(STRIP)
    df["_ch"] = df["Column_Header"].map(STRIP)
    df["_sent"] = df["Sentence"].map(STRIP)
    df["_key"] = df["_pid"] + "␟" + df["_ch"] + "␟" + df["_sent"]

gpt_d = gpt.drop_duplicates("_key", keep="first")
muril_d = muril.drop_duplicates("_key", keep="first")
log(f"GPT rows {len(gpt)} -> {len(gpt_d)} after dedupe; MuRIL rows {len(muril)} -> {len(muril_d)}")

gpt_d = gpt_d[gpt_d["_pid"].map(lambda p: bool(VALID_PID.match(p)))]
merged = gpt_d.merge(
    muril_d[["_key", "Sentence", "Total_Surprisal", "Word_Surprisals"]]
    .rename(columns={"Sentence": "Muril_Sentence_raw", "Total_Surprisal": "MURIL_Total", "Word_Surprisals": "MURIL_WS"}),
    on="_key", how="inner",
)
log(f"Matched sentences with both models: {len(merged)} (expected 2563)")

lookup = pd.read_csv(HV / "Sentences_Lookup.ORIG_BACKUP.csv")
lookup["_key"] = (lookup["Participant_ID"].map(STRIP) + "␟"
                  + lookup["Column_Header"].map(STRIP) + "␟"
                  + lookup["Sentence"].map(STRIP))
merged = merged.merge(lookup[["_key", "Sentence_ID"]], on="_key", how="left")
n_noid = int(merged["Sentence_ID"].isna().sum())
if n_noid:
    log(f"WARNING: {n_noid} matched rows have no Sentence_ID in Sentences_Lookup.ORIG_BACKUP.csv")

perocc = None
perocc_path = BASE / "MURIL_HumanVal_PerOccurrence.json"
if perocc_path.exists():
    perocc = json.loads(perocc_path.read_text(encoding="utf-8"))
    log(f"Using per-occurrence MuRIL metrics for {len(perocc)} sentences "
        f"(from {perocc_path.name}); other rows fall back to the dict method.")

gpt_rows, muril_rows = [], []
bad_total = {"GPT": 0, "MURIL": 0}
key_mismatch_rows = 0
n_perocc_used = 0

for _, r in merged.iterrows():
    gws = json.loads(r["Word_Surprisals"])
    mws = json.loads(r["MURIL_WS"])

    if abs(sum(gws.values()) - r["Total_Surprisal"]) > 0.01:
        bad_total["GPT"] += 1
    if abs(sum(mws.values()) - r["MURIL_Total"]) > 0.01:
        bad_total["MURIL"] += 1

    meta = {
        "Sentence_ID": r["Sentence_ID"], "Set": r["Set"], "Participant_ID": r["_pid"],
        "Column_Header": r["_ch"], "Sentence": r["_sent"], "N_Words": len(gws),
    }

    gpt_rows.append({**meta, **calculate_features_gpt(gws)})

    raw_text = str(r["Muril_Sentence_raw"])
    if perocc is not None and raw_text in perocc:
        metrics = perocc[raw_text]
        n_perocc_used += 1
        source = "per-occurrence"
    else:
        form_counts = word_subtoken_counts(raw_text)
        if set(mws) - set(form_counts):
            key_mismatch_rows += 1
        metrics = [{"word": w, "score": s, "count": form_counts.get(w, 1)} for w, s in mws.items()]
        source = "dict"
    muril_rows.append({**meta, **calculate_features_muril(metrics),
                       "MuRIL_metrics_source": source})

log(f"Rows where |sum(Word_Surprisals) - Total| > 0.01:  GPT {bad_total['GPT']}, MuRIL {bad_total['MURIL']}")
log(f"Rows with word keys missing from tokenizer split: {key_mismatch_rows}")
log(f"MuRIL rows using per-occurrence metrics: {n_perocc_used} of {len(merged)}")

gpt_feat = pd.DataFrame(gpt_rows)
muril_feat = pd.DataFrame(muril_rows)

# MuRIL training data has no Peak_ZScore column; keep parity
muril_feat = muril_feat.drop(columns=["Peak_ZScore"])

gpt_out = BASE / "GPT_HumanVal_Features.csv"
muril_out = BASE / "MURIL_HumanVal_Features.csv"
gpt_feat.to_csv(gpt_out, index=False, encoding="utf-8-sig")
muril_feat.to_csv(muril_out, index=False, encoding="utf-8-sig")
log(f"Saved {len(gpt_feat)} rows -> {gpt_out.name}")
log(f"Saved {len(muril_feat)} rows -> {muril_out.name}")

log("\nGPT feature summary:")
log(gpt_feat[["Total Surprisal (Sum)", "Max Surprisal (Max)", "Mean Surprisal", "Max_Norm_Score"]]
    .describe().round(3).to_string())
log("\nMuRIL feature summary:")
log(muril_feat[["Total Surprisal (Sum)", "Max Surprisal (Max)", "Mean Surprisal", "Max_Norm_Score"]]
    .describe().round(3).to_string())

(BASE / "01_feature_generation_log.txt").write_text("\n".join(LOG_LINES), encoding="utf-8")
print("done")
