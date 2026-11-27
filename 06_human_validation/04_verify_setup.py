import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

BASE = Path(__file__).resolve().parent
HV = BASE.parent
ROOT = HV.parent
NCOC = ROOT / "Qualitative Analysis" / "Non-Canonical Order Classification"

REPORT = []
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    REPORT.append(s)

DIG = str.maketrans("०१२३४५६७८९", "0123456789")
def ckey(s):
    toks = [re.sub(r"[^\w]", "", t.translate(DIG), flags=re.UNICODE) for t in str(s).split()]
    return " ".join(t for t in toks if t)

FEATS9 = ["Total Surprisal (Sum)", "Max Surprisal (Max)", "Std Dev", "Mean Surprisal",
          "Mean_Q1", "Max_2", "Max_3", "Max_Adj_Sum", "Max_Norm_Score"]

log("=" * 78)
log("A/B. FEATURE PARITY vs MAIN PIPELINE")
log("=" * 78)

pairs = pd.read_csv(BASE / "HumanVal_pairs.csv")
gpt_hv = pd.read_csv(BASE / "GPT_HumanVal_Features.csv")
mur_hv = pd.read_csv(BASE / "MURIL_HumanVal_Features.csv")

surp = pd.read_csv(NCOC / "Muril_surprisal_analysis.csv")
refs = surp[surp["Type"] == "Reference"]
key2id, id2text = {}, {}
for sid, txt in zip(refs["Sentence ID"], refs["Text"]):
    key2id.setdefault(ckey(txt), []).append(sid)
    id2text[sid] = str(txt)

gold_rows = {}
for _, p in pairs.iterrows():
    gold_rows.setdefault(p["Ref_Text"].strip(), p["Context"])
log(f"Distinct gold texts in test pairs: {len(gold_rows)}")

def compare(model_name, hv_feat, main_feat_csv):
    main = pd.read_csv(main_feat_csv)
    main = main.set_index("Sentence ID")
    hv_lu = {}
    for _, r in hv_feat.iterrows():
        hv_lu.setdefault((str(r["Column_Header"]).strip(), str(r["Sentence"]).strip()), r)
    diffs, exact_text, n_cmp = [], 0, 0
    per_feat = {f: [] for f in FEATS9}
    for gtext, ctx in gold_rows.items():
        ids = key2id.get(ckey(gtext), [])
        main_id = next((i for i in ids if i in main.index), None)
        hv_row = hv_lu.get((ctx, gtext))
        if main_id is None or hv_row is None:
            continue
        n_cmp += 1
        same_text = id2text[main_id].split() == gtext.split()
        exact_text += int(same_text)
        m = main.loc[main_id]
        for f in FEATS9:
            d = abs(float(hv_row[f]) - float(m[f]))
            per_feat[f].append(d)
            diffs.append((d, f, main_id, same_text))
    log(f"\n[{model_name}] golds compared against main features: {n_cmp} "
        f"(exact same tokenization/text: {exact_text})")
    log(f"{'feature':<24} {'median|diff|':>12} {'max|diff|':>12}")
    for f in FEATS9:
        a = np.array(per_feat[f])
        log(f"{f:<24} {np.median(a):>12.4f} {a.max():>12.4f}")
    worst = sorted(diffs, reverse=True)[:3]
    for d, f, mid, same in worst:
        log(f"  worst: {f} diff {d:.4f} on {mid} (same text: {same})")
    return n_cmp

compare("GPT", gpt_hv, ROOT / "GPT2" / "Post_Processing" / "GPT2_Features.csv")
compare("MuRIL", mur_hv, ROOT / "MURIL" / "Post_Processing" / "Feature_Analysis" / "Muril_surprisal_features.csv")

log("\n" + "=" * 78)
log("C. PER-WORD PARITY (MuRIL): scores and sub-token counts")
log("=" * 78)

want_keys = {ckey(t): t for t in list(gold_rows)}
found = {}
clean_json = ROOT / "MURIL" / "Post_Processing" / "MURIL" / "Muril_Clean_Surprisal.json"
with open(clean_json, encoding="utf-8") as f:
    for line in f:
        if len(found) >= 8:
            break
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        for gid, content in obj.items():
            rtext = content.get("reference", {}).get("text", "")
            k = ckey(rtext)
            if k in want_keys and k not in found:
                found[k] = (gid, content["reference"]["metrics"])
log(f"Gold sentences located in Muril_Clean_Surprisal.json: {len(found)} (sampled)")

muril = pd.read_csv(HV / "Muril Surprisal" / "sentence_surprisals.csv.tsv", sep="\t")
muril["_k"] = muril["Sentence"].astype(str).str.strip().map(ckey)

from tokenizers import Tokenizer
_tok = Tokenizer.from_file(str(ROOT / "MURIL" / "muril_chk" / "tokenizer.json"))
def counts_of(text):
    enc = _tok.encode(text)
    words = text.split()
    char_map, idx = {}, 0
    for wi, w in enumerate(words):
        start = text.find(w, idx); start = start if start != -1 else idx
        for c in range(start, start + len(w)):
            char_map[c] = wi
        idx = start + len(w)
    occ = [0] * len(words)
    for (s, _e), sp in zip(enc.offsets, enc.special_tokens_mask):
        if not sp and s in char_map:
            occ[char_map[s]] += 1
    agg = {}
    for w, c in zip(words, occ):
        agg[w] = agg.get(w, 0) + c
    return agg

score_ok = count_ok = words_cmp = 0
worst_score = 0.0
for k, (gid, metrics) in found.items():
    hvrow = muril[muril["_k"] == k]
    if not len(hvrow):
        continue
    hv_ws = json.loads(hvrow.iloc[0]["Word_Surprisals"])
    hv_counts = counts_of(str(hvrow.iloc[0]["Sentence"]))
    main_scores, main_counts = {}, {}
    for m in metrics:
        main_scores[m["word"]] = main_scores.get(m["word"], 0.0) + m["score"]
        main_counts[m["word"]] = main_counts.get(m["word"], 0) + m["count"]
    for w, s in hv_ws.items():
        if w in main_scores:
            words_cmp += 1
            d = abs(s - main_scores[w])
            worst_score = max(worst_score, d)
            score_ok += int(d <= 0.02)
            count_ok += int(hv_counts.get(w) == main_counts[w])
log(f"Words compared: {words_cmp} | scores equal (tol 0.02 bits): {score_ok} "
    f"| max |score diff|: {worst_score:.4f}")
log(f"Sub-token counts identical to main pipeline: {count_ok}/{words_cmp}")

log("\n" + "=" * 78)
log("D. UNMATCHED GOLDS (potential missed leakage)")
log("=" * 78)
ms2id = {}
for sid, txt in zip(refs["Sentence ID"], refs["Text"]):
    ms2id.setdefault(tuple(sorted(ckey(txt).split())), []).append(sid)
n_ok = 0
for gtext in gold_rows:
    if ckey(gtext) in key2id:
        continue
    loose = ms2id.get(tuple(sorted(ckey(gtext).split())))
    log(f"  gold not exact-matched: '{gtext[:60]}...' | content-multiset match: {loose}")
    n_ok += int(loose is None)
log(f"Unmatched golds with no loose match either (safe): {n_ok}")

log("\n" + "=" * 78)
log("E. TRAINING SIGN CONVENTION")
log("=" * 78)
tr = pd.read_csv(NCOC / "Muril_joachims_transformed.csv", nrows=200)
mf = pd.read_csv(ROOT / "MURIL" / "Post_Processing" / "Feature_Analysis" / "Muril_surprisal_features.csv")
mf = mf.set_index("Sentence ID")
checked = bad = 0
for _, row in tr[tr["Label"] == 1].head(40).iterrows():
    if row["Ref_ID"] in mf.index and row["Var_ID"] in mf.index:
        checked += 1
        for f in FEATS9:
            expect = float(mf.loc[row["Ref_ID"], f]) - float(mf.loc[row["Var_ID"], f])
            if abs(expect - float(row[f])) > 1e-6:
                bad += 1
                log(f"  MISMATCH {row['Var_ID']} {f}: joachims {row[f]:.6f} vs ref-var {expect:.6f}")
                break
log(f"Label-1 training rows checked: {checked} | sign/arithmetic mismatches: {bad}")
log("(my 02_joachims_transformation.py uses the same convention: label 1 = Ref - Var)")

log("\n" + "=" * 78)
log("F/G. HV PAIR INTEGRITY AND PREDICTION SYMMETRY")
log("=" * 78)
same_text_pairs = int((pairs["Ref_Text"].str.strip() == pairs["Var_Text"].str.strip()).sum())
log(f"Pairs with identical Ref and Var text: {same_text_pairs} (must be 0)")

excl = set(pd.read_csv(BASE / "Excluded_training_groups.csv")["Excluded_Group_ID"])
for model, tr_csv, hv_csv in [
    ("GPT", NCOC / "GPT_joachims_transformed.csv", BASE / "GPT_HumanVal_joachims.csv"),
    ("MuRIL", NCOC / "Muril_joachims_transformed.csv", BASE / "MURIL_HumanVal_joachims.csv"),
]:
    hv = pd.read_csv(hv_csv)
    p1 = hv[hv["Label"] == 1].set_index("Var_ID")
    p0 = hv[hv["Label"] == 0].set_index("Var_ID")
    mirror_bad = 0
    for f in FEATS9:
        if not np.allclose(p1[f].values, -p0.loc[p1.index, f].values, atol=1e-9):
            mirror_bad += 1
    log(f"[{model}] features whose +/- rows do not mirror exactly: {mirror_bad} (must be 0)")

    train = pd.read_csv(tr_csv)
    train = train[~train["Group_ID"].isin(excl)]
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    clf.fit(train[FEATS9], train["Label"])
    pred1 = clf.predict(p1[FEATS9])
    pred0 = clf.predict(p0.loc[p1.index, FEATS9])
    contradictions = int((pred1 == pred0).sum())
    log(f"[{model}] pairs where the classifier gives BOTH rows the same label "
        f"(intercept asymmetry): {contradictions}/{len(p1)}")

(BASE / "VERIFICATION.md").write_text(
    "# Setup verification report\n\n```\n" + "\n".join(REPORT) + "\n```\n", encoding="utf-8")
log("\nSaved VERIFICATION.md")
print("done")
