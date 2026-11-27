import io
import re
import sys
from pathlib import Path

import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

BASE = Path(__file__).resolve().parent
HV = BASE.parent

LOG_LINES = []
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG_LINES.append(s)

STRIP = lambda s: str(s).strip()
DIG = str.maketrans("०१२३४५६७८९", "0123456789")
def ckey(s):
    toks = [re.sub(r"[^\w]", "", t.translate(DIG), flags=re.UNICODE) for t in str(s).split()]
    return " ".join(t for t in toks if t)

GPT_FEATURES = ["Total Surprisal (Sum)", "Max Surprisal (Max)", "Std Dev", "Mean Surprisal",
                "Mean_Q1", "Max_2", "Max_3", "Max_Adj_Sum", "Max_Norm_Score", "Peak_ZScore"]
MURIL_FEATURES = GPT_FEATURES[:-1]  # no Peak_ZScore, matching the MuRIL training CSV

gpt_feat = pd.read_csv(BASE / "GPT_HumanVal_Features.csv")
muril_feat = pd.read_csv(BASE / "MURIL_HumanVal_Features.csv")

def build_lookup(df):
    d = {}
    for _, r in df.iterrows():
        d.setdefault((STRIP(r["Column_Header"]), STRIP(r["Sentence"])), r)
    return d

gpt_lu = build_lookup(gpt_feat)
muril_lu = build_lookup(muril_feat)
log(f"Feature lookups: GPT {len(gpt_lu)} keys, MuRIL {len(muril_lu)} keys")

xl = pd.ExcelFile(HV / "Sentence Rating Responses-Shared.xlsx")
mj = xl.parse("Merged-Judgment Analysis (Trans", header=None, skiprows=3)
mj.columns = (["set", "Type", "Construction", "SentID", "Prev", "ItemCorrect", "Gold"]
              + [f"P{i}" for i in range(1, 13)])

P_IDS = [f"P{i}" for i in range(1, 13)]
items = []
vote_mismatch = 0

for si, sheet in enumerate(["Set1", "Set2", "Set3", "Set4"], start=1):
    df = xl.parse(sheet)
    pid_col = df["Participants ID"].astype(str).str.strip()
    block = df[pid_col.isin(["Gold"] + P_IDS)].iloc[:13].copy()
    block.index = block["Participants ID"].astype(str).str.strip()
    meta_rows = mj[mj["set"] == f"set{si}"].reset_index(drop=True)
    assert len(meta_rows) == 50 and len(df.columns) - 1 == 50, f"{sheet}: unexpected layout"

    for pos, col in enumerate(df.columns[1:]):
        header = STRIP(col)
        meta = meta_rows.iloc[pos]
        if ckey(meta["Prev"]) != ckey(header):
            log(f"  NOTE {sheet} item {pos+1}: header text differs from judgment sheet "
                f"('{STRIP(meta['Prev'])[:40]}...' vs '{header[:40]}...') - matched positionally")
        gold_text = STRIP(block.loc["Gold", col])
        responses = {p: STRIP(block.loc[p, col]) for p in P_IDS}
        votes = {p: int(responses[p] == gold_text) for p in P_IDS}
        n_gold = sum(votes.values())
        sheet_votes = pd.to_numeric(meta[P_IDS], errors="coerce")
        if sheet_votes.notna().all() and int(sheet_votes.sum()) != n_gold:
            vote_mismatch += 1
            log(f"  VOTE MISMATCH {sheet} item {pos+1} ({meta['SentID']}): "
                f"recomputed {n_gold} vs sheet {int(sheet_votes.sum())}")
        alternatives = sorted({t for t in responses.values() if t != gold_text})
        items.append({
            "set": si, "item_pos": pos + 1, "SentID": meta["SentID"], "Type": meta["Type"],
            "Construction": meta["Construction"], "Context": header, "Gold_Text": gold_text,
            "n_responses": len(P_IDS), "gold_votes": n_gold,
            "human_gold_share": n_gold / len(P_IDS),
            "sheet_ItemCorrect": pd.to_numeric(meta["ItemCorrect"], errors="coerce"),
            "n_alternatives": len(alternatives), "alternatives": alternatives,
        })

items_df = pd.DataFrame(items)
log(f"\nItems parsed: {len(items_df)} | vote mismatches vs sheet: {vote_mismatch}")
log("Items by Type: " + str(items_df["Type"].value_counts().to_dict()))
log("Items with 0 alternatives (all 12 chose Gold): "
    + str(int((items_df['n_alternatives'] == 0).sum())))
log("Items with >1 distinct alternative: "
    + str(int((items_df['n_alternatives'] > 1).sum())))

def joachims_rows(ref_row, var_row, features, group_id, ref_id, var_id):
    pos = {"Group_ID": group_id, "Ref_ID": ref_id, "Var_ID": var_id, "Label": 1}
    neg = {"Group_ID": group_id, "Ref_ID": ref_id, "Var_ID": var_id, "Label": 0}
    for f in features:
        d = float(ref_row[f]) - float(var_row[f])
        pos[f] = d
        neg[f] = -d
    return pos, neg

gpt_j, muril_j, pair_meta = [], [], []
missing_feat = 0

for _, it in items_df.iterrows():
    key_ref = (it["Context"], it["Gold_Text"])
    if key_ref not in gpt_lu or key_ref not in muril_lu:
        log(f"  MISSING features for Gold of {it['SentID']} (set{it['set']}) - item skipped")
        missing_feat += 1
        continue
    g_ref, m_ref = gpt_lu[key_ref], muril_lu[key_ref]
    group_id = f"{it['SentID']}_s{it['set']}"
    ref_id = f"{group_id}.0"
    for k, var_text in enumerate(it["alternatives"], start=1):
        key_var = (it["Context"], var_text)
        if key_var not in gpt_lu or key_var not in muril_lu:
            log(f"  MISSING features for variant {k} of {it['SentID']} (set{it['set']}) - pair skipped")
            missing_feat += 1
            continue
        g_var, m_var = gpt_lu[key_var], muril_lu[key_var]
        var_id = f"{group_id}.{k}"
        p, n = joachims_rows(g_ref, g_var, GPT_FEATURES, group_id, ref_id, var_id)
        gpt_j += [p, n]
        p, n = joachims_rows(m_ref, m_var, MURIL_FEATURES, group_id, ref_id, var_id)
        muril_j += [p, n]
        pair_meta.append({
            "Group_ID": group_id, "Ref_ID": ref_id, "Var_ID": var_id,
            "set": it["set"], "SentID": it["SentID"], "Type": it["Type"],
            "Construction": it["Construction"], "Context": it["Context"],
            "Ref_Text": it["Gold_Text"], "Var_Text": var_text,
            "Ref_Sentence_ID": g_ref.get("Sentence_ID"), "Var_Sentence_ID": g_var.get("Sentence_ID"),
            "gold_votes": it["gold_votes"], "n_responses": it["n_responses"],
            "human_gold_share": it["human_gold_share"],
            "is_anagram": int(ckey(it["Gold_Text"]) and sorted(ckey(it["Gold_Text"]).split())
                              == sorted(ckey(var_text).split())),
            "multi_alt_item": int(it["n_alternatives"] > 1),
        })

gpt_j_df = pd.DataFrame(gpt_j, columns=["Group_ID", "Ref_ID", "Var_ID"] + GPT_FEATURES + ["Label"])
muril_j_df = pd.DataFrame(muril_j, columns=["Group_ID", "Ref_ID", "Var_ID"] + MURIL_FEATURES + ["Label"])
pairs_df = pd.DataFrame(pair_meta)

log(f"\nPairs built: {len(pairs_df)} (from {int((items_df['n_alternatives']>0).sum())} items "
    f"with >=1 alternative; {missing_feat} skipped for missing features)")
log(f"Joachims rows: GPT {len(gpt_j_df)}, MuRIL {len(muril_j_df)}")
log("Non-anagram variants (likely retyped/typo responses): "
    + str(int((pairs_df['is_anagram'] == 0).sum())))
log("Pairs by Construction:\n" + pairs_df["Construction"].value_counts().to_string())

gpt_j_df.to_csv(BASE / "GPT_HumanVal_joachims.csv", index=False, encoding="utf-8-sig")
muril_j_df.to_csv(BASE / "MURIL_HumanVal_joachims.csv", index=False, encoding="utf-8-sig")
items_df.drop(columns=["alternatives"]).to_csv(BASE / "HumanVal_items.csv", index=False, encoding="utf-8-sig")
pairs_df.to_csv(BASE / "HumanVal_pairs.csv", index=False, encoding="utf-8-sig")
log("Saved: GPT_HumanVal_joachims.csv, MURIL_HumanVal_joachims.csv, HumanVal_items.csv, HumanVal_pairs.csv")

(BASE / "02_joachims_log.txt").write_text("\n".join(LOG_LINES), encoding="utf-8")
print("done")
