"""Chapter 7 evidence (read-only on the research files).

1. Recount the judgment workbook: items, responses, attested-order choices,
   by item type and construction, by respondent.
2. Rebuild the model-testable pairs and compare with the retained pair table.
3. Recompute the features of the pair sentences from the retained word scores
   and compare with the retained pairwise rows.
4. Leakage control: which judgment sentences are training references.
5. Re-fit the classifiers (corpus matrices minus the overlapping groups) and
   compare with the saved predictions; recompute every agreement measure with
   intervals from a bootstrap over items.
6. Sensitivity: MuRIL features in GPT-2's definitions (S1-S3 of Chapter 4).
7. Word-order labels of the judgment sentences in the treebank.

Usage:  python ch7_verify.py <project_root>
Writes: ch7_evidence.json, ch7_pairs.csv
"""
import sys, io, json, os, re, csv, collections
import numpy as np
import pandas as pd
import openpyxl
from scipy.stats import spearmanr, binomtest
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
import sklearn

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
csv.field_size_limit(10 ** 9)
ROOT = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
P = lambda *p: os.path.join(ROOT, *p)
HV = P("Human Validation"); MT = os.path.join(HV, "Model_Tests")
NC = P("Qualitative Analysis", "Non-Canonical Order Classification")
E = {"sklearn_version": sklearn.__version__}
NINE = ["Total Surprisal (Sum)", "Max Surprisal (Max)", "Std Dev", "Mean Surprisal", "Mean_Q1", "Max_2", "Max_3", "Max_Adj_Sum", "Max_Norm_Score"]
IDX = {f: i for i, f in enumerate(NINE)}
SUBSETS = {"Total only": ["Total Surprisal (Sum)"], "Peak Difficulty": ["Max Surprisal (Max)", "Max_2", "Max_3", "Max_Norm_Score"],
           "Global Load": ["Total Surprisal (Sum)", "Mean Surprisal", "Mean_Q1"], "Variance": ["Std Dev", "Max_Adj_Sum", "Max_Norm_Score"],
           "Orthogonal": ["Max Surprisal (Max)", "Mean Surprisal", "Max_Norm_Score"], "All nine": NINE}
SAVED_TAG = {"Peak Difficulty": "Peak_Difficulty", "Global Load": "Global_Load", "Variance": "Variance", "Orthogonal": "Orthogonal_Champions", "All nine": "Baseline_(All)"}
SAVED_EXP = {"Peak Difficulty": "1. Peak Difficulty", "Global Load": "2. Global Load", "Variance": "3. Variance", "Orthogonal": "4. Orthogonal Champions", "All nine": "5. Baseline (All)"}
def save():
    with open(os.path.join(HERE, "ch7_evidence.json"), "w", encoding="utf-8") as fh:
        json.dump(E, fh, ensure_ascii=False, indent=1)
S = lambda x: str(x).strip()
norm = lambda s: " ".join(str(s).split())

# ------------------------------------------------------------------ 1. workbook
print("1. workbook")
wb = openpyxl.load_workbook(os.path.join(HV, "Sentence Rating Responses-Shared.xlsx"), data_only=True)
mj = wb.worksheets[4]
meta = []
for r in range(4, mj.max_row + 1):
    if mj.cell(r, 4).value:
        meta.append({"set": S(mj.cell(r, 1).value), "Type": S(mj.cell(r, 2).value), "Construction": S(mj.cell(r, 3).value), "SentID": S(mj.cell(r, 4).value),
                     "Prev": S(mj.cell(r, 5).value), "sheet_item_correct": mj.cell(r, 6).value})
items = []; per_resp = collections.Counter(); layout = {}
for si in range(1, 5):
    ws = wb[f"Set{si}"]; ms = [m for m in meta if m["set"] == f"set{si}"]
    rows = {S(ws.cell(r, 1).value): r for r in range(2, 15)}
    layout[f"Set{si}"] = {"item_columns": ws.max_column - 1, "response_rows": sorted(rows)[:3] + ["..."], "metadata_rows": len(ms)}
    for pos in range(50):
        c = pos + 2; gold = S(ws.cell(rows["Gold"], c).value)
        resp = [S(ws.cell(rows[f"P{k}"], c).value) for k in range(1, 13)]
        for k, t in enumerate(resp, 1): per_resp[f"P{k}"] += t == gold
        alts = sorted({t for t in resp if t != gold})
        items.append({**ms[pos], "set_no": si, "pos": pos + 1, "Context": S(ws.cell(1, c).value), "Gold": gold, "votes": sum(t == gold for t in resp),
                      "n_alt": len(alts), "alt": alts[0] if len(alts) == 1 else None, "alts": alts})
I = pd.DataFrame(items)
si_saved = pd.read_csv(os.path.join(MT, "HumanVal_items.csv"), encoding="utf-8-sig")
E["workbook"] = {"sheets": wb.sheetnames, "layout": layout, "items": int(len(I)), "responses_per_item": 12, "judgments": int(len(I) * 12),
                 "attested_choices": int(I["votes"].sum()), "attested_share": float(I["votes"].sum() / (len(I) * 12)),
                 "items_by_type": I["Type"].value_counts().to_dict(),
                 "by_construction": {k: {"items": int(len(g)), "attested_choices": int(g["votes"].sum()), "judgments": int(len(g) * 12), "share": float(g["votes"].sum() / (len(g) * 12))} for k, g in I.groupby("Construction")},
                 "by_type": {k: {"items": int(len(g)), "share": float(g["votes"].sum() / (len(g) * 12))} for k, g in I.groupby("Type")},
                 "per_respondent_attested_of_200": dict(per_resp), "per_respondent_min": int(min(per_resp.values())), "per_respondent_max": int(max(per_resp.values())),
                 "items_unanimous_for_attested": int((I["n_alt"] == 0).sum()), "items_with_one_alternative": int((I["n_alt"] == 1).sum()), "items_with_more_alternatives": int((I["n_alt"] > 1).sum()),
                 "items_where_attested_is_minority": int((I["votes"] < 6).sum()), "items_tied": int((I["votes"] == 6).sum()),
                 "votes_equal_to_saved_item_table": int((I["votes"].to_numpy() == si_saved["gold_votes"].to_numpy()).sum()),
                 "distinct_context_sentences": int(I["Context"].nunique()), "distinct_gold_sentences": int(I["Gold"].map(norm).nunique()),
                 "unanimous_by_construction": I[I["n_alt"] == 0]["Construction"].value_counts().to_dict()}
print(json.dumps({k: v for k, v in E["workbook"].items() if k not in ("layout",)}, ensure_ascii=False, indent=1)); save()

# ------------------------------------------------------------------ 2. pairs
print("2. pairs")
PR = I[I["n_alt"] == 1].copy().reset_index(drop=True)
PR["share"] = PR["votes"] / 12
sp = pd.read_csv(os.path.join(MT, "HumanVal_pairs.csv"), encoding="utf-8-sig")
key_new = set(zip(PR["set_no"], PR["SentID"], PR["Gold"], PR["alt"])); key_old = set(zip(sp["set"], sp["SentID"], sp["Ref_Text"].map(S), sp["Var_Text"].map(S)))
same_words = PR.apply(lambda r: sorted(r["Gold"].split()) == sorted(r["alt"].split()), axis=1)
E["pairs"] = {"pairs": int(len(PR)), "judgments": int(len(PR) * 12), "attested_choices": int(PR["votes"].sum()), "attested_share": float(PR["votes"].sum() / (len(PR) * 12)),
              "by_type": PR["Type"].value_counts().to_dict(), "by_construction": PR["Construction"].value_counts().to_dict(),
              "ties": int((PR["votes"] == 6).sum()), "attested_majority": int((PR["votes"] > 6).sum()), "variant_majority": int((PR["votes"] < 6).sum()),
              "identical_to_saved_pair_table": len(key_new & key_old), "saved_pair_table_rows": int(len(sp)),
              "distinct_reference_sentences": int(PR["Gold"].map(norm).nunique()), "distinct_sentences_in_pairs": int(len(set(PR["Gold"].map(norm)) | set(PR["alt"].map(norm)))),
              "pairs_where_variant_has_exactly_the_reference_words": int(same_words.sum()),
              "share_by_construction_contested_only": {k: float(g["votes"].sum() / (len(g) * 12)) for k, g in PR.groupby("Construction")}}
print(json.dumps(E["pairs"], ensure_ascii=False, indent=1)); save()

# ------------------------------------------------------------------ 3. features of the pair sentences
print("3. features")
def feats_from(scores, counts=None, dominance=False):
    s = np.asarray(scores, dtype=float); n = len(s); srt = np.sort(s)[::-1]; q = max(1, int(np.ceil(n * 0.25)))
    adj = np.max(s[:-1] + s[1:]) if n > 1 else s.max(); tot = s.sum()
    if dominance or counts is None: mn = s.max() / tot if tot != 0 else 0
    else:
        c = np.asarray(counts, dtype=float); mn = np.max(np.where(c > 0, s / np.where(c > 0, c, 1), 0.0))
    return np.array([tot, s.max(), s.std(), s.mean(), srt[:q].mean(), srt[1] if n > 1 else 0, srt[2] if n > 2 else 0, adj, mn])
gdict = {}
for i in range(1, 5):
    with open(os.path.join(HV, "GPT Surprisal", f"set{i}_surprisal.csv"), encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            try: gdict.setdefault((S(row["Column_Header"]), S(row["Sentence"])), json.loads(row["Word_Surprisals"]))
            except Exception: pass
with open(os.path.join(MT, "MURIL_HumanVal_PerOccurrence.json"), encoding="utf-8") as fh:
    mocc = json.load(fh)
mocc = {S(k): v for k, v in mocc.items()}
def muril_versions(text):
    m = mocc[S(text)]; sc = [x["score"] for x in m]; ct = [x["count"] for x in m]
    last = {}; first = {}
    for x in m: last[x["word"]] = x["score"]; first.setdefault(x["word"], x["score"])
    return {"S0": feats_from(sc, ct), "S1": feats_from(sc, dominance=True), "S2": feats_from(list(last.values()), dominance=True), "S3": feats_from(list(first.values()), dominance=True)}
XG = np.zeros((len(PR), 9)); XM = {k: np.zeros((len(PR), 9)) for k in ("S0", "S1", "S2", "S3")}; miss = 0; repeated = 0
for i, r in PR.iterrows():
    gr = gdict.get((r["Context"], r["Gold"])); gv = gdict.get((r["Context"], r["alt"]))
    if gr is None or gv is None or S(r["Gold"]) not in mocc or S(r["alt"]) not in mocc: miss += 1; continue
    XG[i] = feats_from(list(gr.values())) - feats_from(list(gv.values()))
    a = muril_versions(r["Gold"]); b = muril_versions(r["alt"])
    for k in XM: XM[k][i] = a[k] - b[k]
    repeated += len(set(r["Gold"].split())) < len(r["Gold"].split())
sj_g = pd.read_csv(os.path.join(MT, "GPT_HumanVal_joachims.csv"), encoding="utf-8-sig"); sj_m = pd.read_csv(os.path.join(MT, "MURIL_HumanVal_joachims.csv"), encoding="utf-8-sig")
PR["Var_ID"] = [f"{r.SentID}_s{r.set_no}.1" for r in PR.itertuples()]
og = sj_g[sj_g["Label"] == 1].set_index("Var_ID").reindex(PR["Var_ID"])[NINE].to_numpy(); om = sj_m[sj_m["Label"] == 1].set_index("Var_ID").reindex(PR["Var_ID"])[NINE].to_numpy()
E["features"] = {"pairs_with_missing_scores": miss, "gpt_max_abs_diff_from_saved_rows": float(np.nanmax(np.abs(XG - og))), "muril_max_abs_diff_from_saved_rows": float(np.nanmax(np.abs(XM["S0"] - om))),
                 "saved_rows_gpt": int(len(sj_g)), "saved_rows_muril": int(len(sj_m)), "pairs_whose_reference_repeats_a_word_form": repeated,
                 "saved_rows_mirror_exactly": bool(np.allclose(sj_g[sj_g["Label"] == 1][NINE].to_numpy(), -sj_g[sj_g["Label"] == 0][NINE].to_numpy()) and np.allclose(sj_m[sj_m["Label"] == 1][NINE].to_numpy(), -sj_m[sj_m["Label"] == 0][NINE].to_numpy()))}
print(json.dumps(E["features"])); save()

# ------------------------------------------------------------------ 4. overlap with training references
print("4. overlap with training")
DIG = str.maketrans("०१२३४५६७८९", "0123456789")
def ckey(s):
    toks = [re.sub(r"[^\w]", "", t.translate(DIG), flags=re.UNICODE) for t in str(s).split()]
    return " ".join(t for t in toks if t)
surp = pd.read_csv(os.path.join(NC, "Muril_surprisal_analysis.csv"), encoding="utf-8-sig", usecols=["Sentence ID", "Type", "Text"])
refs = surp[surp["Type"] == "Reference"]; del surp
loose = collections.defaultdict(set); exact = collections.defaultdict(set)
for sid, t in zip(refs["Sentence ID"], refs["Text"]):
    g = str(sid).rsplit(".", 1)[0]; loose[ckey(t)].add(g); exact[norm(t)].add(g)
gold_pairs = PR["Gold"].unique(); gold_all = I["Gold"].unique()
exc_loose = sorted(set().union(*[loose[ckey(t)] for t in gold_pairs if ckey(t) in loose]))
exc_exact = sorted(set().union(*[exact[norm(t)] for t in gold_pairs if norm(t) in exact]))
saved_exc = set(pd.read_csv(os.path.join(MT, "Excluded_training_groups.csv"), encoding="utf-8-sig")["Excluded_Group_ID"].astype(str))
E["overlap"] = {"distinct_reference_sentences_in_pairs": int(len(gold_pairs)), "found_among_training_references_loose_match": int(sum(ckey(t) in loose for t in gold_pairs)),
                "found_exact_text": int(sum(norm(t) in exact for t in gold_pairs)), "groups_excluded_loose": len(exc_loose), "groups_excluded_exact": len(exc_exact),
                "saved_excluded_groups": len(saved_exc), "loose_equals_saved": set(exc_loose) == saved_exc,
                "all_200_items_distinct_gold": int(len(gold_all)), "all_200_items_gold_found_exact": int(sum(norm(t) in exact for t in gold_all))}
print(json.dumps(E["overlap"])); save()
gid_of = {t: sorted(exact[norm(t)])[0] for t in gold_all if norm(t) in exact}

# ------------------------------------------------------------------ 5. re-fit and agreement measures
print("5. re-fit")
jg = pd.read_csv(P("GPT2", "Post_Processing", "joachims_transformed.csv"), encoding="utf-8-sig")
jm = pd.read_csv(P("MURIL", "Post_Processing", "Feature_Analysis", "Muril_joachims_transformed.csv"), encoding="utf-8-sig")
keep_g = ~jg["Group_ID"].isin(saved_exc).to_numpy(); keep_m = ~jm["Group_ID"].isin(saved_exc).to_numpy()
E["training"] = {"gpt_rows": int(len(jg)), "gpt_rows_after_exclusion": int(keep_g.sum()), "muril_rows": int(len(jm)), "muril_rows_after_exclusion": int(keep_m.sum()),
                 "rows_removed_gpt": int((~keep_g).sum()), "rows_removed_muril": int((~keep_m).sum())}
TG = jg[NINE].to_numpy(dtype=float); yg = jg["Label"].to_numpy(); ym = jm["Label"].to_numpy()
# MuRIL training matrices in the four versions
mf = pd.read_csv(P("MURIL", "Post_Processing", "MURIL", "Muril_surprisal_features.csv"), encoding="utf-8-sig")
row_of = {sid: i for i, sid in enumerate(mf["Sentence ID"].values)}
F0 = mf[NINE].to_numpy(dtype=float); F1 = F0.copy(); F1[:, 8] = np.where(F0[:, 0] != 0, F0[:, 1] / np.where(F0[:, 0] != 0, F0[:, 0], 1), 0)
F2 = np.full_like(F0, np.nan); F3 = np.full_like(F0, np.nan)
print("   streaming MuRIL scores")
with open(P("MURIL", "Post_Processing", "MURIL", "Muril_Clean_Surprisal.json"), encoding="utf-8") as fh:
    for line in fh:
        if not line.strip(): continue
        for gid, g in json.loads(line).items():
            for sid, s in [(gid + ".0", g["reference"])] + [(f"{gid}.{i + 1}", v) for i, v in enumerate(g["variants"])]:
                last = {}; first = {}
                for m in s["metrics"]: last[m["word"]] = m["score"]; first.setdefault(m["word"], m["score"])
                r = row_of[sid]; F2[r] = feats_from(list(last.values()), dominance=True); F3[r] = feats_from(list(first.values()), dominance=True)
ri = jm["Ref_ID"].map(row_of).to_numpy(); vi = jm["Var_ID"].map(row_of).to_numpy(); sgn = np.where(ym == 1, 1.0, -1.0)[:, None]
TM = {"S0": jm[NINE].to_numpy(dtype=float), "S1": sgn * (F1[ri] - F1[vi]), "S2": sgn * (F2[ri] - F2[vi]), "S3": sgn * (F3[ri] - F3[vi])}
del F0, F1, F2, F3, mf

def fit_predict(Xtr, ytr, Xte, cols):
    sc = StandardScaler().fit(Xtr[:, cols]); lr = LogisticRegression(max_iter=2000).fit(sc.transform(Xtr[:, cols]), ytr)
    margin = lr.decision_function(sc.transform(Xte[:, cols]))
    both = np.vstack([Xte[:, cols], -Xte[:, cols]]); yy = np.r_[np.ones(len(Xte)), np.zeros(len(Xte))]
    return margin, float(f1_score(yy, lr.predict(sc.transform(both))))
saved_pp = pd.read_csv(os.path.join(MT, "Model_vs_Human_per_pair.csv"), encoding="utf-8-sig").set_index("Var_ID").reindex(PR["Var_ID"])
saved_sum = pd.read_csv(os.path.join(MT, "Summary_experiments.csv"), encoding="utf-8-sig")
RES = {}; MARG = {}
for name, feats in SUBSETS.items():
    cols = [IDX[f] for f in feats]
    mg, f1g = fit_predict(TG[keep_g], yg[keep_g], XG, cols); mm, f1m = fit_predict(TM["S0"][keep_m], ym[keep_m], XM["S0"], cols)
    MARG[("GPT-2", name)] = mg; MARG[("MuRIL", name)] = mm
    d = {"f1_gpt": f1g, "f1_muril": f1m, "attested_rate_gpt": float((mg > 0).mean()), "attested_rate_muril": float((mm > 0).mean())}
    if name in SAVED_TAG:
        t = SAVED_TAG[name]
        d["saved_f1_gpt"] = float(saved_sum[(saved_sum["Model"] == "GPT") & (saved_sum["Experiment"] == SAVED_EXP[name])]["F1"].iloc[0])
        d["saved_f1_muril"] = float(saved_sum[(saved_sum["Model"] == "MuRIL") & (saved_sum["Experiment"] == SAVED_EXP[name])]["F1"].iloc[0])
        d["choices_equal_to_saved_gpt"] = int(((mg > 0).astype(int) == saved_pp[f"GPT_prefers_gold_{t}"].to_numpy()).sum())
        d["choices_equal_to_saved_muril"] = int(((mm > 0).astype(int) == saved_pp[f"MURIL_prefers_gold_{t}"].to_numpy()).sum())
        d["max_abs_margin_diff_gpt"] = float(np.max(np.abs(mg - saved_pp[f"GPT_margin_{t}"].to_numpy()))); d["max_abs_margin_diff_muril"] = float(np.max(np.abs(mm - saved_pp[f"MURIL_margin_{t}"].to_numpy())))
    RES[name] = d
    print(f"  {name:16s} F1 GPT-2 {f1g:.4f} MuRIL {f1m:.4f}" + (f" | saved {d['saved_f1_gpt']:.4f} {d['saved_f1_muril']:.4f} | choices equal {d['choices_equal_to_saved_gpt']} {d['choices_equal_to_saved_muril']}" if "saved_f1_gpt" in d else ""))
E["refit"] = RES; save()

share = PR["share"].to_numpy(); votes = PR["votes"].to_numpy(); n = len(PR)
maj = np.where(votes > 6, 1, np.where(votes < 6, 0, -1)); untied = maj >= 0
rng = np.random.default_rng(42)
def measures(mg, mm, mask=None):
    mask = np.ones(n, bool) if mask is None else mask
    cg = (mg > 0).astype(int); cm = (mm > 0).astype(int); ut = untied & mask
    ag = cg[ut] == maj[ut]; am = cm[ut] == maj[ut]
    out = {"pairs": int(mask.sum()), "human_share": float(share[mask].mean()), "rate_gpt": float(cg[mask].mean()), "rate_muril": float(cm[mask].mean()),
           "attested_chosen_gpt": int(cg[mask].sum()), "attested_chosen_muril": int(cm[mask].sum()),
           "untied": int(ut.sum()), "majority_agree_gpt": int(ag.sum()), "majority_agree_muril": int(am.sum()),
           "majority_rate_gpt": float(ag.mean()) if ut.sum() else None, "majority_rate_muril": float(am.mean()) if ut.sum() else None,
           "majority_gpt_only": int((ag & ~am).sum()), "majority_muril_only": int((~ag & am).sum()),
           "models_differ": int((cg[mask] != cm[mask]).sum()),
           "abs_dev_gpt": float(np.abs(cg[mask] - share[mask]).mean()), "abs_dev_muril": float(np.abs(cm[mask] - share[mask]).mean())}
    if mask.sum() > 3:
        rg = spearmanr(mg[mask], share[mask]); rm = spearmanr(mm[mask], share[mask])
        out.update({"spearman_gpt": float(rg.statistic), "spearman_p_gpt": float(rg.pvalue), "spearman_muril": float(rm.statistic), "spearman_p_muril": float(rm.pvalue)})
    return out
def boot(mg, mm, reps=10000):
    cg = (mg > 0).astype(int); cm = (mm > 0).astype(int); acc = collections.defaultdict(list)
    for _ in range(reps):
        b = rng.integers(0, n, n); ut = untied[b]
        acc["human_share"].append(share[b].mean()); acc["rate_gpt"].append(cg[b].mean()); acc["rate_muril"].append(cm[b].mean())
        acc["rate_diff_gpt_minus_muril"].append(cg[b].mean() - cm[b].mean())
        acc["gap_to_human_gpt"].append(cg[b].mean() - share[b].mean()); acc["gap_to_human_muril"].append(cm[b].mean() - share[b].mean())
        a1 = (cg[b][ut] == maj[b][ut]).mean(); a2 = (cm[b][ut] == maj[b][ut]).mean()
        acc["majority_rate_gpt"].append(a1); acc["majority_rate_muril"].append(a2); acc["majority_diff_gpt_minus_muril"].append(a1 - a2)
        s1 = spearmanr(mg[b], share[b]).statistic; s2 = spearmanr(mm[b], share[b]).statistic
        acc["spearman_gpt"].append(s1); acc["spearman_muril"].append(s2); acc["spearman_diff_gpt_minus_muril"].append(s1 - s2)
        d1 = np.abs(cg[b] - share[b]).mean(); d2 = np.abs(cm[b] - share[b]).mean()
        acc["abs_dev_diff_gpt_minus_muril"].append(d1 - d2)
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in acc.items()}
print("   agreement measures and item bootstrap")
A = {"all": measures(MARG[("GPT-2", "All nine")], MARG[("MuRIL", "All nine")]), "ci95": boot(MARG[("GPT-2", "All nine")], MARG[("MuRIL", "All nine")])}
a = A["all"]
A["mcnemar_majority_exact_p"] = float(binomtest(a["majority_gpt_only"], a["majority_gpt_only"] + a["majority_muril_only"], 0.5).pvalue)
cg = (MARG[("GPT-2", "All nine")] > 0); cm = (MARG[("MuRIL", "All nine")] > 0)
A["attested_gpt_only"] = int((cg & ~cm).sum()); A["attested_muril_only"] = int((~cg & cm).sum())
A["mcnemar_attested_exact_p"] = float(binomtest(A["attested_gpt_only"], A["attested_gpt_only"] + A["attested_muril_only"], 0.5).pvalue)
A["experimental_only"] = measures(MARG[("GPT-2", "All nine")], MARG[("MuRIL", "All nine")], (PR["Type"] == "exp").to_numpy())
A["by_construction"] = {k: measures(MARG[("GPT-2", "All nine")], MARG[("MuRIL", "All nine")], (PR["Construction"] == k).to_numpy()) for k in sorted(PR["Construction"].unique())}
A["per_subset"] = {name: measures(MARG[("GPT-2", name)], MARG[("MuRIL", name)]) for name in SUBSETS}
sv = saved_pp
A["saved_table_check"] = {"gpt_attested": int(sv["GPT_prefers_gold_Baseline_(All)"].sum()), "muril_attested": int(sv["MURIL_prefers_gold_Baseline_(All)"].sum())}
E["agreement"] = A
print(json.dumps({k: A[k] for k in ("all", "ci95", "mcnemar_majority_exact_p", "attested_gpt_only", "attested_muril_only", "mcnemar_attested_exact_p")}, indent=1)); save()

# ------------------------------------------------------------------ 6. sensitivity
print("6. sensitivity")
SE = {}
for code in ("S1", "S2", "S3"):
    SE[code] = {}
    for name, feats in SUBSETS.items():
        cols = [IDX[f] for f in feats]
        mm, f1m = fit_predict(TM[code][keep_m], ym[keep_m], XM[code], cols)
        m = measures(MARG[("GPT-2", name)], mm); m["f1_muril"] = f1m
        if name == "All nine": m["ci95"] = boot(MARG[("GPT-2", name)], mm, reps=4000)
        SE[code][name] = m
        print(f"  {code} {name:16s} MuRIL rate {m['rate_muril']:.4f} majority {m['majority_rate_muril']:.4f} spearman {m['spearman_muril']:+.3f} F1 {f1m:.4f}")
E["sensitivity"] = SE; save()

# ------------------------------------------------------------------ 7. two items, and treebank labels of the judgment sentences
print("7. items and labels")
tot_g = XG[:, 0]; tot_m = XM["S0"][:, 0]
det = {}
for sid in ("h.1322.5", "h.3536.2"):
    for i in np.flatnonzero((PR["SentID"] == sid).to_numpy()):
        r = PR.iloc[i]
        det[f"{sid}_set{r['set_no']}"] = {"construction": r["Construction"], "context": r["Context"], "attested": r["Gold"], "variant": r["alt"], "votes_for_attested": int(r["votes"]),
                                          "total_difference_gpt": float(tot_g[i]), "total_difference_muril": float(tot_m[i]),
                                          "margin_gpt": float(MARG[("GPT-2", "All nine")][i]), "margin_muril": float(MARG[("MuRIL", "All nine")][i])}
E["items_in_detail"] = det
with open(os.path.join(NC, "word_orders.json"), encoding="utf-8") as fh: wo = json.load(fh)["references"]
with open(P("Qualitative Analysis", "Dependency_Locality", "expanded_word_orders.json"), encoding="utf-8") as fh: wx = json.load(fh)["references"]
I["gid"] = I["Gold"].map(gid_of)
I["label_vg"] = I["gid"].map(lambda g: wx.get(g + ".0") if isinstance(g, str) else None).fillna("not in corpus")
I["label_mv"] = I["gid"].map(lambda g: wo.get(g + ".0") if isinstance(g, str) else None).fillna("not in corpus")
E["treebank_labels_of_items"] = {"verb_group": {k: g["label_vg"].value_counts().to_dict() for k, g in I.groupby("Construction")},
                                 "main_verb": {k: g["label_mv"].value_counts().to_dict() for k, g in I.groupby("Construction")}}
print(json.dumps(E["treebank_labels_of_items"]["verb_group"], indent=1))
out = PR[["set_no", "pos", "SentID", "Type", "Construction", "votes", "share", "Var_ID"]].copy()
out["margin_gpt"] = MARG[("GPT-2", "All nine")]; out["margin_muril"] = MARG[("MuRIL", "All nine")]
out["total_diff_gpt"] = tot_g; out["total_diff_muril"] = tot_m
out.to_csv(os.path.join(HERE, "ch7_pairs.csv"), index=False)
save()
print("DONE")
