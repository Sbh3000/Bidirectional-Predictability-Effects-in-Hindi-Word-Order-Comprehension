"""Chapter 5 evidence (read-only on the research files).

Re-fits the held-out object-fronting evaluation with logistic regression:
  - strict set (main-verb rule) and expanded set (verb-group rule), both models,
    six feature sets, the SAME test pairs for both models;
  - checks against every saved result that exists for these configurations;
  - reference-group bootstrap intervals for the difference between the models;
  - the MuRIL notebook's wider selection (O-initial -> S-initial);
  - the three exposure conditions (strict hold-out, groups included, all rows);
  - coefficients of the all-nine fit; per-group accuracy;
  - sensitivity: MuRIL features in GPT-2's definitions (S1-S3 of Chapter 4).

Usage:  python ch5_verify.py <project_root>
Writes: ch5_evidence.json, ch5_pairs_strict.csv, ch5_pairs_expanded.csv
"""
import sys, io, json, os, collections
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
import sklearn

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
ROOT = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
P = lambda *p: os.path.join(ROOT, *p)
NC = P("Qualitative Analysis", "Non-Canonical Order Classification")
DL = P("Qualitative Analysis", "Dependency_Locality")
FT = P("Qualitative Analysis", "OSV_to_SOV_Full_Train", "outputs")
E = {"sklearn_version": sklearn.__version__}
NINE = ["Total Surprisal (Sum)", "Max Surprisal (Max)", "Std Dev", "Mean Surprisal", "Mean_Q1", "Max_2", "Max_3", "Max_Adj_Sum", "Max_Norm_Score"]
IDX = {f: i for i, f in enumerate(NINE)}
SUBSETS = {
    "Total only": ["Total Surprisal (Sum)"],
    "Peak Difficulty": ["Max Surprisal (Max)", "Max_2", "Max_3", "Max_Norm_Score"],
    "Global Load": ["Total Surprisal (Sum)", "Mean Surprisal", "Mean_Q1"],
    "Variance": ["Std Dev", "Max_Adj_Sum", "Max_Norm_Score"],
    "Orthogonal": ["Max Surprisal (Max)", "Mean Surprisal", "Max_Norm_Score"],
    "All nine": NINE,
}
SAVED = {"Peak Difficulty": "1. Peak Difficulty", "Global Load": "2. Global Load", "Variance": "3. Variance",
         "Orthogonal": "4. Orthogonal Champions", "All nine": "5. Baseline (All)"}

def save():
    with open(os.path.join(HERE, "ch5_evidence.json"), "w", encoding="utf-8") as fh:
        json.dump(E, fh, ensure_ascii=False, indent=1)

def gpt_like(vals):
    s = np.asarray(vals, dtype=float); n = len(s)
    srt = np.sort(s)[::-1]; q = max(1, int(np.ceil(n * 0.25)))
    adj = np.max(s[:-1] + s[1:]) if n > 1 else s.max()
    tot = s.sum()
    return [tot, s.max(), s.std(), s.mean(), srt[:q].mean(), srt[1] if n > 1 else 0, srt[2] if n > 2 else 0, adj, s.max() / tot if tot != 0 else 0]

# ------------------------------------------------------------------ data
print("loading")
jg = pd.read_csv(P("GPT2", "Post_Processing", "joachims_transformed.csv"), encoding="utf-8-sig")
jm = pd.read_csv(P("MURIL", "Post_Processing", "Feature_Analysis", "Muril_joachims_transformed.csv"), encoding="utf-8-sig")
mf = pd.read_csv(P("MURIL", "Post_Processing", "MURIL", "Muril_surprisal_features.csv"), encoding="utf-8-sig")
row_of = {sid: i for i, sid in enumerate(mf["Sentence ID"].values)}
F0 = mf[NINE].to_numpy(dtype=float)
F1 = F0.copy(); F1[:, 8] = np.where(F0[:, 0] != 0, F0[:, 1] / np.where(F0[:, 0] != 0, F0[:, 0], 1), 0)
F2 = np.full_like(F0, np.nan); F3 = np.full_like(F0, np.nan)
print("streaming MuRIL scores for the word-form versions")
with open(P("MURIL", "Post_Processing", "MURIL", "Muril_Clean_Surprisal.json"), encoding="utf-8") as fh:
    for line in fh:
        if not line.strip():
            continue
        for gid, g in json.loads(line).items():
            for sid, s in [(gid + ".0", g["reference"])] + [(f"{gid}.{i + 1}", v) for i, v in enumerate(g["variants"])]:
                last = {}; first = {}
                for m in s["metrics"]:
                    last[m["word"]] = m["score"]; first.setdefault(m["word"], m["score"])
                r = row_of[sid]; F2[r] = gpt_like(list(last.values())); F3[r] = gpt_like(list(first.values()))
ri = jm["Ref_ID"].map(row_of).to_numpy(); vi = jm["Var_ID"].map(row_of).to_numpy()
sign = np.where(jm["Label"].to_numpy() == 1, 1.0, -1.0)[:, None]
XM = {"S0": jm[NINE].to_numpy(dtype=float)}
for code, F in (("S1", F1), ("S2", F2), ("S3", F3)):
    XM[code] = sign * (F[ri] - F[vi])
XG = jg[NINE].to_numpy(dtype=float)
del F0, F1, F2, F3

with open(os.path.join(NC, "word_orders.json"), encoding="utf-8") as fh:
    wo = json.load(fh)
with open(os.path.join(DL, "expanded_word_orders.json"), encoding="utf-8") as fh:
    wx = json.load(fh)
def ref_key(v):
    v = str(v).strip(); prefix, rhs = v.split("__", 1)
    return f"{prefix}__{rhs.split('.', 1)[0]}.0"
FR = {}
for tag, j in (("GPT-2", jg), ("MuRIL", jm)):
    rk = j["Ref_ID"].map(ref_key); vk = j["Var_ID"].astype(str).str.strip()
    d = {"y": j["Label"].to_numpy(), "g": j["Group_ID"].to_numpy(), "ref": j["Ref_ID"].to_numpy(), "var": j["Var_ID"].to_numpy()}
    for rule, src in (("mv", wo), ("vg", wx)):
        d["ro_" + rule] = rk.map(src["references"]).fillna("UNK").to_numpy(); d["vo_" + rule] = vk.map(src["variants"]).fillna("UNK").to_numpy()
    d["strict"] = (d["ro_mv"] == "OSV") & (d["vo_mv"] == "SOV")
    d["expanded"] = (d["ro_vg"] == "OSV") & (d["vo_vg"] == "SOV")
    d["loose"] = pd.Series(d["ro_mv"]).str.startswith("O").to_numpy() & pd.Series(d["vo_mv"]).str.startswith("S").to_numpy()
    FR[tag] = d

def fit(X, y, tr, te, cols):
    sc = StandardScaler().fit(X[np.ix_(tr, cols)]); lr = LogisticRegression(max_iter=2000).fit(sc.transform(X[np.ix_(tr, cols)]), y[tr])
    pred = lr.predict(sc.transform(X[np.ix_(te, cols)]))
    return pred, lr.coef_[0].copy(), float(lr.intercept_[0])

def run(tag, X, setname, train_rule="holdout"):
    d = FR[tag]; mask = d[setname]; te = np.flatnonzero(mask)
    tg = np.unique(d["g"][mask])
    if train_rule == "holdout":
        tr = np.flatnonzero(~np.isin(d["g"], tg))
    elif train_rule == "group_included":
        tr = np.flatnonzero(~mask)
    else:
        tr = np.arange(len(mask))
    out = {"test_rows": int(len(te)), "test_groups": int(len(tg)), "train_rows": int(len(tr)), "subsets": {}}
    preds = {}
    for name, feats in SUBSETS.items():
        cols = [IDX[f] for f in feats]
        pred, coef, ic = fit(X, d["y"], tr, te, cols)
        yte = d["y"][te]
        out["subsets"][name] = {"f1": float(f1_score(yte, pred)), "acc": float((pred == yte).mean())}
        if name == "All nine":
            out["coef_all_nine"] = dict(zip(NINE, coef.tolist())); out["intercept_all_nine"] = ic
        preds[name] = pd.DataFrame({"Ref_ID": d["ref"][te], "Var_ID": d["var"][te], "Group_ID": d["g"][te], "Label": yte, "pred": pred})
    return out, preds

rng = np.random.default_rng(42)
def pair_table(pg, pm):
    """pg, pm: prediction frames (rows = signed rows). Pair = label-1 row classified as reference."""
    a = pg[pg["Label"] == 1].set_index(["Ref_ID", "Var_ID"]); b = pm[pm["Label"] == 1].set_index(["Ref_ID", "Var_ID"])
    assert set(a.index) == set(b.index)
    b = b.reindex(a.index)
    cg = (a["pred"] == 1).to_numpy(); cm = (b["pred"] == 1).to_numpy(); grp = a["Group_ID"].to_numpy()
    codes, inv = np.unique(grp, return_inverse=True); G = len(codes)
    n = np.bincount(inv, minlength=G).astype(float); xg = np.bincount(inv, weights=cg.astype(float), minlength=G); xm = np.bincount(inv, weights=cm.astype(float), minlength=G)
    idx = rng.integers(0, G, size=(10000, G))
    nn = n[idx].sum(1); dg = xg[idx].sum(1) / nn; dm = xm[idx].sum(1) / nn
    diff = dm - dg
    pgm = xg / n; pmm = xm / n
    return {"pairs": int(len(cg)), "groups": int(G), "acc_gpt": float(cg.mean()), "acc_muril": float(cm.mean()),
            "diff_muril_minus_gpt": float(cm.mean() - cg.mean()),
            "ci95_diff": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
            "ci95_gpt": [float(np.percentile(dg, 2.5)), float(np.percentile(dg, 97.5))], "ci95_muril": [float(np.percentile(dm, 2.5)), float(np.percentile(dm, 97.5))],
            "share_of_resamples_with_muril_ahead": float((diff > 0).mean()),
            "both_correct": int((cg & cm).sum()), "gpt_only": int((cg & ~cm).sum()), "muril_only": int((~cg & cm).sum()), "both_wrong": int((~cg & ~cm).sum()),
            "group_mean_acc_gpt": float(pgm.mean()), "group_mean_acc_muril": float(pmm.mean()),
            "groups_muril_higher": int((pmm > pgm).sum()), "groups_gpt_higher": int((pgm > pmm).sum()), "groups_tied": int((pgm == pmm).sum())}, (a.index, cg, cm, grp)

# ------------------------------------------------------------------ 1. held-out sets, both models, as used
print("1. held-out evaluation, features as used")
H = {}; KEEP = {}
for setname in ("strict", "expanded"):
    og, pg = run("GPT-2", XG, setname); om, pm = run("MuRIL", XM["S0"], setname)
    H[setname] = {"GPT-2": og, "MuRIL": om, "paired": {}}
    for name in SUBSETS:
        t, raw = pair_table(pg[name], pm[name]); H[setname]["paired"][name] = t
        if name == "All nine":
            idx, cg, cm, grp = raw
            pd.DataFrame({"Ref_ID": [i[0] for i in idx], "Var_ID": [i[1] for i in idx], "Group_ID": grp, "gpt_correct": cg, "muril_correct": cm}).to_csv(os.path.join(HERE, f"ch5_pairs_{setname}.csv"), index=False)
        print(f"  {setname:8s} {name:16s} GPT-2 {t['acc_gpt']:.4f}  MuRIL {t['acc_muril']:.4f}  diff {t['diff_muril_minus_gpt']:+.4f}  CI [{t['ci95_diff'][0]:+.4f}, {t['ci95_diff'][1]:+.4f}]")
    KEEP[setname] = (pg, pm)
# reference has the higher total: how often?
for setname in ("strict", "expanded"):
    for tag, X in (("GPT-2", XG), ("MuRIL", XM["S0"])):
        d = FR[tag]; m = d[setname] & (d["y"] == 1)
        H[setname][tag]["share_of_pairs_with_reference_total_higher"] = float((X[m, 0] > 0).mean())
        H[setname][tag]["mean_total_difference_ref_minus_var"] = float(X[m, 0].mean())
E["heldout"] = H; save()

# overlap of the two sets, and object-fronted material left in training under the strict protocol
ks = set(zip(FR["GPT-2"]["ref"][FR["GPT-2"]["strict"]], FR["GPT-2"]["var"][FR["GPT-2"]["strict"]]))
kx = set(zip(FR["GPT-2"]["ref"][FR["GPT-2"]["expanded"]], FR["GPT-2"]["var"][FR["GPT-2"]["expanded"]]))
d = FR["GPT-2"]; sg = np.unique(d["g"][d["strict"]]); xg_ = np.unique(d["g"][d["expanded"]])
in_train = ~np.isin(d["g"], sg)
E["set_overlap"] = {"strict_pairs": len(ks), "expanded_pairs": len(kx), "pairs_in_both": len(ks & kx),
                    "strict_groups": int(len(sg)), "expanded_groups": int(len(xg_)), "groups_in_both": int(len(set(sg) & set(xg_))),
                    "strict_groups_labelled_SOV_or_OSV_by_verb_group_rule": int(sum(wx["references"].get(g + ".0") in ("SOV", "OSV") for g in sg)),
                    "strict_groups_labelled_OSV_by_verb_group_rule": int(sum(wx["references"].get(g + ".0") == "OSV" for g in sg)),
                    "expanded_OSV_to_SOV_pairs_left_in_training_under_strict_protocol": int((d["expanded"] & in_train & (d["y"] == 1)).sum()),
                    "groups_with_OSV_reference_verb_group_left_in_training_under_strict_protocol": int(len(np.unique(d["g"][(d["ro_vg"] == "OSV") & in_train]))),
                    "groups_with_OSV_reference_main_verb_left_in_training_under_strict_protocol": int(len(np.unique(d["g"][(d["ro_mv"] == "OSV") & in_train])))}
print(json.dumps(E["set_overlap"], indent=1)); save()

# ------------------------------------------------------------------ 2. checks against saved results
print("2. checks against saved results")
C = {}
sg_ = pd.read_csv(os.path.join(NC, "GPT_inference_results.csv"), encoding="utf-8-sig"); sm_ = pd.read_csv(os.path.join(NC, "MURIL_inference_results.csv"), encoding="utf-8-sig")
C["gpt_strict_vs_notebook"] = {n: {"refit_f1": H["strict"]["GPT-2"]["subsets"][n]["f1"], "saved_f1": float(sg_.loc[sg_["Experiment"] == s, "O_F1"].iloc[0]), "saved_cv_f1": float(sg_.loc[sg_["Experiment"] == s, "CV_F1"].iloc[0])} for n, s in SAVED.items()}
ol, pl = run("MuRIL", XM["S0"], "loose")
C["muril_loose_vs_notebook"] = {n: {"refit_f1": ol["subsets"][n]["f1"], "saved_f1": float(sm_.loc[sm_["Experiment"] == s, "O_F1"].iloc[0]), "saved_cv_f1": float(sm_.loc[sm_["Experiment"] == s, "CV_F1"].iloc[0]), "rows": ol["test_rows"], "groups": ol["test_groups"]} for n, s in SAVED.items()}
olg, _ = run("GPT-2", XG, "loose")
C["gpt_loose_refit"] = {n: olg["subsets"][n]["f1"] for n in SAVED}
dl = pd.read_csv(os.path.join(DL, "dep_locality_results.csv"), encoding="utf-8-sig"); dx = pd.read_csv(os.path.join(DL, "dep_locality_expanded_results.csv"), encoding="utf-8-sig")
C["all_nine_vs_locality_scripts"] = {
    "strict": {t: {"refit": H["strict"][k]["subsets"]["All nine"]["f1"], "saved": float(dl[(dl["Model"] == t) & dl["Experiment"].str.startswith("All-9 (baseline")]["O_F1"].iloc[0])} for t, k in (("GPT", "GPT-2"), ("MuRIL", "MuRIL"))},
    "expanded": {t: {"refit": H["expanded"][k]["subsets"]["All nine"]["f1"], "saved": float(dx[(dx["Model"] == t) & dx["Experiment"].str.startswith("All-9 (baseline")]["O_F1"].iloc[0])} for t, k in (("GPT", "GPT-2"), ("MuRIL", "MuRIL"))}}
lw = pd.read_csv(os.path.join(DL, "lr_weights_all_configs.csv"), encoding="utf-8-sig")
C["coefficients_vs_saved"] = {}
for t, k in (("GPT", "GPT-2"), ("MuRIL", "MuRIL")):
    s = lw[(lw["Model"] == t) & lw["Subset"].str.startswith("paper") & lw["Config"].str.startswith("baseline")].set_index("Feature")["Weight"]
    C["coefficients_vs_saved"][k] = {f: {"refit": H["strict"][k]["coef_all_nine"][f], "saved": float(s[f])} for f in NINE}
ra = pd.read_csv(os.path.join(FT, "results_all.csv"), encoding="utf-8-sig")
C["saved_exposure_grid"] = {"rows": len(ra), "by_lm_condition": {f"{a}|{b}": int(n) for (a, b), n in ra.groupby(["LM", "Condition"]).size().items()},
                            "gpt_strict_holdout_f1": {exp: {r["Model"]: float(r["OSV_SOV_F1"]) for _, r in ra[(ra["LM"] == "GPT") & (ra["Condition"] == "strict_holdout") & (ra["Experiment"] == exp)].iterrows()} for exp in ra["Experiment"].unique()},
                            "gpt_all_train_f1": {exp: {r["Model"]: float(r["OSV_SOV_F1"]) for _, r in ra[(ra["LM"] == "GPT") & (ra["Condition"] == "all_train") & (ra["Experiment"] == exp)].iterrows()} for exp in ra["Experiment"].unique()}}
E["checks"] = C; save()
for n in SAVED:
    print(f"  GPT strict {n:16s} refit {C['gpt_strict_vs_notebook'][n]['refit_f1']:.6f} saved {C['gpt_strict_vs_notebook'][n]['saved_f1']:.6f} | MuRIL loose refit {C['muril_loose_vs_notebook'][n]['refit_f1']:.6f} saved {C['muril_loose_vs_notebook'][n]['saved_f1']:.6f}")
print("  all nine vs locality scripts:", json.dumps(C["all_nine_vs_locality_scripts"]))

# ------------------------------------------------------------------ 3. exposure conditions (all nine)
print("3. exposure conditions")
X_ = {}
for cond in ("holdout", "group_included", "all_train"):
    og, pg = run("GPT-2", XG, "strict", cond); om, pm = run("MuRIL", XM["S0"], "strict", cond)
    t, _ = pair_table(pg["All nine"], pm["All nine"])
    X_[cond] = {"train_rows_gpt": og["train_rows"], "train_rows_muril": om["train_rows"], "acc_gpt": t["acc_gpt"], "acc_muril": t["acc_muril"],
                "gpt_all_subsets_f1": {n: og["subsets"][n]["f1"] for n in SUBSETS}, "muril_all_subsets_f1": {n: om["subsets"][n]["f1"] for n in SUBSETS}}
    for lm, pr, fn in (("gpt", pg, "GPT"), ("muril", pm, "MuRIL")):
        sv = pd.read_csv(os.path.join(FT, "predictions", f"{fn}_{'strict_holdout' if cond == 'holdout' else cond}_5_Logistic-Regression.csv"), encoding="utf-8-sig")
        m = pr["All nine"].merge(sv[["Var_ID", "Label", "Predicted"]], on=["Var_ID", "Label"], how="inner")
        X_[cond][f"{lm}_saved_rows"] = len(sv); X_[cond][f"{lm}_refit_equals_saved_predictions"] = int((m["pred"] == m["Predicted"]).sum())
        X_[cond][f"{lm}_saved_accuracy"] = float((sv["Label"] == sv["Predicted"]).mean())
    if cond != "holdout":
        for lm, pr, base in (("gpt", pg, KEEP["strict"][0]), ("muril", pm, KEEP["strict"][1])):
            X_[cond][f"{lm}_predictions_differing_from_holdout"] = int((pr["All nine"]["pred"].to_numpy() != base["All nine"]["pred"].to_numpy()).sum())
    print(f"  {cond:15s} GPT-2 {t['acc_gpt']:.4f} MuRIL {t['acc_muril']:.4f}")
E["exposure"] = X_; save()

# ------------------------------------------------------------------ 4. sensitivity: MuRIL in GPT-2's definitions
print("4. sensitivity")
S = {}
for setname in ("strict", "expanded"):
    S[setname] = {}
    pg = KEEP[setname][0]
    for code in ("S1", "S2", "S3"):
        om, pm = run("MuRIL", XM[code], setname)
        S[setname][code] = {}
        for name in SUBSETS:
            t, _ = pair_table(pg[name], pm[name])
            S[setname][code][name] = {k: t[k] for k in ("acc_gpt", "acc_muril", "diff_muril_minus_gpt", "ci95_diff", "share_of_resamples_with_muril_ahead", "gpt_only", "muril_only")}
            print(f"  {setname:8s} {code} {name:16s} MuRIL {t['acc_muril']:.4f}  GPT-2 {t['acc_gpt']:.4f}  diff {t['diff_muril_minus_gpt']:+.4f}  CI [{t['ci95_diff'][0]:+.4f}, {t['ci95_diff'][1]:+.4f}]")
E["sensitivity"] = S; save()

# ------------------------------------------------------------------ 5. saved exported predictions, per group
print("5. saved exported predictions")
sp = {}
pgs = pd.read_csv(os.path.join(NC, "GPT_predictions_OSV_to_SOV.csv"), encoding="utf-8-sig"); pms = pd.read_csv(os.path.join(NC, "Muril_predictions_O-start_to_SOV.csv"), encoding="utf-8-sig")
for df in (pgs, pms):
    df["Group_ID"] = df["Var_ID"].str.rsplit(".", n=1).str[0]; df["pred"] = df["Predicted"]
t, raw = pair_table(pgs, pms)
sp["exported_files"] = t
idx, cg, cm, grp = raw
in_sample = np.array([wx["references"].get(g + ".0") in ("SOV", "OSV") for g in grp])
def per_group(cg, cm, grp, keep):
    f = pd.DataFrame({"g": grp[keep], "cg": cg[keep], "cm": cm[keep]}).groupby("g").mean()
    return {"groups": int(len(f)), "group_mean_acc_gpt": float(f["cg"].mean()), "group_mean_acc_muril": float(f["cm"].mean()),
            "muril_higher": int((f["cm"] > f["cg"]).sum()), "gpt_higher": int((f["cg"] > f["cm"]).sum()), "tied": int((f["cg"] == f["cm"]).sum())}
sp["exported_files_groups_inside_profile_sample"] = per_group(cg, cm, grp, in_sample)
al = pd.read_csv(os.path.join(HERE, "ch5_pairs_strict.csv"))
ins = np.array([wx["references"].get(g + ".0") in ("SOV", "OSV") for g in al["Group_ID"]])
sp["all_nine_refit_groups_inside_profile_sample"] = per_group(al["gpt_correct"].to_numpy(), al["muril_correct"].to_numpy(), al["Group_ID"].to_numpy(), ins)
ex = "fullnews_id_2484342_date_28_5_2004__9"
sp["example_" + ex] = {"exported": {"gpt": pgs[(pgs["Group_ID"] == ex)][["Var_ID", "Label", "Predicted"]].to_dict(orient="records"), "muril": pms[(pms["Group_ID"] == ex)][["Var_ID", "Label", "Predicted"]].to_dict(orient="records")},
                       "all_nine_refit": al[al["Group_ID"] == ex].to_dict(orient="records")}
E["saved_predictions"] = sp; save()
print(json.dumps({k: v for k, v in sp.items() if not k.startswith("example")}, indent=1))
print("DONE")
