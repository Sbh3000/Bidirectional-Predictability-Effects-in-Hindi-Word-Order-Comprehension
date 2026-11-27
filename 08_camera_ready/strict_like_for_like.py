# -*- coding: utf-8 -*-
"""Table 2 (tab:osv_strict) like-for-like: both models evaluated on the SAME
strict OSV->SOV rows (main-verb rule) and trained on the SAME remainder.

Reproduces the procedure of GPT_WordOrder_Classification_Pipeline.ipynb
(cells 20-24): test = rows whose reference is OSV and variant SOV; train = all
groups except those; CV F1 = mean over GroupKFold(5) folds of
make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)) on the
training remainder (DataFrame input, as in the notebook).

The GPT-2 numbers must reproduce GPT_inference_results.csv; the MuRIL notebook
used a wider O-initial -> S-initial test mask, which is what this replaces.

Also: reference-group bootstrap (10,000, seed 42) of the All-Features
difference and the per-group sign test.

Usage: python -X utf8 strict_like_for_like.py
"""
import os, sys, json, copy
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from scipy.stats import binomtest

sys.stdout.reconfigure(encoding="utf-8")
NC = "Qualitative Analysis/Non-Canonical Order Classification/"
FEX = {
    "Peak Difficulty": ["Max Surprisal (Max)", "Max_2", "Max_3", "Max_Norm_Score"],
    "Global Load": ["Total Surprisal (Sum)", "Mean Surprisal", "Mean_Q1"],
    "Variance": ["Std Dev", "Max_Adj_Sum", "Max_Norm_Score"],
    "Orthogonal": ["Max Surprisal (Max)", "Mean Surprisal", "Max_Norm_Score"],
    "All Features": ["Total Surprisal (Sum)", "Max Surprisal (Max)", "Std Dev", "Mean Surprisal",
                     "Mean_Q1", "Max_2", "Max_3", "Max_Adj_Sum", "Max_Norm_Score"],
}
SAVED_NAME = {"Peak Difficulty": "1. Peak Difficulty", "Global Load": "2. Global Load", "Variance": "3. Variance",
              "Orthogonal": "4. Orthogonal Champions", "All Features": "5. Baseline (All)"}

with open(NC + "word_orders.json", encoding="utf-8") as fh:
    wo = json.load(fh)

def ref_key(v):
    v = str(v).strip(); prefix, rhs = v.split("__", 1)
    return f"{prefix}__{rhs.split('.', 1)[0]}.0"

def load(fname):
    d = pd.read_csv(NC + fname, encoding="utf-8-sig")
    d["ref_order"] = d["Ref_ID"].map(ref_key).map(wo["references"]).fillna("UNK")
    d["var_order"] = d["Var_ID"].astype(str).str.strip().map(wo["variants"]).fillna("UNK")
    return d

OUT = {}
PRED = {}
for tag, fname in (("GPT-2", "GPT_joachims_transformed.csv"), ("MuRIL", "Muril_joachims_transformed.csv")):
    df = load(fname)
    mask = (df["ref_order"] == "OSV") & (df["var_order"] == "SOV")
    test_groups = df.loc[mask, "Group_ID"].unique()
    tr = df[~df["Group_ID"].isin(test_groups)].copy()
    te = df[mask].copy()
    print(f"{tag}: rows {len(df)}  train {len(tr)}  test rows {len(te)}  test groups {len(test_groups)}")
    OUT[tag] = {"test_rows": int(len(te)), "test_groups": int(len(test_groups)), "train_rows": int(len(tr)), "subsets": {}}
    for name, feats in FEX.items():
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        cv = cross_validate(copy.deepcopy(model), tr[feats], tr["Label"], groups=tr["Group_ID"],
                            cv=GroupKFold(n_splits=5), scoring=["f1"], n_jobs=1)
        m = copy.deepcopy(model).fit(tr[feats], tr["Label"])
        pred = m.predict(te[feats])
        f1 = f1_score(te["Label"], pred)
        OUT[tag]["subsets"][name] = {"cv_f1": float(cv["test_f1"].mean()), "strict_f1": float(f1)}
        print(f"   {name:16s} CV F1 {cv['test_f1'].mean():.4f}   strict F1 {f1:.4f}")
        if name == "All Features":
            PRED[tag] = pd.DataFrame({"Ref_ID": te["Ref_ID"].values, "Var_ID": te["Var_ID"].values,
                                      "Group_ID": te["Group_ID"].values, "Label": te["Label"].values, "pred": pred})

# check GPT-2 against the saved notebook output
sg = pd.read_csv(NC + "GPT_inference_results.csv", encoding="utf-8-sig")
print("\nGPT-2 check against GPT_inference_results.csv (CV_F1, O_F1):")
for name, s in SAVED_NAME.items():
    r = sg[sg["Experiment"] == s].iloc[0]
    o = OUT["GPT-2"]["subsets"][name]
    print(f"   {name:16s} saved {r['CV_F1']:.4f} {r['O_F1']:.4f} | refit {o['cv_f1']:.4f} {o['strict_f1']:.4f}")

# same rows?
a = PRED["GPT-2"].set_index(["Ref_ID", "Var_ID", "Label"]); b = PRED["MuRIL"].set_index(["Ref_ID", "Var_ID", "Label"])
assert set(a.index) == set(b.index), "test rows differ between models"
b = b.reindex(a.index)
print("\nSame test rows for both models:", len(a))

# group bootstrap of the All-Features F1 difference (pairs = label-1 rows), and sign test
p1 = a.index.get_level_values("Label") == 1
cg = (a["pred"].values == a.index.get_level_values("Label").values)[p1]
cm = (b["pred"].values == b.index.get_level_values("Label").values)[p1]
grp = a["Group_ID"].values[p1]
codes, inv = np.unique(grp, return_inverse=True); G = len(codes)
n = np.bincount(inv, minlength=G).astype(float)
xg = np.bincount(inv, weights=cg.astype(float), minlength=G); xm = np.bincount(inv, weights=cm.astype(float), minlength=G)
rng = np.random.default_rng(42); idx = rng.integers(0, G, size=(10000, G))
diff = xm[idx].sum(1) / n[idx].sum(1) - xg[idx].sum(1) / n[idx].sum(1)
lo, hi = np.percentile(diff, [2.5, 97.5])
fg = OUT["GPT-2"]["subsets"]["All Features"]["strict_f1"]; fm = OUT["MuRIL"]["subsets"]["All Features"]["strict_f1"]
pg, pm = xg / n, xm / n
mh, gh, ti = int((pm > pg).sum()), int((pg > pm).sum()), int((pm == pg).sum())
p_sign = binomtest(mh, mh + gh).pvalue
print(f"All Features: GPT-2 {fg:.4f}  MuRIL {fm:.4f}  diff {fm - fg:+.4f}  group-bootstrap 95% [{lo:+.4f}, {hi:+.4f}]  ({G} groups)")
print(f"Per-group accuracy: MuRIL higher {mh}, GPT-2 higher {gh}, tied {ti}; exact sign test p = {p_sign:.4f}")
OUT["all_features_diff"] = {"diff": fm - fg, "ci95": [float(lo), float(hi)], "groups": G,
                            "groups_muril_higher": mh, "groups_gpt_higher": gh, "groups_tied": ti, "sign_test_p": float(p_sign)}
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs_26nov", "strict_like_for_like.json"), "w", encoding="utf-8") as fh:
    json.dump(OUT, fh, indent=1)
print("DONE")
