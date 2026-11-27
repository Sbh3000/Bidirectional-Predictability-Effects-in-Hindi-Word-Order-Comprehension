import json, os, sys, io
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
NC = os.path.join(HERE, "..", "Non-Canonical Order Classification")

SUBSETS = {
    "Peak Difficulty": ["Max Surprisal (Max)", "Max_2", "Max_3", "Max_Norm_Score"],
    "Global Load":     ["Total Surprisal (Sum)", "Mean Surprisal", "Mean_Q1"],
    "Variance":        ["Std Dev", "Max_Adj_Sum", "Max_Norm_Score"],
    "Orthogonal":      ["Max Surprisal (Max)", "Mean Surprisal", "Max_Norm_Score"],
    "All Features":    ["Total Surprisal (Sum)", "Max Surprisal (Max)", "Std Dev",
                        "Mean Surprisal", "Mean_Q1", "Max_2", "Max_3",
                        "Max_Adj_Sum", "Max_Norm_Score"],
}

# Paper Table tab:osv_strict, as printed.
PAPER = {  # subset: (GPT CV, MuRIL CV, GPT OSV, MuRIL OSV)
    "Peak Difficulty": (0.9658, 0.9297, 0.8874, 0.9038),
    "Global Load":     (0.9789, 0.9777, 0.9161, 0.9514),
    "Variance":        (0.9355, 0.9095, 0.8069, 0.9049),
    "Orthogonal":      (0.9786, 0.9766, 0.9241, 0.9459),
    "All Features":    (0.9790, 0.9779, 0.9195, 0.9546),
}

with open(os.path.join(NC, "word_orders.json"), encoding="utf-8") as fh:
    wo = json.load(fh)
dep = pd.read_csv(os.path.join(HERE, "dep_lengths.csv"))
has_tree = set(dep["sent_id"])


def ref_key(v):
    v = str(v).strip()
    if "__" not in v:
        return v
    p, rhs = v.split("__", 1)
    return f"{p}__{rhs.split('.', 1)[0]}.0"


def run(df, mask, feats):
    test_groups = df.loc[mask, "Group_ID"].unique()
    tr = df[~df["Group_ID"].isin(test_groups)]
    te = df[mask]
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    cv = cross_validate(pipe, tr[feats], tr["Label"], groups=tr["Group_ID"],
                        cv=GroupKFold(n_splits=5), scoring=["f1"], n_jobs=-1)
    pipe.fit(tr[feats], tr["Label"])
    return cv["test_f1"].mean(), f1_score(te["Label"], pipe.predict(te[feats]),
                                          zero_division=0), len(te)


results = {}
for model, f in [("GPT", "GPT_joachims_transformed.csv"),
                 ("MuRIL", "Muril_joachims_transformed.csv")]:
    df = pd.read_csv(os.path.join(NC, f))
    rk = df["Ref_ID"].map(ref_key); vk = df["Var_ID"].astype(str).str.strip()
    ro = rk.map(wo["references"]).fillna("UNK")
    vo = vk.map(wo["variants"]).fillna("UNK")
    df["_A"] = (ro == "OSV") & (vo == "SOV")
    df["_B"] = ro.str.startswith("O") & vo.str.startswith("S")
    df["_cov"] = rk.isin(has_tree) & vk.isin(has_tree)
    for sub, feats in SUBSETS.items():
        for mname in ("_A", "_B"):
            results[(model, sub, mname, "full")] = run(df, df[mname], feats)
        dfc = df[df["_cov"]]
        results[(model, sub, "_A", "cov")] = run(dfc, dfc["_A"], feats)

print("=" * 100)
print("STRICT F1 BY MASK  (paper prints GPT under mask A and MuRIL under mask B)")
print("=" * 100)
print(f"{'Feature subset':<17}{'GPT maskA':>10}{'GPT maskB':>10}"
      f"{'MuR maskA':>10}{'MuR maskB':>10}   |{'paper GPT':>10}{'paper MuR':>10}")
for sub in SUBSETS:
    ga = results[("GPT", sub, "_A", "full")][1]
    gb = results[("GPT", sub, "_B", "full")][1]
    ma = results[("MuRIL", sub, "_A", "full")][1]
    mb = results[("MuRIL", sub, "_B", "full")][1]
    pg, pm = PAPER[sub][2], PAPER[sub][3]
    flag_g = "OK" if abs(ga - pg) < 5e-4 else "??"
    flag_m = "OK" if abs(mb - pm) < 5e-4 else "??"
    print(f"{sub:<17}{ga:>10.4f}{gb:>10.4f}{ma:>10.4f}{mb:>10.4f}   |"
          f"{pg:>10.4f}{pm:>10.4f}  {flag_g}/{flag_m}")

print()
print("=" * 100)
print("CV F1 ON THE TRAINING REMAINDER")
print("=" * 100)
print(f"{'Feature subset':<17}{'GPT maskA':>10}{'MuR maskB':>10}   |"
      f"{'paper GPT':>10}{'paper MuR':>10}")
for sub in SUBSETS:
    ga = results[("GPT", sub, "_A", "full")][0]
    mb = results[("MuRIL", sub, "_B", "full")][0]
    pg, pm = PAPER[sub][0], PAPER[sub][1]
    print(f"{sub:<17}{ga:>10.4f}{mb:>10.4f}   |{pg:>10.4f}{pm:>10.4f}  "
          f"{'OK' if abs(ga-pg)<5e-4 else '??'}/"
          f"{'OK' if abs(mb-pm)<5e-4 else '??'}")

print()
print("=" * 100)
print("EFFECT OF RESTRICTING TO TREE-COVERED ROWS (mask A, what the dep run used)")
print("=" * 100)
for model in ("GPT", "MuRIL"):
    for sub in ("All Features",):
        full = results[(model, sub, "_A", "full")]
        cov = results[(model, sub, "_A", "cov")]
        print(f"{model:<6}{sub:<15} full rows: CV {full[0]:.4f} strict {full[1]:.4f} "
              f"(n={full[2]})   tree-covered: CV {cov[0]:.4f} strict {cov[1]:.4f} "
              f"(n={cov[2]})")

print()
print("=" * 100)
print("THE THREE GAPS")
print("=" * 100)
g_orth_A = results[("GPT", "Orthogonal", "_A", "full")][1]
g_all_A = results[("GPT", "All Features", "_A", "full")][1]
m_all_A = results[("MuRIL", "All Features", "_A", "full")][1]
m_all_B = results[("MuRIL", "All Features", "_B", "full")][1]
print(f"paper headline  best-to-best, unmatched masks : "
      f"{m_all_B:.4f} - {g_orth_A:.4f} = {m_all_B - g_orth_A:.4f}  (paper says 0.0305)")
print(f"paper footnote  best-to-best, matched mask A  : "
      f"{m_all_A:.4f} - {g_orth_A:.4f} = {m_all_A - g_orth_A:.4f}  (paper says 0.0276)")
print(f"paper sec 4.4   All-vs-All, unmatched masks   : "
      f"{m_all_B:.4f} - {g_all_A:.4f} = {m_all_B - g_all_A:.4f}  (paper says 0.0351)")
print(f"dep experiment  All-vs-All, matched mask A    : "
      f"{m_all_A:.4f} - {g_all_A:.4f} = {m_all_A - g_all_A:.4f}")
