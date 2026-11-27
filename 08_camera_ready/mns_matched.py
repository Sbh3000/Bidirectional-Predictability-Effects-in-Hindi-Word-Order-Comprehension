# -*- coding: utf-8 -*-
"""Max_Norm_Score is defined differently in the two feature files:
GPT-2 = max_i s_i / sum_i s_i ; MuRIL = max_i (s_i / c_i).
Recompute MuRIL's Max_Norm_Score in GPT-2's definition and re-run the
logistic-regression cells of the whole-corpus grid (5-fold GroupKFold,
mean fold F1, StandardScaler + LR) for the two subsets that contain it.
S0 (as used) must reproduce the paper's LR column (0.9294, 0.9095).

Usage: python -X utf8 mns_matched.py
"""
import os, sys, json
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression

sys.stdout.reconfigure(encoding="utf-8")
R = ""
NINE = ["Total Surprisal (Sum)", "Max Surprisal (Max)", "Std Dev", "Mean Surprisal", "Mean_Q1",
        "Max_2", "Max_3", "Max_Adj_Sum", "Max_Norm_Score"]
SUB = {"Peak Difficulty": ["Max Surprisal (Max)", "Max_2", "Max_3", "Max_Norm_Score"],
       "Variance": ["Std Dev", "Max_Adj_Sum", "Max_Norm_Score"],
       "Orthogonal": ["Max Surprisal (Max)", "Mean Surprisal", "Max_Norm_Score"],
       "All Features": NINE}

jm = pd.read_csv(R + "MURIL/Post_Processing/Feature_Analysis/Muril_joachims_transformed.csv", encoding="utf-8-sig")
mf = pd.read_csv(R + "MURIL/Post_Processing/MURIL/Muril_surprisal_features.csv", encoding="utf-8-sig")
row = {s: i for i, s in enumerate(mf["Sentence ID"].values)}
ri = jm["Ref_ID"].map(row).to_numpy(); vi = jm["Var_ID"].map(row).to_numpy()
assert not np.isnan(ri.astype(float)).any() and not np.isnan(vi.astype(float)).any()
sign = np.where(jm["Label"].to_numpy() == 1, 1.0, -1.0)
F = mf[NINE].to_numpy(dtype=float)
# check: S0 Max_Norm_Score difference reproduces the Joachims column
s0 = sign * (F[ri, 8] - F[vi, 8])
print("S0 reconstruction max abs error:", float(np.abs(s0 - jm["Max_Norm_Score"].to_numpy()).max()))
dom = np.where(F[:, 0] != 0, F[:, 1] / np.where(F[:, 0] != 0, F[:, 0], 1), 0.0)
X1 = jm.copy(); X1["Max_Norm_Score"] = sign * (dom[ri] - dom[vi])

y = jm["Label"]; g = jm["Group_ID"]
OUT = {}
for tag, X in (("S0 as used (max per sub-word)", jm), ("S1 GPT-2 definition (max/total)", X1)):
    OUT[tag] = {}
    for name, feats in SUB.items():
        cv = cross_validate(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)), X[feats], y,
                            groups=g, cv=GroupKFold(n_splits=5), scoring=["f1"], n_jobs=1)
        OUT[tag][name] = float(cv["test_f1"].mean())
        print(f"MuRIL {tag:34s} {name:16s} LR F1 {cv['test_f1'].mean():.4f}")
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs_26nov", "mns_matched.json"), "w") as fh:
    json.dump(OUT, fh, indent=1)
print("DONE")
