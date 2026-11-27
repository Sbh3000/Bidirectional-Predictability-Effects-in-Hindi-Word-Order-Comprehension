# -*- coding: utf-8 -*-
"""Recompute the whole-corpus logistic-regression weights (paper Table
`tab:lr_weights`) with (a) rows correctly aligned on (Ref_ID, Var_ID, Label)
and (b) both models on the same nine features.  Otherwise replicates
MURIL/Post_Processing/Feature_Analysis/Logistic_Regression_Weights.ipynb:
StandardScaler + LogisticRegression(max_iter=2000), GroupKFold(5), coefficients
averaged over the five training folds.

Also prints the GPT coefficients with Peak_ZScore retained (the published
configuration) so the two can be compared."""
import pandas as pd, numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression

BASE = "Qualitative Analysis/Non-Canonical Order Classification/"
FEATS9 = ["Total Surprisal (Sum)", "Max Surprisal (Max)", "Std Dev", "Mean Surprisal",
          "Mean_Q1", "Max_2", "Max_3", "Max_Adj_Sum", "Max_Norm_Score"]

g = pd.read_csv(BASE + "GPT_joachims_transformed.csv")
m = pd.read_csv(BASE + "Muril_joachims_transformed.csv")
g["_k"] = g["Ref_ID"].astype(str) + "||" + g["Var_ID"].astype(str) + "||" + g["Label"].astype(str)
m["_k"] = m["Ref_ID"].astype(str) + "||" + m["Var_ID"].astype(str) + "||" + m["Label"].astype(str)
mg = g.merge(m, on="_k", suffixes=("_g", "_m"), how="inner")
assert (mg["Label_g"].values == mg["Label_m"].values).all()
y = mg["Label_g"].values
groups = mg["Group_ID_g"].values
print("paired rows:", len(mg), "| groups:", pd.Series(groups).nunique())

Xg9 = mg[[f + "_g" for f in FEATS9]].values
Xm9 = mg[[f + "_m" for f in FEATS9]].values
Xg10 = np.column_stack([Xg9, mg["Peak_ZScore"].values])
NAMES10 = FEATS9 + ["Peak_ZScore"]


def cv_weights(X, names):
    gkf = GroupKFold(n_splits=5)
    ws = []
    for tr, _ in gkf.split(X, y, groups):
        pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X[tr], y[tr])
        ws.append(pipe.named_steps["logisticregression"].coef_[0])
    return pd.Series(np.mean(ws, axis=0), index=names)


wg9 = cv_weights(Xg9, FEATS9)
wm9 = cv_weights(Xm9, FEATS9)
wg10 = cv_weights(Xg10, NAMES10)

published_gpt = {"Total Surprisal (Sum)": -13.7589, "Mean Surprisal": -1.4340, "Max Surprisal (Max)": 1.1634,
                 "Mean_Q1": 0.6642, "Max_Norm_Score": -0.5311, "Std Dev": 0.0594, "Max_2": 0.1348,
                 "Max_3": 0.0983, "Max_Adj_Sum": -0.0155}
published_muril = {"Total Surprisal (Sum)": -14.9408, "Mean Surprisal": -9.5913, "Max Surprisal (Max)": -1.8547,
                   "Mean_Q1": 1.4969, "Max_Norm_Score": -0.5129, "Std Dev": 5.3379, "Max_2": -0.6193,
                   "Max_3": 0.0197, "Max_Adj_Sum": 0.3297}

print("\n%-22s %10s %10s %10s | %10s %10s" % ("feature", "GPT pub", "GPT 10f", "GPT 9f", "MuRIL pub", "MuRIL 9f"))
for f in FEATS9:
    print("%-22s %+10.4f %+10.4f %+10.4f | %+10.4f %+10.4f" % (f, published_gpt[f], wg10[f], wg9[f], published_muril[f], wm9[f]))
print("%-22s %10s %+10.4f %10s | %10s %10s" % ("Peak_ZScore", "(omitted)", wg10["Peak_ZScore"], "--", "--", "--"))
print("\nsign flips between GPT 10f and GPT 9f:", [f for f in FEATS9 if np.sign(wg10[f]) != np.sign(wg9[f])])
print("max |GPT 9f - GPT 10f|:", float((wg9 - wg10[FEATS9]).abs().max()))
print("max |MuRIL 9f - published|:", float(max(abs(wm9[f] - published_muril[f]) for f in FEATS9)))
