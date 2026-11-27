# -*- coding: utf-8 -*-
"""Recompute the word-order transition table (paper Table 10, tab:word_order)
with rows correctly paired on (Ref_ID, Var_ID, Label) and both models on the
same nine predictors.

Mirrors the patched McNema_Test.ipynb exactly (same merge, same DataFrame code
path, same estimator) so the transition table and the McNemar statistics in
Section 4.1 come from one pipeline.
"""
import os, sys, pandas as pd, numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE = "Qualitative Analysis/Non-Canonical Order Classification/"
SC = os.path.dirname(os.path.abspath(__file__)) + "/"
FEATURES = ["Total Surprisal (Sum)", "Max Surprisal (Max)", "Std Dev",
            "Mean Surprisal", "Mean_Q1", "Max_2", "Max_3",
            "Max_Adj_Sum", "Max_Norm_Score"]

df1 = pd.read_csv(BASE + "GPT_joachims_transformed.csv")
df2 = pd.read_csv(BASE + "Muril_joachims_transformed.csv")
pair_key = ["Ref_ID", "Var_ID", "Label"]
merged = df1.merge(df2, on=pair_key, suffixes=("_g", "_m"), how="inner")
print("GPT rows:", len(df1), "| MuRIL rows:", len(df2), "| correctly paired:", len(merged))

wo = pd.read_csv(BASE + "word_orders.csv")
wo.columns = [c.lstrip("\ufeff") for c in wo.columns]
womap = dict(zip(wo["Sentence_ID"].astype(str), wo["Word_Order"]))
merged["ref_wo"] = merged["Ref_ID"].astype(str).map(womap)
merged["var_wo"] = merged["Var_ID"].astype(str).map(womap)

X1 = merged[[f + "_g" for f in FEATURES]].reset_index(drop=True)
X2 = merged[[f + "_m" for f in FEATURES]].reset_index(drop=True)
y = merged["Label"].reset_index(drop=True)
groups = merged["Group_ID_g"].reset_index(drop=True)

pg = np.empty(len(y), int); pm = np.empty(len(y), int)
for tr, te in GroupKFold(n_splits=5).split(X1, y, groups):
    m1 = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X1.iloc[tr], y.iloc[tr])
    m2 = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X2.iloc[tr], y.iloc[tr])
    pg[te] = m1.predict(X1.iloc[te]); pm[te] = m2.predict(X2.iloc[te])

yv = y.values
cg, cm = (pg == yv), (pm == yv)
b, c = int((cg & ~cm).sum()), int((~cg & cm).sum())
print(f"\nGPT accuracy {cg.mean():.4f} | MuRIL accuracy {cm.mean():.4f}")
print(f"b={b:,}  c={c:,}  net edge {b-c:+,}  disagreements {b+c:,} ({100*(b+c)/len(yv):.2f}%)")
print(f"McNemar chi2 (cc) = {(abs(b-c)-1)**2/(b+c):.2f}")

cells = [("GPT Correct, MuRIL Wrong", cg & ~cm),
         ("MuRIL Correct, GPT Wrong", ~cg & cm),
         ("Both Wrong", ~cg & ~cm)]

print("\nTable 10 recomputed (rows aligned, matched 9v9 features)")
print("Published for comparison: 84.0/62.5/14/36 | 61.5/76.4/37/22 | 64.4/84.4/34/14\n")
hdr = f"{'Sub-Condition':<26}{'n(ref OSV|SOV)':>15}{'OSV Retained':>22}{'SOV Retained':>24}{'OSV->SOV':>14}{'SOV->OSV':>14}"
print(hdr); print("-" * len(hdr))
for name, mask in cells:
    sub = merged[mask]
    sub = sub[sub["ref_wo"].isin(["OSV", "SOV"])]
    osv, sov = sub[sub["ref_wo"] == "OSV"], sub[sub["ref_wo"] == "SOV"]
    def pct(d, tgt):
        if len(d) == 0: return (0.0, 0, 0)
        return (100 * (d["var_wo"] == tgt).mean(), int((d["var_wo"] == tgt).sum()), len(d))
    oR, oRn, oN = pct(osv, "OSV"); sR, sRn, sN = pct(sov, "SOV")
    oS, oSn, _ = pct(osv, "SOV");  sO, sOn, _ = pct(sov, "OSV")
    print(f"{name:<26}{len(sub):>15,}{f'{oR:.1f}% ({oRn}/{oN})':>22}{f'{sR:.1f}% ({sRn}/{sN})':>24}"
          f"{f'{oS:.0f}% ({oSn})':>14}{f'{sO:.0f}% ({sOn})':>14}")
