import json
import os
import sys
import io
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

HERE = os.path.dirname(os.path.abspath(__file__))
NC = os.path.join(HERE, "..", "Non-Canonical Order Classification")
DEP_CACHE = os.path.join(HERE, "dep_lengths.csv")
OUT_CSV = os.path.join(HERE, "lr_weights_all_configs.csv")

NINE = ["Total Surprisal (Sum)", "Max Surprisal (Max)", "Std Dev",
        "Mean Surprisal", "Mean_Q1", "Max_2", "Max_3",
        "Max_Adj_Sum", "Max_Norm_Score"]

CONFIGS = {
    "baseline (9 surprisal)": NINE,
    "+ Dep_Mean": NINE + ["Dep_Mean_Diff"],
    "+ Dep_Total + Dep_Mean": NINE + ["Dep_Total_Diff", "Dep_Mean_Diff"],
    "dep only": ["Dep_Total_Diff", "Dep_Mean_Diff"],
}

with open(os.path.join(NC, "word_orders.json"), encoding="utf-8") as fh:
    wo_vm = json.load(fh)
with open(os.path.join(HERE, "expanded_word_orders.json"), encoding="utf-8") as fh:
    wo_vg = json.load(fh)

dep_df = pd.read_csv(DEP_CACHE)
dep_total = dict(zip(dep_df["sent_id"], dep_df["dep_total"]))
dep_mean = dict(zip(dep_df["sent_id"], dep_df["dep_mean"]))


def ref_key(var_id):
    v = str(var_id).strip()
    if "__" not in v:
        return v
    prefix, rhs = v.split("__", 1)
    return f"{prefix}__{rhs.split('.', 1)[0]}.0"


rows_out = []

for model_name, feat_csv in [
    ("GPT", os.path.join(NC, "GPT_joachims_transformed.csv")),
    ("MuRIL", os.path.join(NC, "Muril_joachims_transformed.csv")),
]:
    df = pd.read_csv(feat_csv)
    df["ref_key"] = df["Ref_ID"].map(ref_key)
    df["var_key"] = df["Var_ID"].astype(str).str.strip()
    df["ref_dt"] = df["ref_key"].map(dep_total)
    df["var_dt"] = df["var_key"].map(dep_total)
    df["ref_dm"] = df["ref_key"].map(dep_mean)
    df["var_dm"] = df["var_key"].map(dep_mean)
    sign = np.where(df["Label"] == 1, 1.0, -1.0)
    df["Dep_Total_Diff"] = sign * (df["ref_dt"] - df["var_dt"])
    df["Dep_Mean_Diff"] = sign * (df["ref_dm"] - df["var_dm"])
    df = df[df["Dep_Total_Diff"].notna()].copy()

    for subset_name, wo in [("paper (VM-only, 77 groups)", wo_vm),
                            ("complete-argument (verb-group, 327 groups)", wo_vg)]:
        ref_order = df["ref_key"].map(wo["references"]).fillna("UNK")
        var_order = df["var_key"].map(wo["variants"]).fillna("UNK")
        strict = (ref_order == "OSV") & (var_order == "SOV")
        test_groups = df.loc[strict, "Group_ID"].unique()
        train = df[~df["Group_ID"].isin(test_groups)]

        print(f"\n===== {model_name} — {subset_name} "
              f"(train {len(train)} rows) =====")
        for cfg_name, feats in CONFIGS.items():
            pipe = make_pipeline(StandardScaler(),
                                 LogisticRegression(max_iter=2000))
            pipe.fit(train[feats], train["Label"])
            coefs = pipe.named_steps["logisticregression"].coef_[0]
            w = dict(zip(feats, coefs))
            print(f"  {cfg_name}")
            for f in feats:
                print(f"      {f:<24} {w[f]:+9.4f}")
            for f, c in w.items():
                rows_out.append({"Model": model_name, "Subset": subset_name,
                                 "Config": cfg_name, "Feature": f,
                                 "Weight": round(float(c), 4)})

pd.DataFrame(rows_out).to_csv(OUT_CSV, index=False)
print(f"\nSaved -> {OUT_CSV}")
