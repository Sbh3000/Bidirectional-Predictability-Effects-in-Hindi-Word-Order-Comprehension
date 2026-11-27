import json, os, sys, io
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
NC = os.path.join(HERE, "..", "Non-Canonical Order Classification")
OUT = os.path.join(HERE, "dep_locality_overall_results.csv")

NINE = ["Total Surprisal (Sum)", "Max Surprisal (Max)", "Std Dev",
        "Mean Surprisal", "Mean_Q1", "Max_2", "Max_3",
        "Max_Adj_Sum", "Max_Norm_Score"]

CONFIGS = {
    "All-9 (baseline)": NINE,
    "All-9 + Dep_Total": NINE + ["Dep_Total_Diff"],
    "All-9 + Dep_Mean": NINE + ["Dep_Mean_Diff"],
    "All-9 + Dep_Total + Dep_Mean": NINE + ["Dep_Total_Diff", "Dep_Mean_Diff"],
    "Dep only (Total + Mean)": ["Dep_Total_Diff", "Dep_Mean_Diff"],
}

dep = pd.read_csv(os.path.join(HERE, "dep_lengths.csv"))
dep_total = dict(zip(dep["sent_id"], dep["dep_total"]))
dep_mean = dict(zip(dep["sent_id"], dep["dep_mean"]))


def ref_key(v):
    v = str(v).strip()
    if "__" not in v:
        return v
    p, rhs = v.split("__", 1)
    return f"{p}__{rhs.split('.', 1)[0]}.0"


def cv_f1(df, feats):
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    cv = cross_validate(pipe, df[feats], df["Label"], groups=df["Group_ID"],
                        cv=GroupKFold(n_splits=5), scoring=["f1", "accuracy"],
                        n_jobs=-1)
    return cv["test_f1"].mean(), cv["test_accuracy"].mean()


rows = []
for model, f in [("GPT", "GPT_joachims_transformed.csv"),
                 ("MuRIL", "Muril_joachims_transformed.csv")]:
    print("=" * 78)
    print(f" {model} aggregate, whole corpus ".center(78, "="))
    df = pd.read_csv(os.path.join(NC, f))
    rk = df["Ref_ID"].map(ref_key)
    vk = df["Var_ID"].astype(str).str.strip()
    sign = np.where(df["Label"] == 1, 1.0, -1.0)
    df["Dep_Total_Diff"] = sign * (rk.map(dep_total) - vk.map(dep_total))
    df["Dep_Mean_Diff"] = sign * (rk.map(dep_mean) - vk.map(dep_mean))

    base_full, _ = cv_f1(df, NINE)
    covered = df["Dep_Total_Diff"].notna()
    dfc = df[covered]
    print(f"rows {len(df):,}; tree-covered {len(dfc):,} "
          f"({100*covered.mean():.2f}%)")
    print(f"baseline on ALL rows (compare appendix LR cell): {base_full:.4f}")

    for name, feats in CONFIGS.items():
        f1, acc = cv_f1(dfc, feats)
        print(f"  {name:<32} CV-F1 {f1:.4f}   CV-Acc {acc:.4f}")
        rows.append({"Model": model, "Configuration": name,
                     "CV_F1": round(f1, 4), "CV_Acc": round(acc, 4),
                     "n_rows": len(dfc)})
    rows.append({"Model": model, "Configuration": "All-9 (all rows, check)",
                 "CV_F1": round(base_full, 4), "CV_Acc": float("nan"),
                 "n_rows": len(df)})

pd.DataFrame(rows).to_csv(OUT, index=False)
print(f"\nSaved -> {OUT}")
