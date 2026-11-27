import json
import os
import sys
import io
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

HERE = os.path.dirname(os.path.abspath(__file__))
NC = os.path.join(HERE, "..", "Non-Canonical Order Classification")
REF_CONLLU = os.path.join(NC, "reference_trees.conllu")
VAR_CONLLU = os.path.join(NC, "variant_trees.conllu")
WORD_ORDER_JSON = os.path.join(NC, "word_orders.json")
DEP_CACHE = os.path.join(HERE, "dep_lengths.csv")
RESULTS_CSV = os.path.join(HERE, "dep_locality_results.csv")

PUNCT_POS = {"SYM", "PUNC"}
PUNCT_DEPREL = {"rsym"}

NINE_FEATURES = [
    "Total Surprisal (Sum)", "Max Surprisal (Max)", "Std Dev",
    "Mean Surprisal", "Mean_Q1", "Max_2", "Max_3",
    "Max_Adj_Sum", "Max_Norm_Score",
]


def dep_lengths_from_conllu(path):
    out = {}
    sid = None
    total = 0
    n = 0

    def flush():
        if sid is not None and n > 0:
            out[sid] = (total, total / n, n)

    with open(path, "r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            if "# sent_id" in line and "=" in line:
                flush()
                sid = line.split("=", 1)[1].strip()
                total, n = 0, 0
                continue
            if not line.strip() or line.startswith("#") or sid is None:
                continue
            parts = line.split("\t")
            if len(parts) < 5:
                continue
            try:
                idx = int(parts[0].strip())
            except ValueError:
                continue
            if len(parts) >= 8:  # 10-col reference format
                pos = parts[3].strip()
                head_s = parts[6].strip()
                deprel = parts[7].strip()
            else:  # 5-col variant format: idx word pos head deprel
                pos = parts[2].strip()
                head_s = parts[3].strip()
                deprel = parts[4].strip()
            if pos in PUNCT_POS or deprel in PUNCT_DEPREL:
                continue
            head = int(head_s) if head_s.lstrip("-").isdigit() else 0
            if head <= 0:
                continue
            total += abs(idx - head)
            n += 1
    flush()
    return out


def ref_key(var_id):
    v = str(var_id).strip()
    if "__" not in v:
        return v
    prefix, rhs = v.split("__", 1)
    sentnum = rhs.split(".", 1)[0]
    return f"{prefix}__{sentnum}.0"


if os.path.exists(DEP_CACHE):
    print(f"Loading cached dependency lengths from {DEP_CACHE}")
    dep_df = pd.read_csv(DEP_CACHE)
else:
    print("Computing dependency lengths from reference trees...")
    ref_dl = dep_lengths_from_conllu(REF_CONLLU)
    print(f"  references with arcs: {len(ref_dl)}")
    print("Computing dependency lengths from variant trees (large file)...")
    var_dl = dep_lengths_from_conllu(VAR_CONLLU)
    print(f"  variants with arcs:   {len(var_dl)}")
    rows = [(sid, t, m, n) for sid, (t, m, n) in ref_dl.items()]
    rows += [(sid, t, m, n) for sid, (t, m, n) in var_dl.items()]
    dep_df = pd.DataFrame(rows, columns=["sent_id", "dep_total", "dep_mean", "n_arcs"])
    dep_df = dep_df.drop_duplicates("sent_id", keep="first")
    dep_df.to_csv(DEP_CACHE, index=False)
    print(f"Cached -> {DEP_CACHE}")

dep_total = dict(zip(dep_df["sent_id"], dep_df["dep_total"]))
dep_mean = dict(zip(dep_df["sent_id"], dep_df["dep_mean"]))

with open(WORD_ORDER_JSON, "r", encoding="utf-8") as fh:
    wo = json.load(fh)
ref_orders = wo["references"]
var_orders = wo["variants"]

EXPERIMENTS = {
    "All-9 (baseline, covered rows)": NINE_FEATURES,
    "All-9 + Dep_Total": NINE_FEATURES + ["Dep_Total_Diff"],
    "All-9 + Dep_Mean": NINE_FEATURES + ["Dep_Mean_Diff"],
    "All-9 + Dep_Total + Dep_Mean": NINE_FEATURES + ["Dep_Total_Diff", "Dep_Mean_Diff"],
    "Dep only (Total + Mean)": ["Dep_Total_Diff", "Dep_Mean_Diff"],
}

all_results = []

for model_name, feat_csv in [
    ("GPT", os.path.join(NC, "GPT_joachims_transformed.csv")),
    ("MuRIL", os.path.join(NC, "Muril_joachims_transformed.csv")),
]:
    print("\n" + "=" * 78)
    print(f" {model_name} ".center(78, "="))
    df = pd.read_csv(feat_csv)
    n_total = len(df)

    df["ref_key"] = df["Ref_ID"].map(ref_key)
    df["var_key"] = df["Var_ID"].astype(str).str.strip()
    df["ref_order"] = df["ref_key"].map(ref_orders).fillna("UNK")
    df["var_order"] = df["var_key"].map(var_orders).fillna("UNK")

    df["ref_dt"] = df["ref_key"].map(dep_total)
    df["var_dt"] = df["var_key"].map(dep_total)
    df["ref_dm"] = df["ref_key"].map(dep_mean)
    df["var_dm"] = df["var_key"].map(dep_mean)

    sign = np.where(df["Label"] == 1, 1.0, -1.0)
    df["Dep_Total_Diff"] = sign * (df["ref_dt"] - df["var_dt"])
    df["Dep_Mean_Diff"] = sign * (df["ref_dm"] - df["var_dm"])

    covered = df["Dep_Total_Diff"].notna()
    print(f"Rows total {n_total}; with dep trees for both sentences: "
          f"{covered.sum()} ({100 * covered.mean():.2f}%)")

    strict_full = (df["ref_order"] == "OSV") & (df["var_order"] == "SOV")
    print(f"Strict OSV->SOV rows (full frame): {strict_full.sum()} "
          f"in {df.loc[strict_full, 'Group_ID'].nunique()} groups")

    dfc = df[covered].copy()
    strict = (dfc["ref_order"] == "OSV") & (dfc["var_order"] == "SOV")
    test_groups = dfc.loc[strict, "Group_ID"].unique()
    df_train = dfc[~dfc["Group_ID"].isin(test_groups)]
    df_test = dfc[strict]
    print(f"Covered strict rows: {len(df_test)} in {len(test_groups)} groups; "
          f"training rows: {len(df_train)}")

    y_train = df_train["Label"]
    groups = df_train["Group_ID"]
    y_test = df_test["Label"]
    gkf = GroupKFold(n_splits=5)

    for exp_name, feats in EXPERIMENTS.items():
        feats = [f for f in feats if f in df_train.columns]
        X_train = df_train[feats]
        X_test = df_test[feats]

        pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        cv = cross_validate(pipe, X_train, y_train, groups=groups, cv=gkf,
                            scoring=["f1", "accuracy"], n_jobs=-1)
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        o_f1 = float(np.mean(pred == y_test))
        from sklearn.metrics import f1_score
        o_f1 = f1_score(y_test, pred, zero_division=0)
        o_acc = float(np.mean(pred == y_test))

        lr = pipe.named_steps["logisticregression"]
        weights = dict(zip(feats, lr.coef_[0]))
        dep_w = {k: round(v, 4) for k, v in weights.items() if k.startswith("Dep_")}

        print(f"{exp_name:<34} CV-F1 {cv['test_f1'].mean():.4f}  "
              f"O-F1 {o_f1:.4f}  O-Acc {o_acc:.4f}  dep-weights {dep_w}")

        all_results.append({
            "Model": model_name,
            "Experiment": exp_name,
            "n_features": len(feats),
            "CV_F1": cv["test_f1"].mean(),
            "CV_Acc": cv["test_accuracy"].mean(),
            "O_F1": o_f1,
            "O_Acc": o_acc,
            "O_rows": len(df_test),
            "O_groups": len(test_groups),
            "dep_weights": json.dumps(dep_w),
        })

res = pd.DataFrame(all_results)
res.to_csv(RESULTS_CSV, index=False)
print(f"\nSaved -> {RESULTS_CSV}")
