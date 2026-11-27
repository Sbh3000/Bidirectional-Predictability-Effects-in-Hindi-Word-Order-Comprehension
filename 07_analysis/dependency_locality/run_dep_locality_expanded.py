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
from sklearn.metrics import f1_score

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

HERE = os.path.dirname(os.path.abspath(__file__))
NC = os.path.join(HERE, "..", "Non-Canonical Order Classification")
REF_CONLLU = os.path.join(NC, "reference_trees.conllu")
VAR_CONLLU = os.path.join(NC, "variant_trees.conllu")
DEP_CACHE = os.path.join(HERE, "dep_lengths.csv")
WO_CACHE = os.path.join(HERE, "expanded_word_orders.json")
RESULTS_CSV = os.path.join(HERE, "dep_locality_expanded_results.csv")

SUBJ = {"k1", "k1s", "k1u", "pk1"}
OBJ = {"k2", "k2p", "k2s", "k2u"}
GROUP_INTERNAL = {"compound", "ccof", "aux", "pof", "vmod"}

NINE_FEATURES = [
    "Total Surprisal (Sum)", "Max Surprisal (Max)", "Std Dev",
    "Mean Surprisal", "Mean_Q1", "Max_2", "Max_3",
    "Max_Adj_Sum", "Max_Norm_Score",
]


def read_conllu_simple(conllu_file):
    sents = {}
    cur = None
    with open(conllu_file, "r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            if "# sent_id" in line and "=" in line:
                cur = line.split("=", 1)[1].strip()
                sents[cur] = []
                continue
            if line.startswith("#") or not line.strip() or cur is None:
                continue
            parts = line.split("\t")
            if len(parts) < 5:
                continue
            try:
                idx = int(parts[0].strip())
            except ValueError:
                continue
            if len(parts) >= 8:
                pos = parts[3].strip()
                head = int(parts[6]) if parts[6].lstrip("-").isdigit() else 0
                deprel = parts[7].strip()
            else:
                pos = parts[2].strip()
                head = int(parts[3]) if parts[3].lstrip("-").isdigit() else 0
                deprel = parts[4].strip()
            sents[cur].append({"idx": idx, "word": parts[1].strip(),
                               "pos": pos, "head": head, "deprel": deprel})
    for sid in sents:
        sents[sid].sort(key=lambda r: r["idx"])
    return sents


def verb_groups(tokens):
    idx = {t["idx"]: t for t in tokens}
    out = []
    for v in tokens:
        if v["pos"] != "VM":
            continue
        group = {v["idx"]}
        cur = v
        while True:
            h = idx.get(cur["head"])
            if h is None or h["pos"] != "VAUX":
                break
            if cur["deprel"] not in GROUP_INTERNAL:
                break
            group.add(h["idx"])
            cur = h
        changed = True
        while changed:
            changed = False
            for t in tokens:
                if t["pos"] == "VAUX" and t["head"] in group and t["idx"] not in group:
                    group.add(t["idx"])
                    changed = True
        out.append((v, group))
    return out


def detect_expanded(tokens):
    if not tokens:
        return "UNKNOWN"
    groups = verb_groups(tokens)
    if not groups:
        return "UNKNOWN"

    def rank(g):
        v, members = g
        is_root = any(t["head"] == 0 for t in tokens if t["idx"] in members)
        return (0 if is_root else 1, -v["idx"])

    for v, members in sorted(groups, key=rank):
        s = o = None
        for t in tokens:
            if t["head"] in members:
                if t["deprel"] in SUBJ and s is None:
                    s = t["idx"]
                elif t["deprel"] in OBJ and o is None:
                    o = t["idx"]
        if s is not None and o is not None:
            return "".join(x[0] for x in sorted(
                [("S", s), ("O", o), ("V", v["idx"])], key=lambda z: z[1]))
    return "UNKNOWN"


def ref_key(var_id):
    v = str(var_id).strip()
    if "__" not in v:
        return v
    prefix, rhs = v.split("__", 1)
    return f"{prefix}__{rhs.split('.', 1)[0]}.0"


if os.path.exists(WO_CACHE):
    print(f"Loading cached expanded word orders from {WO_CACHE}")
    with open(WO_CACHE, "r", encoding="utf-8") as fh:
        wo = json.load(fh)
    ref_orders, var_orders = wo["references"], wo["variants"]
else:
    print("Detecting expanded (verb-group) word orders: references...")
    ref_trees = read_conllu_simple(REF_CONLLU)
    ref_orders = {sid: detect_expanded(t) for sid, t in ref_trees.items()}
    del ref_trees
    n_osv = sum(1 for v in ref_orders.values() if v == "OSV")
    n_sov = sum(1 for v in ref_orders.values() if v == "SOV")
    print(f"  references: {len(ref_orders)}  SOV {n_sov}  OSV {n_osv}")
    print("Detecting expanded word orders: variants (large file)...")
    var_trees = read_conllu_simple(VAR_CONLLU)
    var_orders = {sid: detect_expanded(t) for sid, t in var_trees.items()}
    del var_trees
    print(f"  variants: {len(var_orders)}")
    with open(WO_CACHE, "w", encoding="utf-8") as fh:
        json.dump({"references": ref_orders, "variants": var_orders}, fh)
    print(f"Cached -> {WO_CACHE}")

n_osv = sum(1 for v in ref_orders.values() if v == "OSV")
n_sov = sum(1 for v in ref_orders.values() if v == "SOV")
print(f"Reference distribution under verb-group rule: SOV {n_sov}, OSV {n_osv} "
      f"(report expects 4,173 / 510 on complete sentences)")

dep_df = pd.read_csv(DEP_CACHE)
dep_total = dict(zip(dep_df["sent_id"], dep_df["dep_total"]))
dep_mean = dict(zip(dep_df["sent_id"], dep_df["dep_mean"]))

EXPERIMENTS = {
    "All-9 (baseline)": NINE_FEATURES,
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
    print(f" {model_name} (expanded verb-group strict subset) ".center(78, "="))
    df = pd.read_csv(feat_csv)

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
    dfc = df[covered].copy()

    strict = (dfc["ref_order"] == "OSV") & (dfc["var_order"] == "SOV")
    test_groups = dfc.loc[strict, "Group_ID"].unique()
    n_osv_refs = dfc.loc[strict, "ref_key"].nunique()
    df_train = dfc[~dfc["Group_ID"].isin(test_groups)]
    df_test = dfc[strict]
    print(f"Expanded strict OSV->SOV: {len(df_test)} rows, {len(test_groups)} "
          f"reference groups ({n_osv_refs} distinct OSV references); "
          f"training rows: {len(df_train)}")

    y_train = df_train["Label"]
    groups = df_train["Group_ID"]
    y_test = df_test["Label"]
    gkf = GroupKFold(n_splits=5)

    for exp_name, feats in EXPERIMENTS.items():
        X_train = df_train[feats]
        X_test = df_test[feats]
        pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        cv = cross_validate(pipe, X_train, y_train, groups=groups, cv=gkf,
                            scoring=["f1", "accuracy"], n_jobs=-1)
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        o_f1 = f1_score(y_test, pred, zero_division=0)
        o_acc = float(np.mean(pred == y_test))

        lr = pipe.named_steps["logisticregression"]
        dep_w = {k: round(float(v), 4)
                 for k, v in zip(feats, lr.coef_[0]) if k.startswith("Dep_")}

        print(f"{exp_name:<32} CV-F1 {cv['test_f1'].mean():.4f}  "
              f"O-F1 {o_f1:.4f}  O-Acc {o_acc:.4f}  dep-weights {dep_w}")

        all_results.append({
            "Model": model_name,
            "Experiment": exp_name,
            "CV_F1": cv["test_f1"].mean(),
            "CV_Acc": cv["test_accuracy"].mean(),
            "O_F1": o_f1,
            "O_Acc": o_acc,
            "O_rows": len(df_test),
            "O_groups": len(test_groups),
            "dep_weights": json.dumps(dep_w),
        })

pd.DataFrame(all_results).to_csv(RESULTS_CSV, index=False)
print(f"\nSaved -> {RESULTS_CSV}")
