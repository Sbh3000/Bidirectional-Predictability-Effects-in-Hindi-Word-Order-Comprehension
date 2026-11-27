import io
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

BASE = Path(__file__).resolve().parent
HV = BASE.parent
ROOT = HV.parent
NCOC = ROOT / "Qualitative Analysis" / "Non-Canonical Order Classification"

LOG_LINES = []
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG_LINES.append(s)

DIG = str.maketrans("०१२३४५६७८९", "0123456789")
def ckey(s):
    toks = [re.sub(r"[^\w]", "", t.translate(DIG), flags=re.UNICODE) for t in str(s).split()]
    return " ".join(t for t in toks if t)

FEATURE_EXPERIMENTS = {
    "1. Peak Difficulty":      ["Max Surprisal (Max)", "Max_2", "Max_3", "Max_Norm_Score"],
    "2. Global Load":          ["Total Surprisal (Sum)", "Mean Surprisal", "Mean_Q1"],
    "3. Variance":             ["Std Dev", "Max_Adj_Sum", "Max_Norm_Score"],
    "4. Orthogonal Champions": ["Max Surprisal (Max)", "Mean Surprisal", "Max_Norm_Score"],
    "5. Baseline (All)":       ["Total Surprisal (Sum)", "Max Surprisal (Max)", "Std Dev",
                                "Mean Surprisal", "Mean_Q1", "Max_2", "Max_3",
                                "Max_Adj_Sum", "Max_Norm_Score"],
}

log("Building leakage-exclusion set ...")
pairs = pd.read_csv(BASE / "HumanVal_pairs.csv")
gold_keys = {ckey(t) for t in pairs["Ref_Text"].unique()}

surp = pd.read_csv(NCOC / "Muril_surprisal_analysis.csv")
refs = surp[surp["Type"] == "Reference"]
ref_key_to_groups = {}
for sid, txt in zip(refs["Sentence ID"], refs["Text"]):
    ref_key_to_groups.setdefault(ckey(txt), set()).add(str(sid).rsplit(".", 1)[0])

matched_keys = gold_keys & set(ref_key_to_groups)
excluded_groups = sorted(set().union(*(ref_key_to_groups[k] for k in matched_keys))) if matched_keys else []
log(f"HV gold sentences (unique text): {len(gold_keys)} | found in training references: {len(matched_keys)}")
log(f"Training Group_IDs excluded from BOTH models: {len(excluded_groups)}")
pd.DataFrame({"Excluded_Group_ID": excluded_groups}).to_csv(
    BASE / "Excluded_training_groups.csv", index=False, encoding="utf-8-sig")

def run_model(name, train_csv, hv_csv):
    log(f"\n================ {name} ================")
    train = pd.read_csv(train_csv)
    hv = pd.read_csv(hv_csv)
    n0 = len(train)
    train = train[~train["Group_ID"].isin(excluded_groups)]
    log(f"Training rows: {n0} -> {len(train)} after excluding {n0 - len(train)} leaked rows")
    hv_pos = hv[hv["Label"] == 1].reset_index(drop=True)

    exp_rows, margins = [], {}
    for exp_name, feats in FEATURE_EXPERIMENTS.items():
        valid = [f for f in feats if f in train.columns and f in hv.columns]
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        clf.fit(train[valid], train["Label"])

        pred = clf.predict(hv[valid])
        y = hv["Label"]
        exp_rows.append({
            "Model": name, "Experiment": exp_name, "Features": ", ".join(valid),
            "N_train": len(train), "N_test_rows": len(hv),
            "F1": f1_score(y, pred, zero_division=0),
            "Accuracy": accuracy_score(y, pred),
            "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred, zero_division=0),
        })
        log(f"{exp_name:<26} F1 {exp_rows[-1]['F1']:.4f}  Acc {exp_rows[-1]['Accuracy']:.4f}"
            f"  (features: {len(valid)})")
        margins[exp_name] = clf.decision_function(hv_pos[valid])

    per_pair = hv_pos[["Group_ID", "Ref_ID", "Var_ID"]].copy()
    for exp_name, m in margins.items():
        tag = exp_name.split(". ", 1)[1].replace(" ", "_")
        per_pair[f"margin_{tag}"] = m
        per_pair[f"prefers_gold_{tag}"] = (m > 0).astype(int)
    return pd.DataFrame(exp_rows), per_pair

gpt_exp, gpt_pairs = run_model("GPT", NCOC / "GPT_joachims_transformed.csv",
                               BASE / "GPT_HumanVal_joachims.csv")
muril_exp, muril_pairs = run_model("MuRIL", NCOC / "Muril_joachims_transformed.csv",
                                   BASE / "MURIL_HumanVal_joachims.csv")

summary_exp = pd.concat([gpt_exp, muril_exp], ignore_index=True)
summary_exp.to_csv(BASE / "Summary_experiments.csv", index=False)
gpt_pairs.to_csv(BASE / "GPT_inference_results.csv", index=False, encoding="utf-8-sig")
muril_pairs.to_csv(BASE / "MURIL_inference_results.csv", index=False, encoding="utf-8-sig")

mv = pairs.merge(gpt_pairs.add_prefix("GPT_"), left_on="Var_ID", right_on="GPT_Var_ID")
mv = mv.merge(muril_pairs.add_prefix("MURIL_"), left_on="Var_ID", right_on="MURIL_Var_ID")
mv = mv.drop(columns=[c for c in mv.columns if c.endswith(("_Group_ID", "_Ref_ID", "_Var_ID"))])

mv["human_majority"] = np.select(
    [mv["human_gold_share"] > 0.5, mv["human_gold_share"] < 0.5], ["Gold", "Variant"], default="Tie")

MAIN = "Baseline_(All)"
mv["GPT_choice"] = np.where(mv[f"GPT_prefers_gold_{MAIN}"] == 1, "Gold", "Variant")
mv["MURIL_choice"] = np.where(mv[f"MURIL_prefers_gold_{MAIN}"] == 1, "Gold", "Variant")
mv.to_csv(BASE / "Model_vs_Human_per_pair.csv", index=False, encoding="utf-8-sig")

def agg_block(df):
    nt = len(df)
    non_tie = df[df["human_majority"] != "Tie"]
    return pd.Series({
        "n_pairs": nt,
        "human_%gold": 100 * df["human_gold_share"].mean(),
        "GPT_%gold": 100 * df[f"GPT_prefers_gold_{MAIN}"].mean(),
        "MuRIL_%gold": 100 * df[f"MURIL_prefers_gold_{MAIN}"].mean(),
        "n_ties": nt - len(non_tie),
        "GPT_agree_majority_%": 100 * (non_tie["GPT_choice"] == non_tie["human_majority"]).mean()
                                 if len(non_tie) else np.nan,
        "MuRIL_agree_majority_%": 100 * (non_tie["MURIL_choice"] == non_tie["human_majority"]).mean()
                                   if len(non_tie) else np.nan,
    })

by_constr = mv.groupby("Construction").apply(agg_block, include_groups=False).round(1)
by_type = mv.groupby("Type").apply(agg_block, include_groups=False).round(1)
overall = agg_block(mv).round(1)
by_constr.to_csv(BASE / "Summary_by_construction.csv", encoding="utf-8-sig")

log("\n================ MODEL vs HUMAN (Baseline all-features) ================")
log("\nOverall:\n" + overall.to_string())
log("\nBy Type:\n" + by_type.to_string())
log("\nBy Construction:\n" + by_constr.to_string())

cors = {}
for model in ["GPT", "MURIL"]:
    for scope, d in [("all", mv), ("exp-only", mv[mv["Type"] == "exp"])]:
        rho, p = spearmanr(d[f"{model}_margin_{MAIN}"], d["human_gold_share"])
        cors[(model, scope)] = (rho, p, len(d))
        log(f"Spearman {model:<6} margin vs human share ({scope:<8}): "
            f"rho={rho:+.3f}  p={p:.2e}  n={len(d)}")

dis = mv[mv["GPT_choice"] != mv["MURIL_choice"]]
log(f"\nGPT vs MuRIL disagreement on {len(dis)} of {len(mv)} pairs; by Construction:")
if len(dis):
    log(dis.groupby("Construction").size().to_string())

def md_table(df, index_name):
    d = df.reset_index().rename(columns={"index": index_name})
    header = "| " + " | ".join(d.columns.astype(str)) + " |"
    sep = "|" + "|".join(["---"] * len(d.columns)) + "|"
    rows = ["| " + " | ".join(str(x) for x in r) + " |" for r in d.values]
    return "\n".join([header, sep] + rows)

exp_pivot = summary_exp.pivot(index="Experiment", columns="Model", values="F1").round(4)

md = f"""# Human-Validation Test of the Surprisal Classifiers

Classifiers are trained on the main HUTB Joachims matrices (GPT: linear
surprisal features; MuRIL: bidirectional PLL surprisal features), with the
{len(excluded_groups)} training groups whose reference sentence appears as a
human-validation Gold excluded to prevent leakage. They are then evaluated on
the {len(mv)} human-validation forced-choice pairs ({int((mv['Type']=='exp').sum())}
experimental), built by 02_joachims_transformation.py.

## 1. Classifier accuracy against the attested sentence (F1, all ±rows)

{md_table(exp_pivot, 'Experiment')}

(A row counts as correct when the classifier scores the attested HUTB
sentence as the reference of the pair.)

## 2. Model vs human preferences (Baseline all-features)

Overall: humans prefer the attested sentence on {overall['human_%gold']}% of
judgments; GPT prefers it on {overall['GPT_%gold']}% of pairs, MuRIL on
{overall['MuRIL_%gold']}%. Agreement with the per-item human majority
(excluding {int(overall['n_ties'])} tied items): GPT {overall['GPT_agree_majority_%']}%,
MuRIL {overall['MuRIL_agree_majority_%']}%.

### By item type

{md_table(by_type, 'Type')}

### By construction

{md_table(by_constr, 'Construction')}

## 3. Graded agreement (Spearman, decision margin vs human gold-share)

| Model | Scope | rho | p | n |
|---|---|---|---|---|
""" + "\n".join(
    f"| {m} | {s} | {v[0]:+.3f} | {v[1]:.2e} | {v[2]} |" for (m, s), v in cors.items()
) + f"""

## 4. Notes and caveats

- Pairs exist only for items where at least one participant chose the
  alternative order ({len(mv)} pairs, one per such item); items where
  all 12 participants reproduced the Gold sentence have no recorded variant.
- Feature conventions follow each model's own training pipeline (GPT
  Max_Norm_Score = max/total; MuRIL Max_Norm_Score = max per-sub-token score,
  counts recomputed with the DAPT MuRIL tokenizer). Peak_ZScore is carried for
  GPT but unused (feature subsets above never include it), matching the
  strict-evaluation notebooks.
- Word_Surprisals dicts collapse repeated word forms (values verified to sum
  to the stored totals), so per-word granularity differs slightly from the
  main pipeline's per-occurrence MuRIL metrics.
- 'ungram' fillers pair the Gold with an ungrammatical variant; 'Misc' /
  'RCano-VCano-*' fillers pair it with another (near-)canonical order.
- Human shares are per item (12 judgments); the model margin is the
  standardized-LR decision value on the (Ref - Var) row.
"""
(BASE / "RESULTS.md").write_text(md, encoding="utf-8")
log("\nSaved RESULTS.md")

(BASE / "03_train_infer_log.txt").write_text("\n".join(LOG_LINES), encoding="utf-8")
print("done")
