"""Chapter 4 evidence (read-only on the research files).

Re-fits the logistic-regression parts of the whole-corpus comparison:
  A. each model on its own matrix, as in the saved grid (to check that the
     saved LR column is reproduced);
  B. both models on the 764,552 rows they share, with common folds:
     accuracy per feature subset, the paired (McNemar) comparison at row and
     pair level, fold-averaged coefficients, reference-group bootstrap
     intervals, and the word-order composition of the disagreement sets;
  C. correlation and PCA of the sentence-level features of both models.

Nothing but logistic regression is fitted here. The other classifiers are
reported in the chapter from the saved result tables.

Usage:  python ch4_verify.py <project_root>
Writes: ch4_evidence.json, ch4_preds.npz, ../figs/ch4_correlation.pdf, ../figs/ch4_scree.pdf
"""
import sys, io, json, os, collections
import numpy as np
import pandas as pd
from scipy.stats import chi2, binomtest
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.decomposition import PCA
import sklearn

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
ROOT = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
P = lambda *p: os.path.join(ROOT, *p)
E = {"sklearn_version": sklearn.__version__}

NINE = ["Total Surprisal (Sum)", "Max Surprisal (Max)", "Std Dev", "Mean Surprisal", "Mean_Q1", "Max_2", "Max_3", "Max_Adj_Sum", "Max_Norm_Score"]
SUBSETS = {
    "Total only": ["Total Surprisal (Sum)"],
    "Peak Difficulty": ["Max Surprisal (Max)", "Max_2", "Max_3", "Max_Norm_Score"],
    "Global Load": ["Total Surprisal (Sum)", "Mean Surprisal", "Mean_Q1"],
    "Variance": ["Std Dev", "Max_Adj_Sum", "Max_Norm_Score"],
    "Orthogonal": ["Max Surprisal (Max)", "Mean Surprisal", "Max_Norm_Score"],
    "All nine": NINE,
}
SAVED_NAME = {"Peak Difficulty": "1. Peak Difficulty", "Global Load": "2. Global Load", "Variance": "3. Variance",
              "Orthogonal": "4. Orthogonal Champions", "All nine": "5. Baseline (All Surprisal Features)"}


def save():
    with open(os.path.join(HERE, "ch4_evidence.json"), "w", encoding="utf-8") as fh:
        json.dump(E, fh, ensure_ascii=False, indent=1)


def cv_lr(X, y, groups):
    """5-fold GroupKFold, StandardScaler + LogisticRegression(max_iter=2000), as in the retained scripts."""
    X = np.asarray(X, dtype=float); y = np.asarray(y)
    pred = np.empty(len(y), dtype=np.int8); dec = np.empty(len(y)); fold_of = np.empty(len(y), dtype=np.int8)
    coefs, inter, f1s, accs = [], [], [], []
    for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(X, y, groups)):
        sc = StandardScaler().fit(X[tr])
        lr = LogisticRegression(max_iter=2000).fit(sc.transform(X[tr]), y[tr])
        Z = sc.transform(X[te])
        pred[te] = lr.predict(Z); dec[te] = lr.decision_function(Z); fold_of[te] = k
        coefs.append(lr.coef_[0].copy()); inter.append(float(lr.intercept_[0]))
        f1s.append(f1_score(y[te], pred[te])); accs.append(float((pred[te] == y[te]).mean()))
    return {"pred": pred, "dec": dec, "fold": fold_of, "coef": np.array(coefs), "intercept": inter,
            "f1_mean_over_folds": float(np.mean(f1s)), "acc_mean_over_folds": float(np.mean(accs)),
            "acc_pooled": float((pred == y).mean())}


print("loading matrices")
jg = pd.read_csv(P("GPT2", "Post_Processing", "joachims_transformed.csv"), encoding="utf-8-sig")
jm = pd.read_csv(P("MURIL", "Post_Processing", "Feature_Analysis", "Muril_joachims_transformed.csv"), encoding="utf-8-sig")

# ------------------------------------------------------------------ A. own matrices
print("A. each model on its own matrix")
saved = {}
for tag, fn in (("GPT-2", "GPT_DATASET_experiment_results.csv"), ("MuRIL", "MuRIL_DATASET_experiment_results.csv")):
    s = pd.read_csv(P("MURIL", "Post_Processing", "Feature_Analysis", fn), encoding="utf-8-sig")
    saved[tag] = s
    E.setdefault("saved_grid", {})[tag] = {
        exp: {row["Model"]: {"F1": row["F1"], "Accuracy": row["Accuracy"]} for _, row in s[s["Experiment"] == exp].iterrows()}
        for exp in s["Experiment"].unique()}
A = {}
for tag, j in (("GPT-2", jg), ("MuRIL", jm)):
    A[tag] = {}
    for name, feats in SUBSETS.items():
        r = cv_lr(j[feats], j["Label"], j["Group_ID"])
        d = {"rows": len(j), "n_features": len(feats), "f1_mean_over_folds": r["f1_mean_over_folds"], "acc_mean_over_folds": r["acc_mean_over_folds"]}
        if name in SAVED_NAME:
            sv = saved[tag]; row = sv[(sv["Experiment"] == SAVED_NAME[name]) & (sv["Model"] == "Logistic Regression")].iloc[0]
            d["saved_f1"] = float(row["F1"]); d["abs_diff_from_saved_f1"] = abs(d["f1_mean_over_folds"] - float(row["F1"]))
        A[tag][name] = d
        print(f"  {tag:6s} {name:16s} F1 {d['f1_mean_over_folds']:.6f}" + (f"  saved {d['saved_f1']:.6f}  diff {d['abs_diff_from_saved_f1']:.2e}" if "saved_f1" in d else ""))
r = cv_lr(jg[NINE + ["Peak_ZScore"]], jg["Label"], jg["Group_ID"])
A["GPT-2"]["All ten columns (with Peak_ZScore)"] = {"rows": len(jg), "n_features": 10, "f1_mean_over_folds": r["f1_mean_over_folds"], "acc_mean_over_folds": r["acc_mean_over_folds"]}
E["own_matrix_lr"] = A; save()

# ------------------------------------------------------------------ B. shared rows, common folds
print("B. shared rows with common folds")
key = ["Ref_ID", "Var_ID", "Label"]
M = jg.merge(jm, on=key, suffixes=("_g", "_m"), how="inner").reset_index(drop=True)
y = M["Label"].to_numpy(); groups = M["Group_ID_g"].to_numpy()
assert (M["Group_ID_g"] == M["Group_ID_m"]).all()
E["shared"] = {"rows": len(M), "pairs": int((y == 1).sum()), "groups": int(pd.Series(groups).nunique())}
B = {}; preds = {}
for name, feats in SUBSETS.items():
    rg = cv_lr(M[[f + "_g" for f in feats]], y, groups)
    rm = cv_lr(M[[f + "_m" for f in feats]], y, groups)
    preds[name] = (rg, rm)
    B[name] = {"GPT-2": {k: rg[k] for k in ("f1_mean_over_folds", "acc_mean_over_folds", "acc_pooled")},
               "MuRIL": {k: rm[k] for k in ("f1_mean_over_folds", "acc_mean_over_folds", "acc_pooled")}}
    print(f"  {name:16s} GPT-2 {rg['acc_pooled']:.6f}  MuRIL {rm['acc_pooled']:.6f}")
E["shared_lr"] = B; save()

pos = y == 1
# order of pairs: label-1 rows; find the label-0 partner of each
pair_id = (M["Ref_ID"] + "|" + M["Var_ID"]).to_numpy()
order1 = np.flatnonzero(pos); order0 = np.flatnonzero(~pos)
s1 = pd.Series(order1, index=pair_id[order1]); s0 = pd.Series(order0, index=pair_id[order0]).reindex(s1.index)
i1 = s1.to_numpy(); i0 = s0.to_numpy()
g_pair = groups[i1]

def mcnemar(c1, c2):
    a = int((c1 & c2).sum()); b = int((c1 & ~c2).sum()); c = int((~c1 & c2).sum()); d = int((~c1 & ~c2).sum())
    stat = (abs(b - c) - 1) ** 2 / (b + c) if b + c else 0.0
    return {"both_correct": a, "gpt_only_correct": b, "muril_only_correct": c, "both_wrong": d, "n": a + b + c + d,
            "disagreements": b + c, "disagreement_rate": (b + c) / (a + b + c + d), "net_gpt": b - c,
            "chi2_continuity": stat, "p_chi2": float(chi2.sf(stat, 1)),
            "p_exact_binomial": float(binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0,
            "acc_gpt": (a + b) / (a + b + c + d), "acc_muril": (a + c) / (a + b + c + d)}

rng = np.random.default_rng(42)
gcodes, ginv = np.unique(g_pair, return_inverse=True); G = len(gcodes)
n_g = np.bincount(ginv, minlength=G).astype(float)

def group_boot(cg, cm, reps=10000, chunk=250):
    a = np.bincount(ginv, weights=cg.astype(float), minlength=G); b = np.bincount(ginv, weights=cm.astype(float), minlength=G)
    pg, pm, pd_, mg, mm = [], [], [], [], []
    ag = a / n_g; bg = b / n_g
    for _ in range(reps // chunk):
        idx = rng.integers(0, G, size=(chunk, G))
        n = n_g[idx].sum(1); xa = a[idx].sum(1) / n; xb = b[idx].sum(1) / n
        pg.append(xa); pm.append(xb); pd_.append(xa - xb)
        mg.append(ag[idx].mean(1) - bg[idx].mean(1))
    q = lambda v: [float(np.percentile(np.concatenate(v), 2.5)), float(np.percentile(np.concatenate(v), 97.5))]
    return {"pair_acc_gpt": float(a.sum() / n_g.sum()), "pair_acc_muril": float(b.sum() / n_g.sum()),
            "diff_gpt_minus_muril": float((a.sum() - b.sum()) / n_g.sum()),
            "ci95_gpt": q(pg), "ci95_muril": q(pm), "ci95_diff": q(pd_),
            "macro_group_acc_gpt": float(ag.mean()), "macro_group_acc_muril": float(bg.mean()),
            "macro_diff": float((ag - bg).mean()), "ci95_macro_diff": q(mg),
            "share_of_resamples_with_gpt_ahead": float((np.concatenate(pd_) > 0).mean()), "resamples": reps, "seed": 42, "groups": G}

PAIR = {}
for name in SUBSETS:
    rg, rm = preds[name]
    cg1 = rg["pred"][i1] == 1; cm1 = rm["pred"][i1] == 1            # the label-1 row is classified as reference
    PAIR[name] = {"pair_level": mcnemar(cg1, cm1), "bootstrap": group_boot(cg1, cm1),
                  "mirror_share_gpt": float((rg["pred"][i1] == 1 - rg["pred"][i0]).mean()),
                  "mirror_share_muril": float((rm["pred"][i1] == 1 - rm["pred"][i0]).mean())}
    if name == "All nine":
        PAIR[name]["row_level"] = mcnemar(rg["pred"] == y, rm["pred"] == y)
    print(f"  {name:16s} pair acc GPT-2 {PAIR[name]['bootstrap']['pair_acc_gpt']:.6f} MuRIL {PAIR[name]['bootstrap']['pair_acc_muril']:.6f} "
          f"diff CI {PAIR[name]['bootstrap']['ci95_diff']}")
E["paired"] = PAIR; save()

rg, rm = preds["All nine"]
E["coefficients_all_nine_shared_rows"] = {
    "features": NINE,
    "GPT-2": {"mean": rg["coef"].mean(0).tolist(), "min": rg["coef"].min(0).tolist(), "max": rg["coef"].max(0).tolist(), "intercept_mean": float(np.mean(rg["intercept"]))},
    "MuRIL": {"mean": rm["coef"].mean(0).tolist(), "min": rm["coef"].min(0).tolist(), "max": rm["coef"].max(0).tolist(), "intercept_mean": float(np.mean(rm["intercept"]))}}
# coefficients when each model is fitted on its own full matrix (to compare with the legacy table)
own = {}
for tag, j in (("GPT-2", jg), ("MuRIL", jm)):
    r = cv_lr(j[NINE], j["Label"], j["Group_ID"]); own[tag] = r["coef"].mean(0).tolist()
r10 = cv_lr(jg[NINE + ["Peak_ZScore"]], jg["Label"], jg["Group_ID"])
E["coefficients_own_matrix"] = {"features": NINE, "GPT-2 nine": own["GPT-2"], "MuRIL nine": own["MuRIL"],
                                "GPT-2 ten features": dict(zip(NINE + ["Peak_ZScore"], r10["coef"].mean(0).tolist()))}
print("  coefficients (shared rows):")
for f, a, b in zip(NINE, E["coefficients_all_nine_shared_rows"]["GPT-2"]["mean"], E["coefficients_all_nine_shared_rows"]["MuRIL"]["mean"]):
    print(f"    {f:24s} {a:+9.4f} {b:+9.4f}")
save()

# word-order composition of the disagreement sets (pair level, all nine)
with open(P("Qualitative Analysis", "Non-Canonical Order Classification", "word_orders.json"), encoding="utf-8") as fh:
    wo = json.load(fh)
with open(P("Qualitative Analysis", "Dependency_Locality", "expanded_word_orders.json"), encoding="utf-8") as fh:
    wx = json.load(fh)
def ref_key(v):
    prefix, rhs = str(v).split("__", 1)
    return f"{prefix}__{rhs.split('.', 1)[0]}.0"
refk = M["Ref_ID"].iloc[i1].map(ref_key).to_numpy(); vark = M["Var_ID"].iloc[i1].astype(str).str.strip().to_numpy()
cg1 = rg["pred"][i1] == 1; cm1 = rm["pred"][i1] == 1
sets = {"all pairs": np.ones(len(i1), bool), "both correct": cg1 & cm1, "GPT-2 only correct": cg1 & ~cm1, "MuRIL only correct": ~cg1 & cm1, "both wrong": ~cg1 & ~cm1}
T = {}
for rule, src in (("main_verb", wo), ("verb_group", wx)):
    ro = pd.Series(refk).map(src["references"]).fillna("NO TREE").to_numpy(); vo = pd.Series(vark).map(src["variants"]).fillna("NO TREE").to_numpy()
    T[rule] = {}
    for sname, mask in sets.items():
        d = {"pairs": int(mask.sum()), "by_reference_order": dict(collections.Counter(ro[mask]).most_common())}
        for R in ("SOV", "OSV"):
            mm = mask & (ro == R)
            d[f"reference_{R}"] = {"pairs": int(mm.sum()), "variant_orders": dict(collections.Counter(vo[mm]).most_common())}
        T[rule][sname] = d
E["disagreement_by_word_order"] = T; save()
for sname in sets:
    d = T["verb_group"][sname]
    print(f"  [verb-group] {sname:20s} pairs {d['pairs']:7d}  refSOV {d['reference_SOV']['pairs']:6d}  refOSV {d['reference_OSV']['pairs']:5d}  OSV->SOV {d['reference_OSV']['variant_orders'].get('SOV', 0)}")

np.savez_compressed(os.path.join(HERE, "ch4_preds.npz"), y=y, i1=i1, i0=i0, ginv=ginv,
                    **{f"gpt_{k.replace(' ', '_')}": v[0]["pred"] for k, v in preds.items()},
                    **{f"muril_{k.replace(' ', '_')}": v[1]["pred"] for k, v in preds.items()})
M[key + ["Group_ID_g"]].to_csv(os.path.join(HERE, "ch4_shared_keys.csv"), index=False)
del M, jg, jm

# ------------------------------------------------------------------ C. feature space
print("C. correlation and PCA")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
SHORT = ["Total", "Max", "Std Dev", "Mean", "Mean_Q1", "Max_2", "Max_3", "Max_Adj_Sum", "Max_Norm"]
feats = {"MuRIL": pd.read_csv(P("MURIL", "Post_Processing", "MURIL", "Muril_surprisal_features.csv"), encoding="utf-8-sig")[NINE],
         "GPT-2": pd.read_csv(P("GPT2", "Post_Processing", "GPT2_Features.csv"), encoding="utf-8-sig")[NINE]}
FS = {}
os.makedirs(os.path.join(HERE, "..", "figs"), exist_ok=True)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
for ax, (tag, f) in zip(axes, feats.items()):
    c = f.corr().to_numpy()
    p = PCA(n_components=9).fit(StandardScaler().fit_transform(f.to_numpy()))
    off = c - np.eye(9)
    FS[tag] = {"sentences": len(f), "correlation": {SHORT[i]: {SHORT[j]: float(c[i, j]) for j in range(9)} for i in range(9)},
               "explained_variance_ratio": p.explained_variance_ratio_.tolist(),
               "cumulative_first_three": float(p.explained_variance_ratio_[:3].sum()),
               "loadings_pc1_pc3": {SHORT[i]: p.components_[:3, i].tolist() for i in range(9)},
               "largest_abs_correlation_with_another_feature": {SHORT[i]: float(np.abs(off[i]).max()) for i in range(9)},
               "smallest_offdiagonal_correlation": float(off[~np.eye(9, dtype=bool)].min()),
               "components_for_95pct": int(np.searchsorted(np.cumsum(p.explained_variance_ratio_), 0.95) + 1)}
    im = ax.imshow(np.abs(c), vmin=0, vmax=1, cmap="Greys")   # final figure is drawn by ch4_fig_corr.py
    ax.set_xticks(range(9)); ax.set_xticklabels(SHORT, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(9)); ax.set_yticklabels(SHORT, fontsize=8); ax.set_title(tag, fontsize=10)
    for i in range(9):
        for j in range(9):
            ax.text(j, i, f"{c[i, j]:.2f}", ha="center", va="center", fontsize=6.5, color="white" if c[i, j] > 0.6 else "black")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "..", "figs", "ch4_correlation.pdf")); plt.close(fig)
fig, ax = plt.subplots(figsize=(5.2, 3.4))
for tag, mk in (("MuRIL", "o"), ("GPT-2", "s")):
    ax.plot(range(1, 10), np.cumsum(FS[tag]["explained_variance_ratio"]), marker=mk, color="black", linestyle="-" if tag == "MuRIL" else "--", label=tag, markersize=4)
ax.set_xlabel("Number of principal components"); ax.set_ylabel("Cumulative share of variance"); ax.set_ylim(0.6, 1.01); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "..", "figs", "ch4_scree.pdf")); plt.close(fig)
E["feature_space"] = FS; save()
for tag in FS:
    print(f"  {tag}: PC1-3 {[round(v, 4) for v in FS[tag]['explained_variance_ratio'][:3]]} cumulative {FS[tag]['cumulative_first_three']:.4f}")
print("DONE")
