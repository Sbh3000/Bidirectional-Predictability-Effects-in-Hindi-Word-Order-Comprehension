"""Chapter 4 evidence: sensitivity of the comparison to the two definitional
differences between the models (read-only on the research files).

The GPT-2 scores cannot be brought to MuRIL's form (the scorer and checkpoint
are not retained), but the MuRIL scores can be brought to GPT-2's form:

  S0  as used in the experiments: one score per word occurrence; normalised
      maximum = max(score / sub-word count).
  S1  one score per occurrence; normalised maximum = max / total (GPT-2's
      definition).
  S2  one entry per word form, keeping the LAST occurrence's score, entries in
      order of first occurrence; normalised maximum = max / total.
  S3  as S2 but keeping the FIRST occurrence's score.

S2 and S3 reproduce the form of the GPT-2 score file. For each condition the
logistic regression is re-fitted on the shared rows with the folds of
ch4_verify.py and compared with GPT-2 on the same pairs.

Usage:  python ch4_sensitivity.py <project_root>   (after ch4_verify.py)
Writes: ch4_sensitivity.json
"""
import sys, io, json, os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
ROOT = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
P = lambda *p: os.path.join(ROOT, *p)
NINE = ["Total Surprisal (Sum)", "Max Surprisal (Max)", "Std Dev", "Mean Surprisal", "Mean_Q1", "Max_2", "Max_3", "Max_Adj_Sum", "Max_Norm_Score"]
IDX = {f: i for i, f in enumerate(NINE)}
SUBSETS = {
    "Total only": ["Total Surprisal (Sum)"],
    "Peak Difficulty": ["Max Surprisal (Max)", "Max_2", "Max_3", "Max_Norm_Score"],
    "Global Load": ["Total Surprisal (Sum)", "Mean Surprisal", "Mean_Q1"],
    "Variance": ["Std Dev", "Max_Adj_Sum", "Max_Norm_Score"],
    "Orthogonal": ["Max Surprisal (Max)", "Mean Surprisal", "Max_Norm_Score"],
    "All nine": NINE,
}

def gpt_like(vals):
    s = np.asarray(vals, dtype=float); n = len(s)
    srt = np.sort(s)[::-1]; q = max(1, int(np.ceil(n * 0.25)))
    adj = np.max(s[:-1] + s[1:]) if n > 1 else s.max()
    tot = s.sum()
    return [tot, s.max(), s.std(), s.mean(), srt[:q].mean(), srt[1] if n > 1 else 0, srt[2] if n > 2 else 0, adj, s.max() / tot if tot != 0 else 0]

feat = pd.read_csv(P("MURIL", "Post_Processing", "MURIL", "Muril_surprisal_features.csv"), encoding="utf-8-sig")
row_of = {sid: i for i, sid in enumerate(feat["Sentence ID"].values)}
F0 = feat[NINE].to_numpy(dtype=float)
F1 = F0.copy(); F1[:, 8] = np.where(F0[:, 0] != 0, F0[:, 1] / np.where(F0[:, 0] != 0, F0[:, 0], 1), 0)
F2 = np.full_like(F0, np.nan); F3 = np.full_like(F0, np.nan)
n_changed = 0; n_sent = 0
print("streaming MuRIL scores")
with open(P("MURIL", "Post_Processing", "MURIL", "Muril_Clean_Surprisal.json"), encoding="utf-8") as fh:
    for line in fh:
        if not line.strip():
            continue
        for gid, g in json.loads(line).items():
            for sid, s in [(gid + ".0", g["reference"])] + [(f"{gid}.{i + 1}", v) for i, v in enumerate(g["variants"])]:
                last = {}; first = {}
                for m in s["metrics"]:
                    last[m["word"]] = m["score"]            # overwritten: last occurrence, order of first occurrence
                    first.setdefault(m["word"], m["score"])
                r = row_of[sid]
                F2[r] = gpt_like(list(last.values())); F3[r] = gpt_like(list(first.values()))
                n_sent += 1; n_changed += len(last) < len(s["metrics"])
assert not np.isnan(F2).any() and not np.isnan(F3).any()
E = {"sentences": n_sent, "sentences_with_a_repeated_word_form": n_changed,
     "mean_total_S0": float(F0[:, 0].mean()), "mean_total_S2_last": float(F2[:, 0].mean()), "mean_total_S3_first": float(F3[:, 0].mean()),
     "mean_share_of_total_dropped_S2": float(np.mean(1 - F2[:, 0] / F0[:, 0])), "mean_share_of_total_dropped_S3": float(np.mean(1 - F3[:, 0] / F0[:, 0]))}
print(json.dumps(E, indent=1))

keys = pd.read_csv(os.path.join(HERE, "ch4_shared_keys.csv"), encoding="utf-8-sig")
z = np.load(os.path.join(HERE, "ch4_preds.npz"))
y = z["y"]; i1 = z["i1"]; ginv = z["ginv"]
assert (keys["Label"].to_numpy() == y).all()
ri = keys["Ref_ID"].map(row_of).to_numpy(); vi = keys["Var_ID"].map(row_of).to_numpy()
sign = np.where(y == 1, 1.0, -1.0)[:, None]
groups = keys["Group_ID_g"].to_numpy()
G = int(ginv.max()) + 1; n_g = np.bincount(ginv, minlength=G).astype(float)
rng = np.random.default_rng(42)

def cv_pred(X):
    pred = np.empty(len(y), dtype=np.int8)
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        sc = StandardScaler().fit(X[tr]); lr = LogisticRegression(max_iter=2000).fit(sc.transform(X[tr]), y[tr])
        pred[te] = lr.predict(sc.transform(X[te]))
    return pred

def boot(cg, cm, reps=10000, chunk=250):
    a = np.bincount(ginv, weights=cg.astype(float), minlength=G); b = np.bincount(ginv, weights=cm.astype(float), minlength=G)
    d = []
    for _ in range(reps // chunk):
        idx = rng.integers(0, G, size=(chunk, G)); n = n_g[idx].sum(1)
        d.append(a[idx].sum(1) / n - b[idx].sum(1) / n)
    d = np.concatenate(d)
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], float((d > 0).mean())

R = {}
for cname, F in (("S0 as used", F0), ("S1 occurrence scores, max/total", F1), ("S2 word-form entries (last), max/total", F2), ("S3 word-form entries (first), max/total", F3)):
    X_all = sign * (F[ri] - F[vi]); R[cname] = {}
    for sname, feats in SUBSETS.items():
        cols = [IDX[f] for f in feats]
        pm = cv_pred(X_all[:, cols])
        pg = z["gpt_" + sname.replace(" ", "_")]
        cm1 = pm[i1] == 1; cg1 = pg[i1] == 1
        ci, share = boot(cg1, cm1)
        b = int((cg1 & ~cm1).sum()); c = int((~cg1 & cm1).sum())
        d = {"pair_acc_muril": float(cm1.mean()), "pair_acc_gpt": float(cg1.mean()), "diff_gpt_minus_muril": float(cg1.mean() - cm1.mean()),
             "ci95_diff": ci, "share_of_resamples_with_gpt_ahead": share, "gpt_only_correct": b, "muril_only_correct": c,
             "disagreement_rate": (b + c) / len(i1)}
        if cname.startswith("S0"):
            d["identical_to_ch4_verify_predictions"] = bool((pm == z["muril_" + sname.replace(" ", "_")]).all())
        R[cname][sname] = d
        print(f"  {cname:42s} {sname:16s} MuRIL {d['pair_acc_muril']:.6f}  GPT-2 {d['pair_acc_gpt']:.6f}  diff {d['diff_gpt_minus_muril']:+.6f}  CI {[round(v, 6) for v in ci]}")
E["conditions"] = R
with open(os.path.join(HERE, "ch4_sensitivity.json"), "w", encoding="utf-8") as fh:
    json.dump(E, fh, ensure_ascii=False, indent=1)
print("DONE")
