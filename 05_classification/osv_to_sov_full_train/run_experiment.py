"""
Train the seven published classifiers on the FULL Joachims matrix (nothing held
out) and evaluate them on the strict OSV -> SOV subset.

The strict held-out protocol is re-run here with the same classifier grid so the
two numbers sit side by side; a third, intermediate condition is included to
separate group-level leakage from row-level leakage.

Usage
-----
    python run_experiment.py                       # everything (default)
    python run_experiment.py --lms GPT             # one language model
    python run_experiment.py --conditions all_train
    python run_experiment.py --models "Logistic Regression" "MLP"
    python run_experiment.py --cv                  # + 5-fold GroupKFold on train
"""

import argparse
import copy
import os
import platform
import sys
import time
from typing import Dict, List

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import GroupKFold, cross_validate

import config
import data


try:  # Windows consoles default to cp1252 and choke on box-drawing characters
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, OSError):  # pragma: no cover
    pass


def log(msg: str, fh=None) -> None:
    print(msg, flush=True)
    if fh is not None:
        fh.write(msg + "\n")
        fh.flush()


def score(y_true, y_pred) -> Dict[str, float]:
    return {
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
    }


def mcnemar(a_correct: np.ndarray, b_correct: np.ndarray) -> Dict[str, float]:
    """Chi-square McNemar with continuity correction, on two correctness vectors."""
    from scipy.stats import chi2

    b = int(np.sum(a_correct & ~b_correct))   # A right, B wrong
    c = int(np.sum(~a_correct & b_correct))   # A wrong, B right
    if b + c == 0:
        return {"b": b, "c": c, "chi2": float("nan"), "p": float("nan")}
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    return {"b": b, "c": c, "chi2": stat, "p": float(chi2.sf(stat, 1))}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lms", nargs="+", default=list(config.FEATURE_CSVS),
                    choices=list(config.FEATURE_CSVS))
    ap.add_argument("--conditions", nargs="+", default=config.CONDITIONS,
                    choices=config.CONDITIONS)
    ap.add_argument("--subsets", nargs="+", default=list(config.FEATURE_EXPERIMENTS),
                    choices=list(config.FEATURE_EXPERIMENTS))
    ap.add_argument("--models", nargs="+", default=config.MODEL_NAMES,
                    choices=config.MODEL_NAMES)
    ap.add_argument("--cv", action="store_true",
                    help="also run 5-fold GroupKFold on the training set (slow)")
    ap.add_argument("--no-text", action="store_true",
                    help="skip attaching Devanagari sentence text to predictions")
    args = ap.parse_args()

    os.makedirs(config.OUT_DIR, exist_ok=True)
    os.makedirs(config.PRED_DIR, exist_ok=True)

    log_path = os.path.join(config.OUT_DIR, "run_log.txt")
    fh = open(log_path, "w", encoding="utf-8")

    log("=" * 78, fh)
    log("OSV -> SOV evaluation, full-training condition", fh)
    log("=" * 78, fh)
    log(f"python {platform.python_version()} | scikit-learn {sklearn.__version__} "
        f"| pandas {pd.__version__} | numpy {np.__version__}", fh)
    log(f"language models : {args.lms}", fh)
    log(f"conditions      : {args.conditions}", fh)
    log(f"feature subsets : {len(args.subsets)}", fh)
    log(f"classifiers     : {len(args.models)}", fh)
    log(f"GroupKFold CV   : {'on' if args.cv else 'off'}", fh)
    log("", fh)

    rows: List[dict] = []
    preds: Dict[tuple, pd.DataFrame] = {}
    results_csv = os.path.join(config.OUT_DIR, "results_all.csv")
    t_start = time.time()

    for lm in args.lms:
        log(f"\nLoading {lm} feature matrix …", fh)
        df = data.load_features(lm)
        mask = data.test_mask(df)
        n_test_groups = df.loc[mask, "Group_ID"].nunique()
        log(f"  {len(df):,} rows | {df['Group_ID'].nunique():,} groups", fh)
        log(f"  OSV->SOV test subset: {int(mask.sum()):,} rows "
            f"({int(mask.sum()) // 2:,} pairs) across {n_test_groups} reference groups", fh)

        for condition in args.conditions:
            train_df, test_df = data.split(df, condition)
            y_train = train_df["Label"].to_numpy()
            y_test = test_df["Label"].to_numpy()
            groups = train_df["Group_ID"]

            log(f"\n  -- {lm} | {condition} -- train {len(train_df):,} rows "
                f"({train_df['Group_ID'].nunique():,} groups) "
                f"| test {len(test_df):,} rows", fh)

            for subset in args.subsets:
                feats = [f for f in config.FEATURE_EXPERIMENTS[subset]
                         if f in train_df.columns]
                if not feats:
                    log(f"    [skip] {subset}: no usable features", fh)
                    continue

                X_train = train_df[feats]
                X_test = test_df[feats]

                log(f"    {subset}  ({len(feats)} features)", fh)
                header = (f"      {'Classifier':<22} | {'F1':>7} | {'Acc':>7} | "
                          f"{'Prec':>7} | {'Rec':>7} | {'secs':>6}")
                log(header, fh)
                log("      " + "-" * (len(header) - 6), fh)

                protos = config.build_models()
                for name in args.models:
                    t0 = time.time()
                    clf = copy.deepcopy(protos[name])
                    clf.fit(X_train, y_train)
                    y_pred = clf.predict(X_test)
                    m = score(y_test, y_pred)
                    elapsed = time.time() - t0

                    rec = {
                        "LM": lm,
                        "Condition": condition,
                        "Experiment": subset,
                        "Features": ", ".join(feats),
                        "Model": name,
                        "OSV_SOV_F1": m["F1"],
                        "OSV_SOV_Accuracy": m["Accuracy"],
                        "OSV_SOV_Precision": m["Precision"],
                        "OSV_SOV_Recall": m["Recall"],
                        "n_train_rows": len(train_df),
                        "n_train_groups": int(train_df["Group_ID"].nunique()),
                        "n_test_rows": len(test_df),
                        "n_test_groups": int(n_test_groups),
                        "fit_seconds": round(elapsed, 2),
                    }

                    if args.cv:
                        cv = cross_validate(
                            copy.deepcopy(protos[name]), X_train, y_train,
                            groups=groups, cv=GroupKFold(n_splits=5),
                            scoring=["f1", "accuracy", "precision", "recall"],
                            n_jobs=-1,
                        )
                        rec.update({
                            "CV_F1": cv["test_f1"].mean(),
                            "CV_Accuracy": cv["test_accuracy"].mean(),
                            "CV_Precision": cv["test_precision"].mean(),
                            "CV_Recall": cv["test_recall"].mean(),
                        })

                    rows.append(rec)

                    out = test_df[["Group_ID", "Ref_ID", "Var_ID",
                                   "ref_order", "var_order", "Label"]].copy()
                    out["Predicted"] = y_pred
                    out["Correct"] = out["Label"] == out["Predicted"]
                    preds[(lm, condition, subset, name)] = out

                    log(f"      {name:<22} | {m['F1']:>7.4f} | {m['Accuracy']:>7.4f} | "
                        f"{m['Precision']:>7.4f} | {m['Recall']:>7.4f} | {elapsed:>6.1f}", fh)

                # flush after every subset so a long run is never lost
                pd.DataFrame(rows).to_csv(results_csv, index=False)

    results = pd.DataFrame(rows)
    results.to_csv(results_csv, index=False)
    log(f"\nResults written -> {results_csv}", fh)

    # -- prediction dumps: the paper's headline config + the best per cell --
    text_map = None if args.no_text else data.id_to_text()

    def dump(key: tuple) -> None:
        lm, condition, subset, name = key
        out = preds[key].copy()
        if text_map is not None:
            out["Ref_Text"] = out["Ref_ID"].astype(str).map(text_map)
            out["Var_Text"] = out["Var_ID"].astype(str).map(text_map)
        slug = f"{lm}_{condition}_{subset.split('.')[0]}_{name}".replace(" ", "-")
        path = os.path.join(config.PRED_DIR, f"{slug}.csv")
        out.to_csv(path, index=False, encoding="utf-8-sig")
        log(f"  predictions -> {os.path.relpath(path, config.OUT_DIR)}", fh)

    log("\nWriting prediction dumps …", fh)
    wanted = set()
    for (lm, condition, subset, name) in preds:
        if name == "Logistic Regression" and subset.startswith("5."):
            wanted.add((lm, condition, subset, name))
    for (lm, condition), grp in results.groupby(["LM", "Condition"]):
        best = grp.loc[grp["OSV_SOV_F1"].idxmax()]
        wanted.add((lm, condition, best["Experiment"], best["Model"]))
    for key in sorted(wanted):
        dump(key)

    # -- McNemar: GPT vs MuRIL on the same OSV->SOV rows --
    if len(args.lms) == 2:
        log("\nMcNemar (GPT vs MuRIL) on the OSV->SOV subset:", fh)
        mc_rows = []
        for condition in args.conditions:
            for subset in args.subsets:
                for name in args.models:
                    ka = ("GPT", condition, subset, name)
                    kb = ("MuRIL", condition, subset, name)
                    if ka not in preds or kb not in preds:
                        continue
                    a = preds[ka].set_index(["Ref_ID", "Var_ID", "Label"])["Correct"]
                    b = preds[kb].set_index(["Ref_ID", "Var_ID", "Label"])["Correct"]
                    common = a.index.intersection(b.index)
                    if len(common) == 0:
                        continue
                    av = a.loc[common].to_numpy(dtype=bool)
                    bv = b.loc[common].to_numpy(dtype=bool)
                    res = mcnemar(av, bv)
                    mc_rows.append({
                        "Condition": condition, "Experiment": subset, "Model": name,
                        "n_aligned": len(common),
                        "GPT_correct": int(av.sum()), "MuRIL_correct": int(bv.sum()),
                        "GPT_only": res["b"], "MuRIL_only": res["c"],
                        "chi2": res["chi2"], "p": res["p"],
                    })
        if mc_rows:
            mc = pd.DataFrame(mc_rows)
            mc_path = os.path.join(config.OUT_DIR, "mcnemar_gpt_vs_muril.csv")
            mc.to_csv(mc_path, index=False)
            log(f"  -> {mc_path}", fh)
            head = mc[mc["Experiment"].str.startswith("5.")]
            for _, r in head.iterrows():
                log(f"  {r['Condition']:<15} {r['Model']:<22} "
                    f"GPT {r['GPT_correct']:>5} vs MuRIL {r['MuRIL_correct']:>5} "
                    f"| chi2={r['chi2']:.2f} p={r['p']:.3g}", fh)

    log(f"\nTotal wall clock: {time.time() - t_start:.1f}s", fh)
    fh.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
