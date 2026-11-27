"""
Turn outputs/results_all.csv into a readable Markdown report.

    python make_summary.py
"""

import os
import sys

import pandas as pd

import config

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, OSError):  # pragma: no cover
    pass

RESULTS = os.path.join(config.OUT_DIR, "results_all.csv")
SUMMARY = os.path.join(config.OUT_DIR, "summary.md")

COND_LABEL = {
    "strict_holdout": "Strict held-out (published)",
    "all_train": "All sets in training",
    "group_included": "Groups kept, test rows removed",
}
COND_ORDER = ["strict_holdout", "all_train", "group_included"]


def md_table(df: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    """Minimal Markdown table writer (no tabulate dependency)."""
    cols = list(df.columns)
    out = ["| " + " | ".join(str(c) for c in cols) + " |",
           "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(floatfmt.format(v) if isinstance(v, float) else str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def main() -> int:
    if not os.path.exists(RESULTS):
        print(f"missing {RESULTS} - run run_experiment.py first")
        return 1

    df = pd.read_csv(RESULTS)
    conds = [c for c in COND_ORDER if c in set(df["Condition"])]
    lines = []

    lines.append("# OSV -> SOV evaluation: training on all sets vs the strict held-out split\n")
    n_test = int(df["n_test_rows"].iloc[0])
    n_groups = int(df["n_test_groups"].iloc[0])
    lines.append(
        f"Evaluation subset in every row below: **OSV reference -> SOV variant**, "
        f"{n_test:,} Joachims rows ({n_test // 2:,} reference-variant pairs) "
        f"drawn from {n_groups} reference groups. Only the *training* set differs "
        f"between conditions.\n"
    )
    lines.append("| Condition | Meaning |")
    lines.append("|---|---|")
    for c in conds:
        detail = {
            "strict_holdout": "all 77 OSV->SOV reference groups removed from training",
            "all_train": "nothing removed; the evaluated rows are themselves in training",
            "group_included": "the 77 groups stay in training, the evaluated rows are removed",
        }[c]
        lines.append(f"| `{c}` | {COND_LABEL[c]} - {detail} |")
    lines.append("")

    train_sizes = (df.groupby(["LM", "Condition"])[["n_train_rows", "n_train_groups"]]
                     .first().reset_index())
    train_sizes["Condition"] = train_sizes["Condition"].map(COND_LABEL)
    lines.append("## Training-set sizes\n")
    lines.append(md_table(train_sizes.rename(columns={
        "n_train_rows": "Train rows", "n_train_groups": "Train groups"})))
    lines.append("")

    # ── headline: All-Features subset, every classifier, F1 per condition ──
    lines.append("## All-features subset - F1 on the OSV->SOV set\n")
    for lm in sorted(df["LM"].unique()):
        sub = df[(df["LM"] == lm) & (df["Experiment"].str.startswith("5."))]
        piv = sub.pivot_table(index="Model", columns="Condition",
                              values="OSV_SOV_F1").reindex(columns=conds)
        piv = piv.reindex([m for m in config.MODEL_NAMES if m in piv.index])
        if "all_train" in piv and "strict_holdout" in piv:
            piv["delta (all - strict)"] = piv["all_train"] - piv["strict_holdout"]
        piv = piv.rename(columns=COND_LABEL).reset_index()
        lines.append(f"### {lm}\n")
        lines.append(md_table(piv))
        lines.append("")

    # ── full grid: best classifier per (LM, condition, subset) ──
    lines.append("## Best classifier per feature subset\n")
    idx = df.groupby(["LM", "Condition", "Experiment"])["OSV_SOV_F1"].idxmax()
    best = df.loc[idx, ["LM", "Condition", "Experiment", "Model",
                        "OSV_SOV_F1", "OSV_SOV_Accuracy"]]
    for lm in sorted(best["LM"].unique()):
        sub = best[best["LM"] == lm]
        piv_f1 = sub.pivot_table(index="Experiment", columns="Condition",
                                 values="OSV_SOV_F1").reindex(columns=conds)
        piv_m = sub.pivot_table(index="Experiment", columns="Condition",
                                values="Model", aggfunc="first").reindex(columns=conds)
        tab = pd.DataFrame(index=piv_f1.index)
        for c in conds:
            tab[COND_LABEL[c]] = [f"{f:.4f} ({m})" for f, m in
                                  zip(piv_f1[c], piv_m[c])]
        tab = tab.reset_index()
        lines.append(f"### {lm}\n")
        lines.append(md_table(tab))
        lines.append("")

    # ── overall best per (LM, condition) ──
    lines.append("## Overall best per language model\n")
    idx = df.groupby(["LM", "Condition"])["OSV_SOV_F1"].idxmax()
    top = df.loc[idx, ["LM", "Condition", "Experiment", "Model",
                       "OSV_SOV_F1", "OSV_SOV_Accuracy"]].copy()
    top["Condition"] = top["Condition"].map(COND_LABEL)
    lines.append(md_table(top.rename(columns={
        "OSV_SOV_F1": "F1", "OSV_SOV_Accuracy": "Accuracy"})))
    lines.append("")

    mc_path = os.path.join(config.OUT_DIR, "mcnemar_gpt_vs_muril.csv")
    if os.path.exists(mc_path):
        mc = pd.read_csv(mc_path)
        mc = mc[mc["Experiment"].str.startswith("5.")].copy()
        mc["Condition"] = mc["Condition"].map(COND_LABEL)
        lines.append("## McNemar, GPT vs MuRIL on the same rows (all-features subset)\n")
        lines.append(md_table(mc[["Condition", "Model", "n_aligned", "GPT_correct",
                                  "MuRIL_correct", "GPT_only", "MuRIL_only",
                                  "chi2", "p"]]))
        lines.append("")

    text = "\n".join(lines)
    with open(SUMMARY, "w", encoding="utf-8") as fh:
        fh.write(text)
    print(text)
    print(f"\nWritten -> {SUMMARY}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
