# OSV -> SOV evaluation with all sets in training

A self-contained re-run of the object-fronted (OSV reference -> SOV variant)
evaluation in which **nothing is held out of the classifier training set**.

The published protocol, implemented in
`../Non-Canonical Order Classification/{GPT,Muril}_WordOrder_Classification_Pipeline.ipynb`,
removes every reference group that contributes an OSV->SOV pair before training,
so the classifier meets those sentences for the first time at test. This folder
keeps the evaluation subset identical but lets the full Joachims matrix into
training, and reports the two side by side.

Nothing here writes to the original folder; the feature matrices and the cached
word-order annotations are read from it.

## Conditions

All three score the **same** rows: OSV reference -> SOV variant, 1,740 Joachims
rows (870 reference-variant pairs) from 77 reference groups, for both language
models. Only the training set changes.

| Condition | Training set |
|---|---|
| `strict_holdout` | the published split - all 77 OSV->SOV reference groups removed |
| `all_train` | the entire matrix, evaluated rows included |
| `group_included` | the 77 groups stay in training, but the evaluated rows themselves are removed |

`group_included` is the control that separates the two things `all_train`
changes at once: seeing the *sentences* (other variants of the same reference)
versus seeing the *exact evaluated pairs*.

## Grid

- **Language models**: GPT-2 (Hindi, EMILLE-adapted) and MuRIL, from
  `GPT_joachims_transformed.csv` and `Muril_joachims_transformed.csv`.
- **Feature subsets** (9 features total, `Peak_ZScore` excluded per the paper's
  definition): Peak Difficulty, Global Load, Variance, Orthogonal Champions,
  Baseline (All).
- **Classifiers** (the seven from the paper): Logistic Regression, Ridge,
  Decision Tree (depth 15), Random Forest (200 x depth 20), HistGradientBoosting
  (200 iters), GaussianNB, MLP (64-32, early stopping).

2 language models x 3 conditions x 5 subsets x 7 classifiers = 210 fits.

## Word-order annotation

Reference and variant word orders are read from `word_orders.json` in the strict
folder, the cache the notebooks produced via
SSF -> CoNLL-U -> LCS variant projection -> `detect_word_order`. That cache is
language-model independent (both notebooks derive it from the same HDTB trees
and the same variant texts), so the same annotation is applied to both feature
matrices. The subset definition is the strict one - full OSV reference, full SOV
variant - for both models, matching the paper rather than the looser
O-start/S-start mask left in the MuRIL notebook.

## Running

```bash
cd "Qualitative Analysis/OSV_to_SOV_Full_Train"
python run_experiment.py          # full grid, ~45-60 min on CPU
python make_summary.py            # results_all.csv -> summary.md
```

Useful flags:

```bash
python run_experiment.py --conditions all_train          # only the new condition
python run_experiment.py --lms GPT --models "Logistic Regression"
python run_experiment.py --cv                            # + 5-fold GroupKFold on train (slow)
python run_experiment.py --no-text                       # skip Devanagari in prediction dumps
```

`results_all.csv` is rewritten after every feature subset, so a long run can be
inspected or interrupted without losing what has finished.

## Files

| File | Purpose |
|---|---|
| `config.py` | paths, feature subsets, the seven classifiers, condition names |
| `data.py` | loading, word-order annotation, the three train/test splits |
| `run_experiment.py` | the grid; writes results, prediction dumps, McNemar |
| `make_summary.py` | renders `outputs/summary.md` from `results_all.csv` |
| `outputs/results_all.csv` | one row per (LM, condition, subset, classifier) |
| `outputs/summary.md` | readable comparison tables |
| `outputs/mcnemar_gpt_vs_muril.csv` | GPT vs MuRIL on the same aligned rows, per cell |
| `outputs/predictions/*.csv` | per-row predictions with Devanagari text, for the all-features Logistic Regression and for the best classifier in each cell |
| `outputs/run_log.txt` | full console log with per-fit timings |

Prediction CSVs are written as UTF-8 with BOM so Devanagari renders correctly in
Excel.

## Reading the results

The evaluation set is 0.23% of the training matrix, so a global linear model is
barely moved by including it; a high-capacity model that can memorise individual
rows is not. Comparing `all_train` against `strict_holdout` per classifier is
therefore a measure of how much of each classifier's headroom on this subset
comes from having seen the material, and `group_included` tells you whether that
comes from the sentences or from the exact pairs.
