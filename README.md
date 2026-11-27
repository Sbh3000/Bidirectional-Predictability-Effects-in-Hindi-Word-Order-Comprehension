# Bidirectional Predictability Effects in Hindi Word Order Comprehension

Code for the paper *Bidirectional Predictability Effects in Hindi Word Order
Comprehension* (Chinmay Pateria, Raveesh Vyas, Aadya Ranjan, Rajakrishnan
Rajkumar; Findings of EACL).

The paper compares an autoregressive (GPT-2, `surajp/gpt2-hindi`) and a masked
(MuRIL, `google/muril-base-cased`) language model as measures of lexical
predictability for Hindi word-order choice. A classifier trained on the pairwise
difference of sentence-level surprisal features predicts which of two
meaning-equivalent orders is the attested Hindi-Urdu Treebank (HUTB) sentence.

This repository contains code only. No data, model checkpoints or feature
matrices are included (see [Data](#data)).

## Repository layout

| Folder | Contents | Paper |
|---|---|---|
| `01_data/` | SSF-to-CoNLL conversion, tree lookup, dataset statistics, variant-tree reconstruction | §3.1 |
| `02_language_models/` | MuRIL domain-adaptive fine-tuning on EMILLE and MuRIL surprisal extraction | §3.2, App. B |
| `03_features/` | Word-level aggregation and the nine sentence-level surprisal features | §3.3 |
| `04_joachims/` | Pairwise (reference − variant) transformation | §3.4 |
| `05_classification/` | Classifier grid, held-out OSV→SOV pipelines, feature correlation/PCA | §4.1, §4.2, App. E, App. G |
| `06_human_validation/` | Forced-choice item features, training with leakage control, inference | §4.5, App. J |
| `07_analysis/` | Dependency-length features and locality classifiers, disagreement splits | §4.4 |
| `08_camera_ready/` | Corrected analyses behind the camera-ready numbers (see below) | throughout |

## Paper results and the scripts that produce them

Section, table and appendix numbers refer to the camera-ready paper.

| Result | Script(s) |
|---|---|
| Dataset counts (§3.1), variants per reference (App. C, Table 9) | `01_data/`, `08_camera_ready/recomputation/ch3_verify_a.py` |
| Classification summary and full grid (Table 1, Table 14) | `05_classification/gpt2_classification.py`, `05_classification/muril_classification.py` |
| McNemar test (§4.1) and word-order transitions (App. D, Table 10) | `08_camera_ready/table7_fix.py` |
| `Max_Norm_Score` in GPT-2's definition (§4.1) | `08_camera_ready/mns_matched.py` |
| MuRIL features computed exactly as GPT-2's (§4.1, §4.2) | `08_camera_ready/recomputation/ch4_sensitivity.py` (whole corpus), `08_camera_ready/recomputation/ch5_verify.py` (held-out subset) |
| Held-out OSV→SOV evaluation, bootstrap interval, sign test (§4.2, Table 2) | `08_camera_ready/strict_like_for_like.py` (upstream: `05_classification/*_wordorder_pipeline.py`) |
| Classifier weights with and without dependency length (Table 3), dependency locality (§4.4, Table 4; App. K, Table 15) | `08_camera_ready/recomputation/ch6_verify.py`; relabelled held-out sets: `08_camera_ready/recomputation/ch6_verify_b.py` (upstream: `07_analysis/dependency_locality/`) |
| Linguistic profile of OSV and SOV references (§4.3, App. F, Table 13) | `08_camera_ready/recomputation/ch5_profile.py`, `08_camera_ready/recomputation/ch5_profile_b.py` |
| Human validation (§4.5, Table 5, App. J) | `06_human_validation/`, `08_camera_ready/recomputation/ch7_verify.py` |
| Feature correlations and PCA (App. E, Figure 4, Table 11) | `05_classification/feature_correlation_pca.py` |
| Whole-corpus logistic-regression weights (App. E, Table 12) | `08_camera_ready/weights_fix.py` |
| Worked-example disagreement counts (App. H) | `08_camera_ready/recomputation/ch5_verify.py` |
| Subword segmentation of case markers (App. M, Table 16) | `08_camera_ready/tok.py` |

### Camera-ready corrections (`08_camera_ready/`)

The scripts in `08_camera_ready/` replace parts of the original pipeline for
the camera-ready version:

- **McNemar and Table 10** (`table7_fix.py`): GPT-2 and MuRIL predictions are
  paired by reference and variant identifier rather than by row position, and
  both models use the same nine features.
- **Whole-corpus weights** (`weights_fix.py`): refitted on the nine features
  of the paper.
- **Held-out comparison** (`strict_like_for_like.py`): both models are
  evaluated on the same 1,740 held-out rows, with a group-level bootstrap and
  an exact sign test.
- **`recomputation/`**: scripts that recompute the dataset statistics, the
  feature-definition sensitivity analyses, the linguistic profile, the
  locality analyses on variant trees re-projected from the reference trees,
  and the human-validation statistics. Each takes the project root as its
  first argument and writes JSON/CSV evidence next to itself. Run
  `ch4_verify.py` before `ch4_sensitivity.py`, `ch3_verify_d.py` before
  `ch6_verify.py`, and `ch5_profile.py` before `ch5_profile_b.py`.

## Data

The data are not redistributed here. To run the pipeline you need:

- **HUTB** (Hindi-Urdu Treebank), pre-release 0.05 (InterChunk and IntraChunk
  SSF), obtained under its licence.
- **EMILLE** Hindi written corpus, obtained under its licence, for the
  domain-adaptive fine-tuning.
- **Reference–variant pairs**: preverbal constituents of each HUTB reference
  are permuted with the tree linearizer of
  <https://github.com/TanviKandalla/Spoken-Hindi-Project>; see §3.1 of the paper.
- **Human judgments** (§4.5): reused from the forced-choice study of
  Ranjan et al. (2022), *Discourse Context Predictability Effects in Hindi
  Word Order* (EMNLP 2022), and not included.

### Expected folder layout

Scripts address their inputs relative to a project root with the following
folders, which hold the data and intermediate files:

```
<project_root>/
  Data/Reference_Variants/          Eval_Ref-Var_HUTB.json (reference–variant pairs)
  MURIL/muril_chk/                  fine-tuned MuRIL checkpoint
  MURIL/Post_Processing/            MuRIL surprisal, features and Joachims matrices
  GPT2/Post_Processing/             GPT-2 surprisal, features and Joachims matrices
  Qualitative Analysis/HDTB/        HUTB pre-release 0.05
  Qualitative Analysis/Non-Canonical Order Classification/   word orders, trees, predictions
  Qualitative Analysis/Dependency_Locality/                  dependency-length features
  Human Validation/                 study items and judgments
```

Run the scripts from the project root. Two folders locate their inputs relative
to their own position and should be placed as in the original layout:
`07_analysis/dependency_locality/*` in `Qualitative Analysis/Dependency_Locality/`,
and `06_human_validation/0*_*.py` in `Human Validation/Model_Tests/`.

`08_camera_ready/tok.py` and `08_camera_ready/recomputation/ch5_profile.py`
need the GPT-2 tokenizer files (`vocab.json`, `merges.txt`) of
`surajp/gpt2-hindi`, downloaded from the Hugging Face Hub into
`08_camera_ready/gpt2hi/` (for `ch5_profile.py`, pass that folder as the second
argument).

## Environment

- Language-model fine-tuning and surprisal extraction (Python 3.10, CUDA 11.8):
  `requirements-lm.txt`.
- Feature computation, classification and analysis (Python 3.13):
  `requirements-analysis.txt`.

## Not included

- The GPT-2 fine-tuning and surprisal-extraction code. The GPT-2 settings are
  listed in Appendix B of the paper.
- Fine-tuned checkpoints and the Joachims-transformed feature matrices.

## License

The code is released under the MIT License (see `LICENSE`). The license covers
the code in this repository only, not the datasets or models it uses, which
remain under their own licenses.
