"""Chapter 5 evidence, profile check part B: for the measures that part A did not
reproduce, try the alternative definitions that the report's wording allows
(punctuation excluded from the word count; dependency length over different
sets of arcs) and see which one gives the reported values.  Read-only.

Usage: python ch5_profile_b.py <project_root>
Writes: ch5_profile_b.json
"""
import sys, io, json, os
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
ROOT = sys.argv[1]; HERE = os.path.dirname(os.path.abspath(__file__))
P = lambda *p: os.path.join(ROOT, *p)
D = pd.read_csv(os.path.join(HERE, "ch5_profile_per_sentence.csv"))
order = dict(zip(D["sid"], D["order"])); vpos = {}
CORE = {"ने", "को", "से", "में", "पर", "का", "के", "की", "तक"}
PUNCT = {"SYM", "PUNC"}
trees = {}; cur = None
with open(P("Qualitative Analysis", "Non-Canonical Order Classification", "reference_trees.conllu"), encoding="utf-8") as fh:
    for raw in fh:
        line = raw.rstrip("\n")
        if "# sent_id" in line and "=" in line:
            cur = line.split("=", 1)[1].strip(); cur = cur if cur in order else None
            if cur: trees[cur] = []
            continue
        if cur is None or not line.strip() or line.startswith("#"): continue
        p = line.split("\t")
        if len(p) >= 8 and p[0].strip().isdigit():
            trees[cur].append((int(p[0]), p[1].strip(), p[3].strip(), int(p[6]) if p[6].lstrip("-").isdigit() else 0, p[7].strip()))
with open(P("GPT2", "Post_Processing", "GPT2_without_duplicates_surprisal.json"), encoding="utf-8") as fh:
    gpt = json.load(fh)
gref = {k + ".0": v["reference"] for k, v in gpt.items() if k + ".0" in order}
del gpt
ov = D.set_index("sid")
rows = []
for sid, toks in trees.items():
    n_all = len(toks); nonp = [t for t in toks if t[2] not in PUNCT]; n = len(nonp)
    psp = [t for t in toks if t[2] == "PSP"]; core = [t for t in psp if t[1] in CORE]
    # verb position: object_to_verb etc. were built from it; recover from part A is not stored, so use the last VM as a proxy only for the pre-verbal count
    arcs_all = [abs(t[0] - t[3]) for t in toks if t[3] > 0]
    arcs_nopunct = [abs(t[0] - t[3]) for t in toks if t[3] > 0 and t[2] not in PUNCT and t[4] != "rsym"]
    arcs_with_root = [abs(t[0] - t[3]) for t in toks]
    g = gref.get(sid, {})
    gp = [g[t[1]] for t in nonp if t[1] in g]
    seen = set(); gp_unique = []
    for t in nonp:
        if t[1] in g and t[1] not in seen:
            seen.add(t[1]); gp_unique.append(g[t[1]])
    rows.append({"sid": sid, "order": order[sid], "words_without_punctuation": n,
                 "all_postpositions_per_word_nopunct": len(psp) / n, "core_markers_per_word_nopunct": len(core) / n,
                 "mean_dep_all_arcs": float(np.mean(arcs_all)) if arcs_all else np.nan,
                 "mean_dep_without_punct_arcs": float(np.mean(arcs_nopunct)) if arcs_nopunct else np.nan,
                 "mean_dep_arcs_over_all_tokens": float(np.sum(arcs_all) / n_all), "mean_dep_arcs_over_nonpunct_tokens": float(np.sum(arcs_nopunct) / n),
                 "gpt_mean_over_nonpunct_occurrences": float(np.mean(gp)) if gp else np.nan,
                 "gpt_mean_over_nonpunct_word_forms": float(np.mean(gp_unique)) if gp_unique else np.nan})
B = pd.DataFrame(rows)
TARGET = {"words_without_punctuation": (21.86, 20.54, 0.057), "all_postpositions_per_word_nopunct": (0.194, 0.204, -0.071),
          "core_markers_per_word_nopunct": (0.177, 0.185, -0.054),
          "mean_dep_all_arcs": (3.216, 3.339, -0.067), "mean_dep_without_punct_arcs": (3.216, 3.339, -0.067),
          "mean_dep_arcs_over_all_tokens": (3.216, 3.339, -0.067), "mean_dep_arcs_over_nonpunct_tokens": (3.216, 3.339, -0.067),
          "gpt_mean_over_nonpunct_occurrences": (5.308, 5.168, 0.042), "gpt_mean_over_nonpunct_word_forms": (5.308, 5.168, 0.042)}
out = {}
rng = np.random.default_rng(42)
for m, (ro, rs, rd) in TARGET.items():
    a = B.loc[B["order"] == "OSV", m].dropna().to_numpy(); b = B.loc[B["order"] == "SOV", m].dropna().to_numpy()
    U = mannwhitneyu(a, b, alternative="two-sided")
    delta = 2 * U.statistic / (len(a) * len(b)) - 1
    bs = []
    for _ in range(1000):
        x = a[rng.integers(0, len(a), len(a))]; y = b[rng.integers(0, len(b), len(b))]
        bs.append(2 * mannwhitneyu(x, y).statistic / (len(x) * len(y)) - 1)
    match = abs(a.mean() - ro) <= 0.006 + 0.0006 * abs(ro) and abs(b.mean() - rs) <= 0.006 + 0.0006 * abs(rs) and abs(delta - rd) <= 0.006
    out[m] = {"mean_osv": float(a.mean()), "mean_sov": float(b.mean()), "cliffs_delta": float(delta),
              "delta_ci95_bootstrap": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "p_mannwhitney": float(U.pvalue),
              "reported": [ro, rs, rd], "matches_report": bool(match)}
    print(f"{m:40s} {a.mean():8.3f} {b.mean():8.3f} {delta:+7.3f}   reported {ro}, {rs}, {rd:+.3f}   {'YES' if match else 'no'}")
json.dump(out, open(os.path.join(HERE, "ch5_profile_b.json"), "w", encoding="utf-8"), indent=1)
