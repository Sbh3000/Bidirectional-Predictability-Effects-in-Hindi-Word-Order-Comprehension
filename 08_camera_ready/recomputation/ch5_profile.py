"""Chapter 5 evidence: an independent recomputation of those measures of the
linguistic profile (linguistic_profile_report.pdf, 29 July 2026) whose
definition is clear enough to reimplement.  The report's own scripts are not
retained, so this is a check, not a rerun: each recomputed mean and effect size
is printed beside the reported value.  Read-only.

Also: what the SVO label of the main-verb rule captures, and how the two
tokenisers segment the core case markers.

Usage:  python ch5_profile.py <project_root> <dir with gpt2-hindi vocab.json, merges.txt>
Writes: ch5_profile.json
"""
import sys, io, json, os, collections
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
ROOT, TOKDIR = sys.argv[1], sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__))
P = lambda *p: os.path.join(ROOT, *p)
NC = P("Qualitative Analysis", "Non-Canonical Order Classification")
E = {}

# ------------------------------------------------------------------ trees
def read_trees(path):
    sents = {}; cur = None
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            if "# sent_id" in line and "=" in line:
                cur = line.split("=", 1)[1].strip(); sents[cur] = []; continue
            if line.startswith("#") or not line.strip() or cur is None:
                continue
            p = line.split("\t")
            if len(p) < 8:
                continue
            try: idx = int(p[0].strip())
            except ValueError: continue
            sents[cur].append({"idx": idx, "word": p[1].strip(), "pos": p[3].strip(),
                               "head": int(p[6]) if p[6].lstrip("-").isdigit() else 0, "deprel": p[7].strip()})
    for s in sents.values():
        s.sort(key=lambda r: r["idx"])
    return sents

SUBJ = {"k1", "k1s", "k1u", "pk1"}; OBJ = {"k2", "k2p", "k2s", "k2u"}
GROUP_INTERNAL = {"compound", "ccof", "aux", "pof", "vmod"}

def verb_groups(tokens):                      # copied from run_dep_locality_expanded.py
    idx = {t["idx"]: t for t in tokens}; out = []
    for v in tokens:
        if v["pos"] != "VM": continue
        group = {v["idx"]}; cur = v
        while True:
            h = idx.get(cur["head"])
            if h is None or h["pos"] != "VAUX": break
            if cur["deprel"] not in GROUP_INTERNAL: break
            group.add(h["idx"]); cur = h
        changed = True
        while changed:
            changed = False
            for t in tokens:
                if t["pos"] == "VAUX" and t["head"] in group and t["idx"] not in group:
                    group.add(t["idx"]); changed = True
        out.append((v, group))
    return out

def detect_expanded(tokens):                  # same rule, returning the positions as well
    if not tokens: return "UNKNOWN", None
    groups = verb_groups(tokens)
    if not groups: return "UNKNOWN", None
    def rank(g):
        v, members = g
        return (0 if any(t["head"] == 0 for t in tokens if t["idx"] in members) else 1, -v["idx"])
    for v, members in sorted(groups, key=rank):
        s = o = None
        for t in tokens:
            if t["head"] in members:
                if t["deprel"] in SUBJ and s is None: s = t["idx"]
                elif t["deprel"] in OBJ and o is None: o = t["idx"]
        if s is not None and o is not None:
            return "".join(x[0] for x in sorted([("S", s), ("O", o), ("V", v["idx"])], key=lambda z: z[1])), (s, o, v["idx"])
    return "UNKNOWN", None

def detect_main_verb(tokens):                 # the notebook's rule, returning positions
    verbs = [t for t in tokens if t["deprel"] in ("main", "root") and t["pos"] == "VM"] or [t for t in tokens if t["pos"] == "VM"]
    for verb in verbs:
        s = o = None
        for t in tokens:
            if t["head"] == verb["idx"]:
                if t["deprel"] == "k1": s = t["idx"]
                elif t["deprel"] == "k2": o = t["idx"]
        if s is not None and o is not None:
            return "".join(x[0] for x in sorted([("S", s), ("O", o), ("V", verb["idx"])], key=lambda z: z[1])), (s, o, verb["idx"])
    return "UNKNOWN", None

print("reading trees")
trees = read_trees(os.path.join(NC, "reference_trees.conllu"))
with open(P("Qualitative Analysis", "Dependency_Locality", "expanded_word_orders.json"), encoding="utf-8") as fh:
    wx = json.load(fh)["references"]
with open(os.path.join(NC, "word_orders.json"), encoding="utf-8") as fh:
    wo = json.load(fh)["references"]
lab = {}; pos3 = {}
agree_vg = agree_mv = 0
for sid, toks in trees.items():
    l, p = detect_expanded(toks); lab[sid] = l; pos3[sid] = p
    agree_vg += l == wx.get(sid)
    agree_mv += detect_main_verb(toks)[0] == wo.get(sid)
E["detector_check"] = {"trees": len(trees), "verb_group_labels_equal_to_cache": agree_vg, "main_verb_labels_equal_to_cache": agree_mv,
                       "verb_group_counts": dict(collections.Counter(lab.values()).most_common())}
print(json.dumps(E["detector_check"]))

# ------------------------------------------------------------------ per-sentence measures
CORE = {"ने", "को", "से", "में", "पर", "का", "के", "की", "तक"}
def subtree_size(tokens, root):
    kids = collections.defaultdict(list)
    for t in tokens: kids[t["head"]].append(t["idx"])
    n = 0; stack = [root]
    while stack:
        x = stack.pop(); n += 1; stack.extend(kids.get(x, []))
    return n

dep = pd.read_csv(P("Qualitative Analysis", "Dependency_Locality", "dep_lengths.csv"), encoding="utf-8-sig").set_index("sent_id")
mf = pd.read_csv(P("MURIL", "Post_Processing", "MURIL", "Muril_surprisal_features.csv"), encoding="utf-8-sig").set_index("Sentence ID")
gf = pd.read_csv(P("GPT2", "Post_Processing", "GPT2_Features.csv"), encoding="utf-8-sig").set_index("Sentence ID")
txt = pd.read_csv(os.path.join(NC, "Muril_surprisal_analysis.csv"), encoding="utf-8-sig", usecols=["Sentence ID", "Type", "Text"])
txt = txt[txt["Type"] == "Reference"].set_index("Sentence ID")["Text"]
print("loading GPT-2 reference scores")
with open(P("GPT2", "Post_Processing", "GPT2_without_duplicates_surprisal.json"), encoding="utf-8") as fh:
    gpt = json.load(fh)
gref = {k + ".0": v["reference"] for k, v in gpt.items()}
del gpt

rows = []
for sid, toks in trees.items():
    if lab[sid] not in ("SOV", "OSV"):
        continue
    s, o, v = pos3[sid]; n = len(toks); by = {t["idx"]: t for t in toks}
    psp = [t for t in toks if t["pos"] == "PSP"]
    core = [t for t in toks if t["word"] in CORE and t["pos"] == "PSP"]
    r = {"sid": sid, "order": lab[sid], "tree_tokens": n, "text_words": len(str(txt.get(sid, "")).split()),
         "subject_to_verb": abs(v - s), "object_to_verb": abs(v - o), "sum_of_two": abs(v - s) + abs(v - o),
         "auxiliaries": sum(t["pos"] == "VAUX" for t in toks),
         "all_postpositions_per_word": len(psp) / n, "core_markers_per_word": len(core) / n,
         "preverbal_core_per_word": sum(t["idx"] < v for t in core) / n,
         "object_weight": subtree_size(toks, o), "subject_weight": subtree_size(toks, s),
         "mean_dependency_length": float(dep["dep_mean"].get(sid, np.nan)),
         "muril_total": float(mf["Total Surprisal (Sum)"].get(sid, np.nan)), "muril_mean": float(mf["Mean Surprisal"].get(sid, np.nan)),
         "muril_max": float(mf["Max Surprisal (Max)"].get(sid, np.nan))}
    g = gref.get(sid)
    if g:
        vals = list(g.values())
        r["gpt_whole_sentence"] = float(np.mean(vals)); r["gpt_first_word"] = float(vals[0])
        r["gpt_verb"] = float(g.get(by[v]["word"], np.nan))
        r["gpt_subject_head"] = float(g.get(by[s]["word"], np.nan)); r["gpt_object_head"] = float(g.get(by[o]["word"], np.nan))
        cm = [g[t["word"]] for t in core if t["word"] in g]
        r["gpt_core_case_markers"] = float(np.mean(cm)) if cm else np.nan
        pm = [g[t["word"]] for t in psp if t["word"] in g]
        r["gpt_all_postpositions"] = float(np.mean(pm)) if pm else np.nan
    rows.append(r)
D = pd.DataFrame(rows)
D.to_csv(os.path.join(HERE, "ch5_profile_per_sentence.csv"), index=False)
E["sample"] = {"SOV": int((D["order"] == "SOV").sum()), "OSV": int((D["order"] == "OSV").sum())}
print(E["sample"])

REPORT = {  # OSV mean, SOV mean, raw Cliff's delta, as printed in the report / paper table
    "subject_to_verb": (3.971, 9.466, -0.642), "object_to_verb": (8.473, 2.679, 0.801), "sum_of_two": (12.44, 12.15, -0.009),
    "auxiliaries": (1.686, 1.419, 0.124), "all_postpositions_per_word": (0.194, 0.204, -0.071), "core_markers_per_word": (0.177, 0.185, -0.054),
    "preverbal_core_per_word": (0.158, 0.169, -0.082), "object_weight": (5.149, 4.775, 0.093), "subject_weight": (3.214, 3.203, 0.026),
    "mean_dependency_length": (3.216, 3.339, -0.067), "tree_tokens": (21.86, 20.54, 0.057), "text_words": (21.86, 20.54, 0.057),
    "muril_total": (64.60, 59.26, 0.061), "muril_mean": (2.942, 2.812, 0.026), "muril_max": (16.10, 15.66, 0.028),
    "gpt_whole_sentence": (5.308, 5.168, 0.042), "gpt_first_word": (13.02, 12.77, 0.001), "gpt_verb": (3.405, 3.020, 0.025),
    "gpt_subject_head": (3.884, 4.500, -0.081), "gpt_object_head": (4.686, 4.805, -0.011), "gpt_core_case_markers": (2.140, 2.003, 0.096),
    "gpt_all_postpositions": (2.140, 2.003, 0.096)}
rng = np.random.default_rng(42)
M = {}
print(f"{'measure':28s} {'OSV':>8s} {'SOV':>8s} {'delta':>7s}   reported: OSV, SOV, delta   match")
for m, (ro, rs, rd) in REPORT.items():
    a = D.loc[D["order"] == "OSV", m].dropna().to_numpy(); b = D.loc[D["order"] == "SOV", m].dropna().to_numpy()
    U = mannwhitneyu(a, b, alternative="two-sided")
    delta = 2 * U.statistic / (len(a) * len(b)) - 1
    bs = []
    for _ in range(1000):
        x = a[rng.integers(0, len(a), len(a))]; y = b[rng.integers(0, len(b), len(b))]
        bs.append(2 * mannwhitneyu(x, y).statistic / (len(x) * len(y)) - 1)
    tol_o = 0.006 * max(1, abs(ro)) if abs(ro) < 30 else 0.06
    match = abs(a.mean() - ro) <= max(0.006, 0.0015 * abs(ro) + 0.005) and abs(b.mean() - rs) <= max(0.006, 0.0015 * abs(rs) + 0.005) and abs(delta - rd) <= 0.006
    M[m] = {"n_osv": int(len(a)), "n_sov": int(len(b)), "mean_osv": float(a.mean()), "mean_sov": float(b.mean()), "cliffs_delta": float(delta),
            "delta_ci95_bootstrap": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "p_mannwhitney": float(U.pvalue),
            "reported_osv": ro, "reported_sov": rs, "reported_delta": rd, "matches_report": bool(match)}
    print(f"{m:28s} {a.mean():8.3f} {b.mean():8.3f} {delta:+7.3f}   {ro}, {rs}, {rd:+.3f}   {'YES' if match else 'no'}")
E["measures"] = M

# ------------------------------------------------------------------ what does SVO capture (main-verb rule)?
svo = collections.Counter(); pos_k2 = collections.Counter(); words_k2 = collections.Counter(); size_k2 = []
for sid, toks in trees.items():
    l, p = detect_main_verb(toks)
    if l != "SVO": continue
    s, o, v = p; by = {t["idx"]: t for t in toks}
    svo["references"] += 1
    pos_k2[by[o]["pos"]] += 1; words_k2[by[o]["word"]] += 1; size_k2.append(subtree_size(toks, o))
def contains_verb(toks, root):
    kids = collections.defaultdict(list)
    for t in toks: kids[t["head"]].append(t)
    stack = [root]; by = {t["idx"]: t for t in toks}
    while stack:
        x = stack.pop()
        if by[x]["pos"] in ("VM", "VAUX"): return True
        stack.extend(k["idx"] for k in kids.get(x, []))
    return False
cv = 0
for sid, toks in trees.items():
    l, p = detect_main_verb(toks)
    if l == "SVO": cv += contains_verb(toks, p[1])
E["svo_main_verb_rule"] = {"references": svo["references"], "pos_of_the_k2_word": dict(pos_k2.most_common(8)),
                           "most_frequent_k2_words": dict(words_k2.most_common(10)), "k2_subtree_contains_a_verb": cv,
                           "median_k2_subtree_size": float(np.median(size_k2)), "mean_k2_subtree_size": float(np.mean(size_k2))}
print(json.dumps(E["svo_main_verb_rule"], ensure_ascii=False, indent=1))

# ------------------------------------------------------------------ case markers under the two tokenisers
from tokenizers import ByteLevelBPETokenizer, Tokenizer
gt = ByteLevelBPETokenizer(os.path.join(TOKDIR, "vocab.json"), os.path.join(TOKDIR, "merges.txt"))
mt = Tokenizer.from_file(P("MURIL", "muril_chk", "tokenizer.json"))
MARK = ["ने", "को", "से", "में", "पर", "का", "के", "की", "तक", "लिए", "द्वारा"]
tk = {}
for w in MARK:
    ge = gt.encode(" " + w); me = mt.encode(w, add_special_tokens=False)
    tk[w] = {"gpt_subwords": len(ge.ids), "gpt_pieces": [gt.decode([i]) for i in ge.ids], "muril_subwords": len(me.ids), "muril_pieces": me.tokens}
E["case_marker_tokenisation"] = tk
core9 = MARK[:9]
E["case_marker_tokenisation_summary"] = {
    "core_markers": core9, "gpt_single_subword": [w for w in core9 if tk[w]["gpt_subwords"] == 1],
    "gpt_split": [w for w in core9 if tk[w]["gpt_subwords"] > 1], "muril_single_subword": [w for w in core9 if tk[w]["muril_subwords"] == 1],
    "gpt_mean_subwords_core": float(np.mean([tk[w]["gpt_subwords"] for w in core9])), "muril_mean_subwords_core": float(np.mean([tk[w]["muril_subwords"] for w in core9]))}
print(json.dumps(E["case_marker_tokenisation"], ensure_ascii=False))
print(json.dumps(E["case_marker_tokenisation_summary"], ensure_ascii=False))
with open(os.path.join(HERE, "ch5_profile.json"), "w", encoding="utf-8") as fh:
    json.dump(E, fh, ensure_ascii=False, indent=1)
print("DONE")
