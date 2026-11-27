"""Chapter 6 evidence (read-only on the research files).

1. Recompute total and mean dependency length of every reference and variant
   from the retained trees and compare with the retained cache.
2. Count, pair by pair, how many dependency arcs the projected variant tree has
   relative to its reference.
3. Re-fit the saved locality ablations (whole corpus, strict set, expanded set)
   with the cached features and compare with the saved tables.
4. CORRECTED PROJECTION (new analysis).  A variant consists of the reference's
   words in another order, so its tree can be obtained by moving each reference
   word, with its head and relation, to its position in the variant.  Dependency
   lengths are recomputed on those trees and the ablations are repeated on the
   rows for which the corrected trees are available, with the cached features
   on the same rows for comparison.
5. Word-order labels of the variants of OSV references under the corrected
   trees: do the held-out sets change?

Usage:  python ch6_verify.py <project_root>
Writes: ch6_evidence.json, ch6_dep_corrected.csv
"""
import sys, io, json, os, collections
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
import sklearn

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
ROOT = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
P = lambda *p: os.path.join(ROOT, *p)
NC = P("Qualitative Analysis", "Non-Canonical Order Classification")
DL = P("Qualitative Analysis", "Dependency_Locality")
E = {"sklearn_version": sklearn.__version__}
NINE = ["Total Surprisal (Sum)", "Max Surprisal (Max)", "Std Dev", "Mean Surprisal", "Mean_Q1", "Max_2", "Max_3", "Max_Adj_Sum", "Max_Norm_Score"]
PUNCT_POS = {"SYM", "PUNC"}; PUNCT_REL = {"rsym"}
EXAMPLE = "1070714041_1__5"

def save():
    with open(os.path.join(HERE, "ch6_evidence.json"), "w", encoding="utf-8") as fh:
        json.dump(E, fh, ensure_ascii=False, indent=1)

# ------------------------------------------------------------------ trees
def read_conllu(path, ten_col):
    sents = {}; cur = None
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            if "# sent_id" in line and "=" in line:
                cur = line.split("=", 1)[1].strip(); sents[cur] = []; continue
            if cur is None or not line.strip() or line.startswith("#"): continue
            p = line.split("\t")
            if len(p) < 5: continue
            try: idx = int(p[0].strip())
            except ValueError: continue
            if len(p) >= 8: pos, hs, rel = p[3].strip(), p[6].strip(), p[7].strip()
            else: pos, hs, rel = p[2].strip(), p[3].strip(), p[4].strip()
            sents[cur].append((idx, p[1].strip(), pos, int(hs) if hs.lstrip("-").isdigit() else 0, rel))
    return sents

def dep_stats(tokens):
    tot = 0; n = 0
    for idx, w, pos, head, rel in tokens:
        if pos in PUNCT_POS or rel in PUNCT_REL or head <= 0: continue
        tot += abs(idx - head); n += 1
    return tot, n

print("1. dependency lengths from the retained trees")
ref_trees = read_conllu(os.path.join(NC, "reference_trees.conllu"), True)
var_trees = read_conllu(os.path.join(NC, "variant_trees.conllu"), False)
cache = pd.read_csv(os.path.join(DL, "dep_lengths.csv"), encoding="utf-8-sig").set_index("sent_id")
mine = {}
for sid, toks in list(ref_trees.items()) + list(var_trees.items()):
    t, n = dep_stats(toks)
    if n > 0 and sid not in mine: mine[sid] = (t, t / n, n)
c_tot = cache["dep_total"].to_dict(); c_mean = cache["dep_mean"].to_dict(); c_n = cache["n_arcs"].to_dict()
same = sum(1 for s, (t, m, n) in mine.items() if s in c_tot and c_tot[s] == t and c_n[s] == n and abs(c_mean[s] - m) < 1e-12)
E["cache_check"] = {"reference_trees": len(ref_trees), "variant_trees": len(var_trees), "sentences_with_arcs_recomputed": len(mine),
                    "cache_rows": int(len(cache)), "identical_to_cache": same, "in_cache_not_recomputed": int(len(set(cache.index) - set(mine))),
                    "recomputed_not_in_cache": int(len(set(mine) - set(cache.index)))}
print(json.dumps(E["cache_check"])); save()

# ------------------------------------------------------------------ frames, labels
print("loading matrices and labels")
jg = pd.read_csv(P("GPT2", "Post_Processing", "joachims_transformed.csv"), encoding="utf-8-sig")
jm = pd.read_csv(P("MURIL", "Post_Processing", "Feature_Analysis", "Muril_joachims_transformed.csv"), encoding="utf-8-sig")
with open(os.path.join(NC, "word_orders.json"), encoding="utf-8") as fh: wo = json.load(fh)
with open(os.path.join(DL, "expanded_word_orders.json"), encoding="utf-8") as fh: wx = json.load(fh)
with open(os.path.join(HERE, "ch3_evidence_d.json"), encoding="utf-8") as fh:
    BAD_GROUPS = set(b.rsplit(".", 1)[0] for b in json.load(fh)["mismatched_ids"])     # six groups whose variant identifiers differ between the models
def ref_key(v):
    v = str(v).strip(); prefix, rhs = v.split("__", 1)
    return f"{prefix}__{rhs.split('.', 1)[0]}.0"

# ------------------------------------------------------------------ 2. arcs lost by the projection
print("2. arcs per pair in the retained trees")
pairs = jm.loc[jm["Label"] == 1, ["Group_ID", "Ref_ID", "Var_ID"]].copy()
pairs["rk"] = pairs["Ref_ID"].map(ref_key); pairs["vk"] = pairs["Var_ID"].astype(str).str.strip()
for col, src in (("n", c_n), ("tot", c_tot), ("mean", c_mean)):
    pairs["r_" + col] = pairs["rk"].map(src); pairs["v_" + col] = pairs["vk"].map(src)
pairs["strict"] = (pairs["rk"].map(wo["references"]) == "OSV") & (pairs["vk"].map(wo["variants"]) == "SOV")
pairs["expanded"] = (pairs["rk"].map(wx["references"]) == "OSV") & (pairs["vk"].map(wx["variants"]) == "SOV")
def arc_summary(d):
    d = d.dropna(subset=["r_n", "v_n"])
    diff = d["v_n"] - d["r_n"]
    return {"pairs_with_both_trees": int(len(d)), "variant_has_fewer_arcs": int((diff < 0).sum()), "same_number": int((diff == 0).sum()),
            "variant_has_more_arcs": int((diff > 0).sum()), "share_fewer": float((diff < 0).mean()),
            "mean_arcs_reference": float(d["r_n"].mean()), "mean_arcs_variant": float(d["v_n"].mean()),
            "largest_loss": int(-diff.min()), "share_of_reference_arcs_lost": float(1 - d["v_n"].sum() / d["r_n"].sum()),
            "reference_lower_mean": int((d["r_mean"] < d["v_mean"]).sum()), "reference_lower_total": int((d["r_tot"] < d["v_tot"]).sum()),
            "reference_higher_total": int((d["r_tot"] > d["v_tot"]).sum()), "equal_total": int((d["r_tot"] == d["v_tot"]).sum())}
E["arcs_retained_trees"] = {"all_pairs": arc_summary(pairs), "strict": arc_summary(pairs[pairs["strict"]]), "expanded": arc_summary(pairs[pairs["expanded"]]),
                            "pairs_total": int(len(pairs)), "pairs_without_a_variant_tree": int(pairs["v_n"].isna().sum())}
print(json.dumps(E["arcs_retained_trees"], indent=1)); save()

# ------------------------------------------------------------------ 4a. corrected projection
print("4a. corrected projection")
txt = pd.read_csv(os.path.join(NC, "Muril_surprisal_analysis.csv"), encoding="utf-8-sig", usecols=["Sentence ID", "Text"])
text_of = dict(zip(txt["Sentence ID"], txt["Text"])); del txt

def map_tokens(ref_words, var_words):
    """Position in the variant (0-based) of every reference token, or None if the words differ.
    Words that occur once are placed directly; repeated words are placed so as to continue a
    block of neighbouring reference words, and otherwise in order of occurrence."""
    n = len(ref_words)
    if n != len(var_words): return None, False
    cand = collections.defaultdict(list)
    for i, w in enumerate(ref_words): cand[w].append(i)
    assign = [-1] * n; used = [False] * n; ambiguous = False
    for j, w in enumerate(var_words):
        c = cand.get(w)
        if not c: return None, False
        if len(c) == 1:
            if used[c[0]]: return None, False
            assign[j] = c[0]; used[c[0]] = True
        else: ambiguous = True
    if ambiguous:
        changed = True
        while changed:
            changed = False
            for j in range(n):
                if assign[j] >= 0: continue
                if j > 0 and assign[j - 1] >= 0:
                    r = assign[j - 1] + 1
                    if r < n and not used[r] and ref_words[r] == var_words[j]:
                        assign[j] = r; used[r] = True; changed = True; continue
                if j < n - 1 and assign[j + 1] >= 0:
                    r = assign[j + 1] - 1
                    if r >= 0 and not used[r] and ref_words[r] == var_words[j]:
                        assign[j] = r; used[r] = True; changed = True
        for j in range(n):
            if assign[j] < 0:
                for r in cand[var_words[j]]:
                    if not used[r]:
                        assign[j] = r; used[r] = True; break
                if assign[j] < 0: return None, True
    vp = [0] * n
    for j, r in enumerate(assign): vp[r] = j
    return vp, ambiguous

SUBJ = {"k1", "k1s", "k1u", "pk1"}; OBJ = {"k2", "k2p", "k2s", "k2u"}; GROUP_INTERNAL = {"compound", "ccof", "aux", "pof", "vmod"}
def detect_main_verb(tokens):
    verbs = [t for t in tokens if t["deprel"] in ("main", "root") and t["pos"] == "VM"] or [t for t in tokens if t["pos"] == "VM"]
    for verb in verbs:
        s = o = None
        for t in tokens:
            if t["head"] == verb["idx"]:
                if t["deprel"] == "k1": s = t["idx"]
                elif t["deprel"] == "k2": o = t["idx"]
        if s is not None and o is not None:
            return "".join(x[0] for x in sorted([("S", s), ("O", o), ("V", verb["idx"])], key=lambda z: z[1]))
    return "UNKNOWN"
def detect_expanded(tokens):
    idx = {t["idx"]: t for t in tokens}; groups = []
    for v in tokens:
        if v["pos"] != "VM": continue
        group = {v["idx"]}; cur = v
        while True:
            h = idx.get(cur["head"])
            if h is None or h["pos"] != "VAUX" or cur["deprel"] not in GROUP_INTERNAL: break
            group.add(h["idx"]); cur = h
        changed = True
        while changed:
            changed = False
            for t in tokens:
                if t["pos"] == "VAUX" and t["head"] in group and t["idx"] not in group:
                    group.add(t["idx"]); changed = True
        groups.append((v, group))
    if not groups: return "UNKNOWN"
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
            return "".join(x[0] for x in sorted([("S", s), ("O", o), ("V", v["idx"])], key=lambda z: z[1]))
    return "UNKNOWN"

by_group = collections.defaultdict(list)
for sid in text_of:
    g, k = sid.rsplit(".", 1)
    if k != "0": by_group[g].append(sid)
cor = {}; st = collections.Counter(); new_mv = {}; new_vg = {}; ex_info = {}
for g, vids in by_group.items():
    rid = g + ".0"; toks = ref_trees.get(rid); st["groups"] += 1
    if toks is None: st["groups_without_reference_tree"] += 1; continue
    if [t[0] for t in toks] != list(range(1, len(toks) + 1)): st["groups_with_noncontiguous_token_ids"] += 1; continue
    ref_words = [t[1] for t in toks]
    if ref_words != str(text_of[rid]).split(): st["groups_where_tree_words_differ_from_text"] += 1; continue
    st["groups_usable"] += 1
    arcs = [(i, t[3] - 1) for i, t in enumerate(toks) if not (t[2] in PUNCT_POS or t[4] in PUNCT_REL or t[3] <= 0)]
    if not arcs: st["groups_without_arcs"] += 1; continue
    rt = sum(abs(i - h) for i, h in arcs); cor[rid] = (rt, rt / len(arcs), len(arcs), False)
    need_labels = wo["references"].get(rid) == "OSV" or wx["references"].get(rid) == "OSV"
    for vid in vids:
        st["variants_in_usable_groups"] += 1
        vp, amb = map_tokens(ref_words, str(text_of[vid]).split())
        if vp is None: st["variants_not_a_permutation"] += 1; continue
        if amb: st["variants_with_a_repeated_word"] += 1
        vt = sum(abs(vp[i] - vp[h]) for i, h in arcs)
        cor[vid] = (vt, vt / len(arcs), len(arcs), amb)
        if need_labels:
            vt_toks = sorted(({"idx": vp[i] + 1, "word": t[1], "pos": t[2], "head": (vp[t[3] - 1] + 1) if t[3] > 0 else 0, "deprel": t[4]} for i, t in enumerate(toks)), key=lambda r: r["idx"])
            new_mv[vid] = detect_main_verb(vt_toks); new_vg[vid] = detect_expanded(vt_toks)
        if g == EXAMPLE:
            ex_info[vid] = {"corrected_total": vt, "corrected_arcs": len(arcs), "cached_total": c_tot.get(vid), "cached_arcs": c_n.get(vid)}
    if g == EXAMPLE:
        ex_info[rid] = {"corrected_total": rt, "corrected_arcs": len(arcs), "cached_total": c_tot.get(rid), "cached_arcs": c_n.get(rid)}
ref_same = sum(1 for s, v in cor.items() if s.endswith(".0") and s in c_tot and c_tot[s] == v[0] and c_n[s] == v[2])
E["corrected_projection"] = dict(st)
E["corrected_projection"].update({"sentences_with_corrected_lengths": len(cor), "references_identical_to_cache": ref_same,
                                  "references_with_corrected_lengths": sum(1 for s in cor if s.endswith(".0")),
                                  "variants_with_corrected_lengths": sum(1 for s in cor if not s.endswith(".0")),
                                  "variants_without_repeated_word": sum(1 for s, v in cor.items() if not s.endswith(".0") and not v[3]),
                                  "example": ex_info})
print(json.dumps({k: v for k, v in E["corrected_projection"].items() if k != "example"}, indent=1)); print(json.dumps(ex_info)); save()
pd.DataFrame([(s, v[0], v[1], v[2], v[3]) for s, v in cor.items()], columns=["sent_id", "dep_total", "dep_mean", "n_arcs", "repeated_word"]).to_csv(os.path.join(HERE, "ch6_dep_corrected.csv"), index=False)

# word-order labels under the corrected trees (variants of OSV references only)
lab = {}
for rule, src, new in (("main_verb", wo, new_mv), ("verb_group", wx, new_vg)):
    refs = [r for r, l in src["references"].items() if l == "OSV"]
    old_pairs = set(); new_pairs = set(); compared = changed = 0; trans = collections.Counter()
    for vid, nl in new.items():
        rid = vid.rsplit(".", 1)[0] + ".0"
        if src["references"].get(rid) != "OSV": continue
        ol = src["variants"].get(vid)
        if ol is None: continue
        compared += 1
        if ol != nl: changed += 1; trans[f"{ol}->{nl}"] += 1
        if ol == "SOV": old_pairs.add(vid)
        if nl == "SOV": new_pairs.add(vid)
    lab[rule] = {"OSV_references": len(refs), "variants_compared": compared, "labels_changed": changed, "changes": dict(trans.most_common(8)),
                 "OSV_to_SOV_pairs_cached_labels": len(old_pairs), "OSV_to_SOV_pairs_corrected_labels": len(new_pairs), "in_both": len(old_pairs & new_pairs),
                 "groups_cached": len(set(v.rsplit(".", 1)[0] for v in old_pairs)), "groups_corrected": len(set(v.rsplit(".", 1)[0] for v in new_pairs))}
E["labels_under_corrected_trees"] = lab
print(json.dumps(lab, indent=1)); save()
del ref_trees, var_trees, text_of

# ------------------------------------------------------------------ classification helpers
CONFIGS = {"Nine surprisal features": NINE, "+ total": NINE + ["DT"], "+ mean": NINE + ["DM"], "+ mean and total": NINE + ["DT", "DM"], "Dependency length only": ["DT", "DM"]}
cor_tot = {s: v[0] for s, v in cor.items()}; cor_mean = {s: v[1] for s, v in cor.items()}; cor_amb = {s: v[3] for s, v in cor.items()}
def frame(j):
    d = j.copy(); rk = d["Ref_ID"].map(ref_key); vk = d["Var_ID"].astype(str).str.strip()
    sign = np.where(d["Label"] == 1, 1.0, -1.0)
    d["DT_cache"] = sign * (rk.map(c_tot) - vk.map(c_tot)); d["DM_cache"] = sign * (rk.map(c_mean) - vk.map(c_mean))
    d["DT_cor"] = sign * (rk.map(cor_tot) - vk.map(cor_tot)); d["DM_cor"] = sign * (rk.map(cor_mean) - vk.map(cor_mean))
    d["strict"] = ((rk.map(wo["references"]) == "OSV") & (vk.map(wo["variants"]) == "SOV")).to_numpy()
    d["expanded"] = ((rk.map(wx["references"]) == "OSV") & (vk.map(wx["variants"]) == "SOV")).to_numpy()
    d["unique"] = (vk.map(cor_amb) == False).to_numpy()
    d["bad_group"] = d["Group_ID"].isin(BAD_GROUPS).to_numpy()
    return d
FR = {"GPT-2": frame(jg), "MuRIL": frame(jm)}
del jg, jm

def cols(d, feats, version):
    return d[[f if f in NINE else f + "_" + version for f in feats]].to_numpy(dtype=float)
def cv(d, feats, version):
    X = cols(d, feats, version); y = d["Label"].to_numpy(); g = d["Group_ID"].to_numpy()
    f1s = []; accs = []; pred = np.empty(len(y), dtype=np.int8)
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        sc = StandardScaler().fit(X[tr]); lr = LogisticRegression(max_iter=2000).fit(sc.transform(X[tr]), y[tr])
        pred[te] = lr.predict(sc.transform(X[te])); f1s.append(f1_score(y[te], pred[te])); accs.append(float((pred[te] == y[te]).mean()))
    return float(np.mean(f1s)), float(np.mean(accs)), pred
def heldout(d, setname, feats, version):
    X = cols(d, feats, version); y = d["Label"].to_numpy(); m = d[setname].to_numpy()
    tg = d.loc[m, "Group_ID"].unique(); tr = ~d["Group_ID"].isin(tg).to_numpy()
    sc = StandardScaler().fit(X[tr]); lr = LogisticRegression(max_iter=2000).fit(sc.transform(X[tr]), y[tr])
    pred = lr.predict(sc.transform(X[m]))
    coef = dict(zip(feats, lr.coef_[0].tolist()))
    return float(f1_score(y[m], pred)), float((pred == y[m]).mean()), pred, coef, int(m.sum()), int(len(tg))

# ------------------------------------------------------------------ 3. saved ablations, cached features
print("3. saved ablations with the cached features")
R = {"whole": {}, "strict": {}, "expanded": {}}
sv_o = pd.read_csv(os.path.join(DL, "dep_locality_overall_results.csv"), encoding="utf-8-sig")
sv_s = pd.read_csv(os.path.join(DL, "dep_locality_results.csv"), encoding="utf-8-sig"); sv_x = pd.read_csv(os.path.join(DL, "dep_locality_expanded_results.csv"), encoding="utf-8-sig")
SAVN = {"Nine surprisal features": "All-9 (baseline", "+ total": "All-9 + Dep_Total", "+ mean": "All-9 + Dep_Mean", "+ mean and total": "All-9 + Dep_Total + Dep_Mean", "Dependency length only": "Dep only"}
def saved_val(df, model, name, col, namecol):
    key = SAVN[name]
    m = df[(df["Model"] == model) & (df[namecol].str.startswith(key))]
    if name in ("+ total", "+ mean"): m = m[m[namecol].str.strip() == key]
    return float(m[col].iloc[0])
for tag, sm in (("GPT-2", "GPT"), ("MuRIL", "MuRIL")):
    d = FR[tag]; dc = d[d["DT_cache"].notna()]
    R["whole"][tag] = {"rows": int(len(dc))}; R["strict"][tag] = {}; R["expanded"][tag] = {}
    for name, feats in CONFIGS.items():
        f1, acc, _ = cv(dc, feats, "cache")
        R["whole"][tag][name] = {"f1": f1, "acc": acc, "saved_f1": saved_val(sv_o, sm, name, "CV_F1", "Configuration")}
        for setname, svdf in (("strict", sv_s), ("expanded", sv_x)):
            f1h, acch, _, coef, rows, groups = heldout(dc, setname, feats, "cache")
            R[setname][tag][name] = {"f1": f1h, "acc": acch, "saved_f1": saved_val(svdf, sm, name, "O_F1", "Experiment"), "rows": rows, "groups": groups,
                                     "dep_coef": {k: v for k, v in coef.items() if k in ("DT", "DM")}}
        print(f"  {tag:6s} {name:26s} whole {f1:.4f} (saved {R['whole'][tag][name]['saved_f1']:.4f})  strict {R['strict'][tag][name]['f1']:.4f} (saved {R['strict'][tag][name]['saved_f1']:.4f})  expanded {R['expanded'][tag][name]['f1']:.4f} (saved {R['expanded'][tag][name]['saved_f1']:.4f})")
E["saved_ablations_refit"] = R; save()

# ------------------------------------------------------------------ 4b. ablations on the common rows: cached vs corrected features
print("4b. ablations on the rows with corrected trees")
rng = np.random.default_rng(42)
def boot_diff(c1, c2, grp, reps=10000):
    codes, inv = np.unique(grp, return_inverse=True); G = len(codes)
    n = np.bincount(inv, minlength=G).astype(float); a = np.bincount(inv, weights=c1.astype(float), minlength=G); b = np.bincount(inv, weights=c2.astype(float), minlength=G)
    out = []
    for _ in range(reps // 500):
        idx = rng.integers(0, G, size=(500, G)); nn = n[idx].sum(1); out.append(a[idx].sum(1) / nn - b[idx].sum(1) / nn)
    dd = np.concatenate(out)
    return [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))]
C = {}; KEEP = {}
for tag in ("GPT-2", "MuRIL"):
    d = FR[tag]; dc = d[d["DT_cache"].notna() & d["DT_cor"].notna() & ~d["bad_group"]].reset_index(drop=True)
    C[tag] = {"rows": int(len(dc)), "pairs": int((dc["Label"] == 1).sum()), "groups": int(dc["Group_ID"].nunique()), "whole": {}, "strict": {}, "expanded": {}}
    KEEP[tag] = {"frame": dc[["Group_ID", "Ref_ID", "Var_ID", "Label", "strict", "expanded", "unique"]].copy(), "pred": {}}
    for version in ("cache", "cor"):
        for name, feats in CONFIGS.items():
            if version == "cor" and name == "Nine surprisal features":
                for s in ("whole", "strict", "expanded"): C[tag][s][name + "|cor"] = C[tag][s][name + "|cache"]
                for s in ("whole", "strict", "expanded"): KEEP[tag]["pred"][(s, name, "cor")] = KEEP[tag]["pred"][(s, name, "cache")]
                continue
            f1, acc, pred = cv(dc, feats, version)
            C[tag]["whole"][name + "|" + version] = {"f1": f1, "acc": acc}; KEEP[tag]["pred"][("whole", name, version)] = pred
            for setname in ("strict", "expanded"):
                f1h, acch, predh, coef, rows, groups = heldout(dc, setname, feats, version)
                C[tag][setname][name + "|" + version] = {"f1": f1h, "acc": acch, "rows": rows, "groups": groups, "coef": coef}
                KEEP[tag]["pred"][(setname, name, version)] = predh
            print(f"  {tag:6s} {version:5s} {name:26s} whole {f1:.4f}  strict {C[tag]['strict'][name + '|' + version]['f1']:.4f}  expanded {C[tag]['expanded'][name + '|' + version]['f1']:.4f}")
E["common_rows_ablation"] = C; save()

# pair-level accuracy, intervals: gain from the dependency features, and the gap between the models
print("pair-level intervals")
def pair_correct(tag, setname, name, version):
    fr = KEEP[tag]["frame"]; pred = KEEP[tag]["pred"][(setname, name, version)]
    sub = fr if setname == "whole" else fr[fr[setname].to_numpy()]
    m1 = (sub["Label"] == 1).to_numpy()
    s = pd.Series((pred[m1] == 1), index=pd.MultiIndex.from_arrays([sub["Ref_ID"].to_numpy()[m1], sub["Var_ID"].to_numpy()[m1]]))
    return s, sub["Group_ID"].to_numpy()[m1]
I = {}
for setname in ("whole", "strict", "expanded"):
    I[setname] = {}
    for version in ("cache", "cor"):
        for name in CONFIGS:
            row = {}
            for tag in ("GPT-2", "MuRIL"):
                s, grp = pair_correct(tag, setname, name, version); row[tag] = float(s.mean()); row["pairs_" + tag] = int(len(s))
                if name != "Nine surprisal features":
                    b, _ = pair_correct(tag, setname, "Nine surprisal features", version)
                    row["gain_" + tag] = float(s.mean() - b.mean()); row["gain_ci_" + tag] = boot_diff(s.to_numpy(), b.reindex(s.index).to_numpy(), grp)
            sg_, gg = pair_correct("GPT-2", setname, name, version); sm_, gm = pair_correct("MuRIL", setname, name, version)
            common = sg_.index.intersection(sm_.index)
            gmap = pd.Series(gg, index=sg_.index).reindex(common).to_numpy()
            row["pairs_common"] = int(len(common)); row["gap_muril_minus_gpt"] = float(sm_.reindex(common).mean() - sg_.reindex(common).mean())
            row["gap_ci"] = boot_diff(sm_.reindex(common).to_numpy(), sg_.reindex(common).to_numpy(), gmap)
            I[setname][name + "|" + version] = row
            print(f"  {setname:8s} {version:5s} {name:26s} GPT-2 {row['GPT-2']:.4f} MuRIL {row['MuRIL']:.4f} gap {row['gap_muril_minus_gpt']:+.4f} {['%+.4f' % x for x in row['gap_ci']]}" + (f"  gain G {row['gain_GPT-2']:+.4f} M {row['gain_MuRIL']:+.4f}" if "gain_GPT-2" in row else ""))
E["pair_level"] = I; save()

# direction of the dependency-length difference within pairs, cached vs corrected
print("direction within pairs")
dm = FR["MuRIL"]; dm = dm[(dm["Label"] == 1) & dm["DT_cache"].notna() & dm["DT_cor"].notna() & ~dm["bad_group"]]
Dn = {}
for setname, sub in (("whole", dm), ("strict", dm[dm["strict"]]), ("expanded", dm[dm["expanded"]])):
    Dn[setname] = {"pairs": int(len(sub))}
    for version in ("cache", "cor"):
        t = sub["DT_" + version].to_numpy(); m = sub["DM_" + version].to_numpy()
        Dn[setname][version] = {"reference_lower_total": float((t < 0).mean()), "equal_total": float((t == 0).mean()), "reference_higher_total": float((t > 0).mean()),
                                "reference_lower_mean": float((m < 0).mean()), "mean_total_difference_ref_minus_var": float(t.mean()), "median_total_difference": float(np.median(t))}
    Dn[setname]["pairs_without_repeated_word"] = int(sub["unique"].sum())
    u = sub[sub["unique"]]
    if len(u): Dn[setname]["cor_reference_lower_total_unique_mapping_only"] = float((u["DT_cor"] < 0).mean())
E["direction_within_pairs"] = Dn
print(json.dumps(Dn, indent=1)); save()

# robustness: held-out sets restricted to pairs whose mapping is unique (no repeated word)
print("robustness: unique mappings only")
U = {}
for setname in ("strict", "expanded"):
    U[setname] = {}
    for name in ("Nine surprisal features", "+ mean and total", "Dependency length only"):
        row = {}
        for tag in ("GPT-2", "MuRIL"):
            fr = KEEP[tag]["frame"]; sub = fr[fr[setname].to_numpy()]; pred = KEEP[tag]["pred"][(setname, name, "cor")]
            m = ((sub["Label"] == 1) & sub["unique"]).to_numpy()
            row[tag] = float((pred[m] == 1).mean()); row["pairs"] = int(m.sum())
        U[setname][name] = row
E["unique_mapping_only"] = U
print(json.dumps(U, indent=1)); save()
print("DONE")
