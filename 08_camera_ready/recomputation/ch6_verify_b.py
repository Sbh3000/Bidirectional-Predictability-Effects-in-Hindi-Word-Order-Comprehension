"""Chapter 6 evidence, part B (read-only on the research files).

The held-out sets of Chapter 5 are defined by word-order labels read from the
projected variant trees.  ch6_verify.py found that some of those labels change
when the variant trees are rebuilt with every arc preserved.  This script
  - recomputes and saves the labels of all variants of OSV references under the
    corrected trees (both rules), and
  - repeats the Chapter 5 comparison (logistic regression, nine surprisal
    features, groups held out) on the sets defined by the corrected labels.

Usage:  python ch6_verify_b.py <project_root>
Writes: ch6_evidence_b.json, ch6_corrected_labels.csv
"""
import sys, io, json, os, collections
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
ROOT = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
P = lambda *p: os.path.join(ROOT, *p)
NC = P("Qualitative Analysis", "Non-Canonical Order Classification")
DL = P("Qualitative Analysis", "Dependency_Locality")
NINE = ["Total Surprisal (Sum)", "Max Surprisal (Max)", "Std Dev", "Mean Surprisal", "Mean_Q1", "Max_2", "Max_3", "Max_Adj_Sum", "Max_Norm_Score"]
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
def map_tokens(ref_words, var_words):          # identical to ch6_verify.py
    n = len(ref_words)
    if n != len(var_words): return None
    cand = collections.defaultdict(list)
    for i, w in enumerate(ref_words): cand[w].append(i)
    assign = [-1] * n; used = [False] * n; amb = False
    for j, w in enumerate(var_words):
        c = cand.get(w)
        if not c: return None
        if len(c) == 1:
            if used[c[0]]: return None
            assign[j] = c[0]; used[c[0]] = True
        else: amb = True
    if amb:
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
                if assign[j] < 0: return None
    vp = [0] * n
    for j, r in enumerate(assign): vp[r] = j
    return vp

with open(os.path.join(NC, "word_orders.json"), encoding="utf-8") as fh: wo = json.load(fh)
with open(os.path.join(DL, "expanded_word_orders.json"), encoding="utf-8") as fh: wx = json.load(fh)
osv_refs = {r for r, l in wo["references"].items() if l == "OSV"} | {r for r, l in wx["references"].items() if l == "OSV"}
print("OSV references under either rule:", len(osv_refs))
trees = {}; cur = None
with open(os.path.join(NC, "reference_trees.conllu"), encoding="utf-8") as fh:
    for raw in fh:
        line = raw.rstrip("\n")
        if "# sent_id" in line and "=" in line:
            cur = line.split("=", 1)[1].strip(); cur = cur if cur in osv_refs else None
            if cur: trees[cur] = []
            continue
        if cur is None or not line.strip() or line.startswith("#"): continue
        p = line.split("\t")
        if len(p) >= 8 and p[0].strip().isdigit():
            trees[cur].append((int(p[0]), p[1].strip(), p[3].strip(), int(p[6]) if p[6].lstrip("-").isdigit() else 0, p[7].strip()))
txt = pd.read_csv(os.path.join(NC, "Muril_surprisal_analysis.csv"), encoding="utf-8-sig", usecols=["Sentence ID", "Text"])
txt["g"] = txt["Sentence ID"].str.rsplit(".", n=1).str[0]
txt = txt[(txt["g"] + ".0").isin(osv_refs)]
text_of = dict(zip(txt["Sentence ID"], txt["Text"]))
rows = []; st = collections.Counter()
for rid in sorted(osv_refs):
    toks = trees.get(rid)
    if toks is None or [t[0] for t in toks] != list(range(1, len(toks) + 1)) or [t[1] for t in toks] != str(text_of.get(rid, "")).split():
        st["references_not_usable"] += 1; continue
    st["references_usable"] += 1
    g = rid[:-2]; ref_words = [t[1] for t in toks]
    for vid, vt in text_of.items():
        pass
    for vid in [s for s in text_of if s.startswith(g + ".") and s != rid]:
        vp = map_tokens(ref_words, str(text_of[vid]).split())
        if vp is None: st["variants_not_mapped"] += 1; continue
        vt = sorted(({"idx": vp[i] + 1, "word": t[1], "pos": t[2], "head": (vp[t[3] - 1] + 1) if t[3] > 0 else 0, "deprel": t[4]} for i, t in enumerate(toks)), key=lambda r: r["idx"])
        rows.append({"Var_ID": vid, "Ref_key": rid, "ref_mv": wo["references"].get(rid), "ref_vg": wx["references"].get(rid),
                     "cached_mv": wo["variants"].get(vid), "cached_vg": wx["variants"].get(vid),
                     "corrected_mv": detect_main_verb(vt), "corrected_vg": detect_expanded(vt)})
L = pd.DataFrame(rows)
L.to_csv(os.path.join(HERE, "ch6_corrected_labels.csv"), index=False)
E = {"labels": dict(st)}
for rule in ("mv", "vg"):
    d = L[L["ref_" + rule] == "OSV"]
    E["labels"][rule] = {"variants": int(len(d)), "label_changed": int((d["cached_" + rule] != d["corrected_" + rule]).sum()),
                         "cached_SOV": int((d["cached_" + rule] == "SOV").sum()), "corrected_SOV": int((d["corrected_" + rule] == "SOV").sum()),
                         "both_SOV": int(((d["cached_" + rule] == "SOV") & (d["corrected_" + rule] == "SOV")).sum()),
                         "cached_SOV_corrected_OSV": int(((d["cached_" + rule] == "SOV") & (d["corrected_" + rule] == "OSV")).sum()),
                         "cached_other_corrected_SOV": int(((d["cached_" + rule] != "SOV") & (d["corrected_" + rule] == "SOV")).sum()),
                         "cached_UNKNOWN": int((d["cached_" + rule] == "UNKNOWN").sum()), "corrected_UNKNOWN": int((d["corrected_" + rule] == "UNKNOWN").sum()),
                         "corrected_label_counts": dict(collections.Counter(d["corrected_" + rule]).most_common()), "cached_label_counts": dict(collections.Counter(d["cached_" + rule].fillna("NO TREE")).most_common())}
print(json.dumps(E["labels"], indent=1))

# ---------------- held-out comparison on the sets defined by corrected labels
jg = pd.read_csv(P("GPT2", "Post_Processing", "joachims_transformed.csv"), encoding="utf-8-sig")
jm = pd.read_csv(P("MURIL", "Post_Processing", "Feature_Analysis", "Muril_joachims_transformed.csv"), encoding="utf-8-sig")
rng = np.random.default_rng(42)
def evaluate(test_ids, feats):
    out = {}; corr = {}
    for tag, j in (("GPT-2", jg), ("MuRIL", jm)):
        m = j["Var_ID"].isin(test_ids).to_numpy(); tg = j.loc[m, "Group_ID"].unique(); tr = ~j["Group_ID"].isin(tg).to_numpy()
        X = j[feats].to_numpy(dtype=float); y = j["Label"].to_numpy()
        sc = StandardScaler().fit(X[tr]); lr = LogisticRegression(max_iter=2000).fit(sc.transform(X[tr]), y[tr])
        pred = lr.predict(sc.transform(X[m])); sub = j[m]
        one = (sub["Label"] == 1).to_numpy()
        corr[tag] = pd.Series(pred[one] == 1, index=sub["Var_ID"].to_numpy()[one]); grp = pd.Series(sub["Group_ID"].to_numpy()[one], index=sub["Var_ID"].to_numpy()[one])
        out[tag] = float(corr[tag].mean()); out["pairs_" + tag] = int(one.sum()); out["groups_" + tag] = int(len(tg))
    common = corr["GPT-2"].index.intersection(corr["MuRIL"].index)
    a = corr["MuRIL"].reindex(common).to_numpy(); b = corr["GPT-2"].reindex(common).to_numpy(); g = grp.reindex(common).to_numpy()
    codes, inv = np.unique(g, return_inverse=True); G = len(codes); n = np.bincount(inv, minlength=G).astype(float)
    xa = np.bincount(inv, weights=a.astype(float), minlength=G); xb = np.bincount(inv, weights=b.astype(float), minlength=G)
    idx = rng.integers(0, G, size=(10000, G)); nn = n[idx].sum(1); dd = xa[idx].sum(1) / nn - xb[idx].sum(1) / nn
    out.update({"pairs": int(len(common)), "groups": int(G), "gap_muril_minus_gpt": float(a.mean() - b.mean()), "gap_ci95": [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))],
                "muril_only": int((a & ~b).sum()), "gpt_only": int((~a & b).sum())})
    return out
S = {}
for rule, name in (("mv", "strict"), ("vg", "expanded")):
    d = L[L["ref_" + rule] == "OSV"]
    sets = {"cached labels (usable groups)": set(d.loc[d["cached_" + rule] == "SOV", "Var_ID"]),
            "corrected labels": set(d.loc[d["corrected_" + rule] == "SOV", "Var_ID"]),
            "both": set(d.loc[(d["cached_" + rule] == "SOV") & (d["corrected_" + rule] == "SOV"), "Var_ID"]),
            "cached SOV, corrected OSV": set(d.loc[(d["cached_" + rule] == "SOV") & (d["corrected_" + rule] == "OSV"), "Var_ID"])}
    S[name] = {}
    for sname, ids in sets.items():
        if len(ids) < 20: S[name][sname] = {"pairs": len(ids)}; continue
        S[name][sname] = {"all_nine": evaluate(ids, NINE), "total_only": evaluate(ids, ["Total Surprisal (Sum)"])}
        r = S[name][sname]["all_nine"]
        print(f"{name:8s} {sname:30s} pairs {r['pairs']:5d} groups {r['groups']:4d}  GPT-2 {r['GPT-2']:.4f}  MuRIL {r['MuRIL']:.4f}  gap {r['gap_muril_minus_gpt']:+.4f} [{r['gap_ci95'][0]:+.4f}, {r['gap_ci95'][1]:+.4f}]")
E["heldout_on_corrected_sets"] = S
json.dump(E, open(os.path.join(HERE, "ch6_evidence_b.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("DONE")
