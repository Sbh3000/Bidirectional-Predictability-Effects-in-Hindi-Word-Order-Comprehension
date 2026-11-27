"""Chapter 3 evidence, part D (read-only).

Do the GPT-2 and MuRIL score files describe the same sentence under the same
variant identifier?  GPT-2 stores one entry per word form, so the comparison is
between the GPT-2 key sequence and the first-occurrence word-form sequence of
the MuRIL sentence with the same identifier.  Also reports how many mismatched
identifiers fall in the held-out object-fronting sets.

Usage: python ch3_verify_d.py <project_root>
"""
import sys, io, json, os, collections
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
ROOT = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
P = lambda *p: os.path.join(ROOT, *p)

def first_occ(words):
    seen = set(); out = []
    for w in words:
        if w not in seen:
            seen.add(w); out.append(w)
    return out

with open(P("GPT2", "Post_Processing", "GPT2_without_duplicates_surprisal.json"), encoding="utf-8") as fh:
    gpt = json.load(fh)
keys = {gid: ([list(g["reference"].keys())] + [list(v.keys()) for v in g["variants"]]) for gid, g in gpt.items()}
del gpt
c = collections.Counter(); bad = []
with open(P("MURIL", "Post_Processing", "MURIL", "Muril_Clean_Surprisal.json"), encoding="utf-8") as fh:
    for line in fh:
        if not line.strip():
            continue
        for gid, g in json.loads(line).items():
            if gid not in keys:
                continue
            c["shared_groups"] += 1
            gk = keys[gid]
            if gk[0] == first_occ(g["reference"]["text"].split()): c["references_same"] += 1
            else: c["references_different"] += 1
            for i, v in enumerate(g["variants"], 1):
                if i >= len(gk):
                    c["muril_variant_ids_absent_from_gpt"] += 1; continue
                c["shared_variant_ids"] += 1
                if gk[i] == first_occ(v["text"].split()): c["variants_same"] += 1
                else:
                    c["variants_different"] += 1; bad.append(f"{gid}.{i}")
            if len(gk) - 1 > len(g["variants"]):
                c["gpt_variant_ids_absent_from_muril"] += len(gk) - 1 - len(g["variants"])
out = dict(c); out["groups_containing_a_mismatch"] = len(set(b.rsplit(".", 1)[0] for b in bad))
with open(P("Qualitative Analysis", "Non-Canonical Order Classification", "word_orders.json"), encoding="utf-8") as fh:
    wo = json.load(fh)
with open(P("Qualitative Analysis", "Dependency_Locality", "expanded_word_orders.json"), encoding="utf-8") as fh:
    wx = json.load(fh)
def in_set(src, vid):
    return src["references"].get(vid.rsplit(".", 1)[0] + ".0") == "OSV" and src["variants"].get(vid) == "SOV"
out["mismatched_ids_in_strict_set"] = sum(in_set(wo, b) for b in bad)
out["mismatched_ids_in_expanded_set"] = sum(in_set(wx, b) for b in bad)
out["mismatched_ids"] = bad
with open(os.path.join(HERE, "ch3_evidence_d.json"), "w", encoding="utf-8") as fh:
    json.dump(out, fh, ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "mismatched_ids"}, indent=1))
print("groups:", sorted(set(b.rsplit(".", 1)[0] for b in bad)))
