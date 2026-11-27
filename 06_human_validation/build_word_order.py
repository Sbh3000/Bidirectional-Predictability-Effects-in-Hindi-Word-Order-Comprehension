import os, glob, re, sys, io
from collections import Counter, defaultdict
import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
HV = "Human Validation"
HDTB_INTRA = "Qualitative Analysis/HDTB/HDTB_pre_release_version-0.05/HDTB_pre_release_version-0.05/IntraChunk/CoNLL/utf"
REPORT = open(os.path.join(HV, "word_order_report.txt"), "w", encoding="utf-8")
def out(*a):
    s = " ".join(str(x) for x in a); print(s); REPORT.write(s + "\n")

DIG = str.maketrans("०१२३४५६७८९", "0123456789")
def ckey(tok):
    return re.sub(r"[^\w]", "", tok.translate(DIG), flags=re.UNICODE)
def is_intra(deprel):
    return "__" in deprel

def feat(featstr, key):
    for f in featstr.split("|"):
        if f.startswith(key + "-"):
            return f[len(key) + 1:]
    return None

def parse_file(path):
    sents, cur = [], []
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if not line.strip():
            if cur: sents.append(cur); cur = []
            continue
        c = line.split("\t")
        if len(c) < 8: continue
        cur.append(dict(tid=int(c[0]), form=c[1], pos=c[4],
                        chunkId=feat(c[5], "chunkId"), chunkType=feat(c[5], "chunkType"),
                        head=int(c[6]), deprel=c[7]))
    if cur: sents.append(cur)
    return sents

def build_structure(tokens):
    toks = [t for t in tokens if t["form"] != "NULL"]
    if not toks: return None
    head_of = {t["chunkId"]: t for t in toks if t["chunkType"] == "head"}
    roots = [t for t in toks if t["head"] == 0]
    mains = [t for t in roots if t["deprel"] == "main"] or roots
    if len(mains) != 1:
        return dict(bad="roots=%d" % len(mains))
    main_tok = mains[0]
    main_chunk = main_tok["chunkId"]

    blocks = []
    for t in toks:
        k = ckey(t["form"])
        if k == "":
            continue
        if blocks and blocks[-1]["chunkId"] == t["chunkId"]:
            blocks[-1]["ckeys"].append(k)
        else:
            blocks.append(dict(chunkId=t["chunkId"], ckeys=[k]))
    for b in blocks:
        h = head_of.get(b["chunkId"])
        b["label"] = h["deprel"] if h else "?"
        b["is_main"] = (b["chunkId"] == main_chunk)
        b["is_root_dep"] = bool(h and h["head"] == main_tok["tid"]
                                and not is_intra(h["deprel"])
                                and h["deprel"] != "rsym"
                                and h["pos"] != "SYM"
                                and b["chunkId"] != main_chunk)
    content_seq = tuple(k for b in blocks for k in b["ckeys"])
    return dict(blocks=blocks, content_seq=content_seq, main_chunk=main_chunk)

print("parsing HDTB ...", file=sys.stderr)
files = [f for f in glob.glob(os.path.join(HDTB_INTRA, "**", "*.dat"), recursive=True)
         if not f.endswith("~")]
exact_idx = {}
for f in files:
    for s in parse_file(f):
        st = build_structure(s)
        if not st or st.get("bad"): continue
        key = st["content_seq"]
        if key and key not in exact_idx:
            exact_idx[key] = st
out("HDTB intra files:", len(files), " indexed reference sentences:", len(exact_idx))

def segment(seq, blocks):
    n = len(seq)
    order = sorted(range(len(blocks)), key=lambda i: -len(blocks[i]["ckeys"]))
    spans = [tuple(blocks[i]["ckeys"]) for i in range(len(blocks))]
    assign = [None] * n
    used = [False] * len(blocks)
    def dfs(pos):
        if pos == n:
            return all(used)
        for i in order:
            if used[i]: continue
            sp = spans[i]; L = len(sp)
            if pos + L <= n and seq[pos:pos + L] == sp:
                used[i] = True
                for j in range(L): assign[pos + j] = i
                if dfs(pos + L): return True
                used[i] = False
                for j in range(L): assign[pos + j] = None
        return False
    return assign if dfs(0) else None

sl = pd.read_csv(os.path.join(HV, "Sentences_Lookup.csv"), dtype=str)
pw = pd.read_csv(os.path.join(HV, "PerWord_Surprisal.csv"), dtype=str)

valid_pid = re.compile(r"^(Gold|P\d+)$")
sl["_valid"] = sl["Participant_ID"].fillna("").map(lambda x: bool(valid_pid.match(x)))
sl["_toks"] = sl["Sentence"].fillna("").map(lambda s: s.split())
sl["_content"] = sl["_toks"].map(lambda ts: tuple(k for k in (ckey(t) for t in ts) if k))
sl["_multiset"] = sl["_content"].map(lambda c: tuple(sorted(c)))

stats = Counter()
gold_struct = {}
gold_repr = {}
for _, r in sl[(sl["_valid"]) & (sl["Participant_ID"] == "Gold")].iterrows():
    gk = r["_content"]
    if gk and gk not in gold_struct:
        gold_struct[gk] = exact_idx.get(gk)
        gold_repr[gk] = (r["Sentence_ID"], r["Sentence"])
unmatched_golds = [gold_repr[gk] for gk, st in gold_struct.items() if st is None]
stats["unique_gold"] = len(gold_struct)
stats["unique_gold_matched"] = sum(1 for v in gold_struct.values() if v)

ref_by_ms = defaultdict(list)
for gk, st in gold_struct.items():
    if st:
        ms = tuple(sorted(gk))
        if all(st is not x for x in ref_by_ms[ms]):
            ref_by_ms[ms].append(st)

word_order = {}
karaka_seq = {}
token_labels = {}
seg_fail = []

for idx, r in sl.iterrows():
    if not r["_valid"]:
        stats["rows_invalid"] += 1
        continue
    seq = r["_content"]; ms = r["_multiset"]; sid = r["Sentence_ID"]; toks = r["_toks"]
    cands = ref_by_ms.get(ms, [])
    if not cands:
        stats["rows_no_ref"] += 1
        continue
    succ = [(ref, a) for ref in cands for a in [segment(seq, ref["blocks"])] if a is not None]
    if len(succ) != 1:
        seg_fail.append((sid, r["Participant_ID"], "ambiguous" if succ else "no_seg"))
        stats["rows_seg_fail"] += 1
        continue
    ref, assign = succ[0]; blocks = ref["blocks"]
    stats["rows_done"] += 1
    first_pos = {}
    for p, bi in enumerate(assign):
        first_pos.setdefault(bi, p)
    order_items = []
    for bi, p in sorted(first_pos.items(), key=lambda kv: kv[1]):
        b = blocks[bi]
        if b["is_main"]:
            order_items.append("V")
        elif b["is_root_dep"]:
            order_items.append(b["label"])
    karaka_seq[idx] = " ".join(order_items)
    word_order[idx] = "".join({"k1": "S", "k2": "O", "V": "V"}.get(x, "") for x in order_items)
    labels, ci = [], 0
    for t in toks:
        if ckey(t) == "":
            labels.append((t, "PUNC"))
        else:
            labels.append((t, blocks[assign[ci]]["label"])); ci += 1
    token_labels[sid] = labels

pw["_order"] = pw.index
pw_groups = {sid: g for sid, g in pw.groupby("Sentence_ID", sort=False)}
dep_label = {}
pw_align_fail = []
for sid, labels in token_labels.items():
    g = pw_groups.get(sid)
    if g is None: continue
    j = 0
    for pidx, prow in g.sort_values("Word_Pos", key=lambda s: s.astype(int)).iterrows():
        w = prow["Word"]
        start = j
        while j < len(labels) and labels[j][0] != w:
            j += 1
        if j < len(labels):
            dep_label[pidx] = labels[j][1]; j += 1
        else:
            pw_align_fail.append((sid, prow["Word_Pos"], w)); j = start

sl_out = pd.read_csv(os.path.join(HV, "Sentences_Lookup.csv"), dtype=str)
sl_out["Word_Order"] = [word_order.get(i, "") for i in sl_out.index]
sl_out.to_csv(os.path.join(HV, "Sentences_Lookup_WORDORDER.csv"), index=False, encoding="utf-8-sig")

pw_out = pd.read_csv(os.path.join(HV, "PerWord_Surprisal.csv"), dtype=str)
pw_out["Dep_Label"] = [dep_label.get(i, "") for i in pw_out.index]
pw_out.to_csv(os.path.join(HV, "PerWord_Surprisal_DEPLABEL.csv"), index=False, encoding="utf-8-sig")

matched = sl_out[sl_out["Source"] == "matched"]
out("\n===== COVERAGE =====")
out("unique Gold sentences:", stats["unique_gold"],
    "| matched to HDTB:", stats["unique_gold_matched"],
    "| not in this HDTB release:", len(unmatched_golds))
out("rows annotated:", stats["rows_done"],
    "| segmentation skipped (no clean/unique fit):", stats["rows_seg_fail"])
out("rows with no reference (gpt_only flags / unmatched items):", stats["rows_no_ref"],
    "| invalid rows (header 'Participants ID'):", stats["rows_invalid"])
n_wo = (sl_out["Word_Order"] != "").sum()
n_wo_m = (matched["Word_Order"] != "").sum()
n_dl = (pw_out["Dep_Label"] != "").sum()
out("Sentences_Lookup rows with Word_Order:", n_wo, "/", len(sl_out),
    f"  (matched-source: {n_wo_m}/{len(matched)} = {100*n_wo_m/len(matched):.1f}%)")
out("PerWord rows with Dep_Label:", n_dl, "/", len(pw_out))
out("PerWord alignment failures:", len(pw_align_fail))

out("\n===== SPOT CHECK (S0001 item) =====")
for sid in ["S0001", "S0002", "S0003", "S0004"]:
    m = sl_out[sl_out["Sentence_ID"] == sid]
    if len(m):
        out(f"  {sid} {m.iloc[0]['Participant_ID']:>4}: {m.iloc[0]['Word_Order']:<5} | {m.iloc[0]['Karaka_Order']}")
out("Word_Order code distribution (matched):")
mm = sl_out[(sl_out['Source'] == 'matched') & (sl_out['Word_Order'] != '')]
out("  ", Counter(mm['Word_Order']).most_common())

out("\n===== PER-WORD SPOT CHECK (S0001) =====")
for _, p in pw_out[pw_out["Sentence_ID"] == "S0001"].head(10).iterrows():
    out(f"  {p['Word_Pos']:>2} {p['Word']:<10} -> {p['Dep_Label']}")

out("\n===== GOLD ITEMS NOT IN THIS HDTB RELEASE (left blank) =====")
out("count:", len(unmatched_golds))
for sid, txt in unmatched_golds:
    out(f"  {sid}: {txt}")

if seg_fail:
    out("\n===== ROWS SKIPPED (no clean segmentation) =====", len(seg_fail))
    for sid, pid, why in seg_fail[:60]:
        out(f"  {sid} {pid} {why}")
REPORT.close()
print("done", file=sys.stderr)
