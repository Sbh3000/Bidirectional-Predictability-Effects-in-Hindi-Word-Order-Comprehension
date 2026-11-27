"""Chapter 3 evidence, part A (read-only on the research files).

Recomputes from the retained files: EMILLE sizes, the two reference-variant
pools, the cleaning attrition, the MuRIL score file and all nine MuRIL features,
the MuRIL checkpoint metadata, the dependency trees and the word-order labels.

Usage:  python ch3_verify_a.py <project_root>
Writes: ch3_evidence_a.json and muril_groups.json next to this script.
"""
import sys, io, json, os, re, struct, collections, statistics as st
import numpy as np
import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
ROOT = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
E = {}
P = lambda *parts: os.path.join(ROOT, *parts)


def save():
    with open(os.path.join(HERE, "ch3_evidence_a.json"), "w", encoding="utf-8") as fh:
        json.dump(E, fh, ensure_ascii=False, indent=1)


# ------------------------------------------------------------------ 1. EMILLE
print("1. EMILLE")
def clean_hindi_text_safe(lines):                      # copied from continued_muril_training.py
    backslash_pattern = re.compile(r'\\')
    xml_pattern = re.compile(r'<.*?>')
    cleaned = []
    for line in lines:
        line = backslash_pattern.sub("", line)
        line = xml_pattern.sub("", line)
        line = line.strip()
        if len(line) > 5:
            cleaned.append(line)
    return cleaned

em = {}
for name in ("hindi_text.txt", "hindi_text_clean.txt"):
    with open(P("Data", "Emile_written", name), encoding="utf-8") as fh:
        lines = fh.readlines()
    nonempty = [l for l in lines if l.strip()]
    em[name] = {"physical_lines": len(lines), "nonempty_lines": len(nonempty),
                "distinct_nonempty_lines": len(set(l.strip() for l in nonempty)),
                "whitespace_tokens": sum(len(l.split()) for l in nonempty)}
    if name == "hindi_text_clean.txt":
        kept = clean_hindi_text_safe(lines)
        em["after_training_script_cleaning"] = {
            "lines": len(kept), "distinct_lines": len(set(kept)),
            "whitespace_tokens": sum(len(l.split()) for l in kept),
            "train_lines_90pct": len(kept) - int(np.ceil(len(kept) * 0.1)),
            "heldout_lines_10pct": int(np.ceil(len(kept) * 0.1))}
    del lines, nonempty
E["emille"] = em
print(json.dumps(em, indent=1)); save()

# ------------------------------------------------------------------ 2. evaluation pool
print("2. evaluation pool")
with open(P("Data", "Reference_Variants", "Eval_Ref-Var_HUTB.json"), encoding="utf-8") as fh:
    ev = json.load(fh)
cnt = [len(v["variants"]) for v in ev.values()]
ep = {"groups": len(ev), "variants": sum(cnt), "min_per_group": min(cnt), "max_per_group": max(cnt),
      "mean_per_group": sum(cnt) / len(cnt),
      "groups_at_100": sum(c == 100 for c in cnt),
      "backup_ids_with_tilde": sum("~" in k for k in ev)}
seen = set(); dup_refs = 0; ident = 0; dup_var = 0
for k, v in ev.items():
    r = v["reference"].strip()
    if r in seen: dup_refs += 1
    seen.add(r)
    vs = [x.strip() for x in v["variants"]]
    ident += sum(x == r for x in vs)
    dup_var += len(vs) - len(set(vs))
ep.update({"duplicate_reference_texts_beyond_first": dup_refs, "variants_identical_to_reference": ident,
           "duplicate_variants_within_group": dup_var})

def reconstruct(keys):
    seen = set(); out = {}; steps = collections.Counter()
    for k in keys:
        v = ev[k]
        if "~" in k:
            steps["backup_id"] += 1; continue
        r = v["reference"].strip()
        if r in seen:
            steps["duplicate_reference"] += 1; continue
        seen.add(r)
        keep = []; sv = set()
        for x in v["variants"]:
            x = x.strip()
            if x == r: steps["variant_identical_to_reference"] += 1; continue
            if x in sv: steps["duplicate_variant"] += 1; continue
            sv.add(x); keep.append(x)
        if not keep:
            steps["group_left_without_variants"] += 1; continue
        out[k] = len(keep)
    return out, dict(steps)

rec_file, steps_file = reconstruct(list(ev.keys()))
rec_sorted, steps_sorted = reconstruct(sorted(ev.keys()))
ep["text_cleaning_reconstruction_file_order"] = {"groups": len(rec_file), "variants": sum(rec_file.values()), "removed": steps_file}
ep["text_cleaning_reconstruction_sorted_order"] = {"groups": len(rec_sorted), "variants": sum(rec_sorted.values()), "removed": steps_sorted}
E["eval_pool"] = ep
print(json.dumps(ep, indent=1)); save()

# ------------------------------------------------------------------ 3. full pool (streamed)
print("3. full permutation pool (streaming)")
def stream_items(path, chunk=1 << 25):
    dec = json.JSONDecoder()
    with open(path, encoding="utf-8") as f:
        buf = f.read(chunk); i = buf.index("{") + 1
        while True:
            while True:
                while i < len(buf) and buf[i] in " \r\n\t,":
                    i += 1
                if i < len(buf):
                    break
                more = f.read(chunk)
                if not more:
                    return
                buf = more; i = 0
            if buf[i] == "}":
                return
            while True:
                try:
                    key, j = dec.raw_decode(buf, i)
                    k2 = j
                    while k2 < len(buf) and buf[k2] in " \r\n\t:":
                        k2 += 1
                    if k2 >= len(buf):
                        raise ValueError("need more")
                    val, j2 = dec.raw_decode(buf, k2)
                    if j2 >= len(buf):          # value ended exactly at the buffer end: make sure it is complete
                        raise ValueError("need more")
                    break
                except (json.JSONDecodeError, ValueError):
                    more = f.read(chunk)
                    if not more:
                        key, j = dec.raw_decode(buf, i)
                        k2 = j
                        while buf[k2] in " \r\n\t:":
                            k2 += 1
                        val, j2 = dec.raw_decode(buf, k2)
                        break
                    buf = buf[i:] + more; i = 0
            yield key, val
            i = j2
            if i > (1 << 26):
                buf = buf[i:]; i = 0

fp = collections.Counter(); maxn = 0; cap_ok = 0; cap_bad = []; subset_bad = 0; over100 = 0; ref_changed = 0; prefix100 = 0
for k, v in stream_items(P("Data", "Reference_Variants", "Reference_and_Variants_no_NULL.json")):
    vs = v["variants"]; n = len(vs); uniq = set(vs); nu = len(uniq)
    fp["groups"] += 1; fp["variants"] += n; fp["duplicate_variants_within_group"] += n - nu
    fp["variants_identical_to_reference"] += sum(x == v["reference"] for x in vs)
    maxn = max(maxn, n)
    if nu > 100: over100 += 1
    if k in ev:
        evs = ev[k]["variants"]
        if len(evs) == min(100, nu): cap_ok += 1
        elif len(cap_bad) < 5: cap_bad.append([k, len(evs), nu])
        else: cap_bad.append(None)
        if any(x not in uniq for x in evs): subset_bad += 1
        if ev[k]["reference"] != v["reference"]: ref_changed += 1
        if nu > 100:
            first = []
            s2 = set()
            for x in vs:
                if x not in s2:
                    s2.add(x); first.append(x)
                    if len(first) == 100: break
            if first == evs: prefix100 += 1
    else:
        fp["groups_not_in_eval_pool"] += 1
fpd = dict(fp); fpd.update({"max_variants_in_a_group": maxn, "groups_with_more_than_100_unique_variants": over100,
                            "eval_count_equals_min_100_unique": cap_ok, "eval_count_mismatch": len(cap_bad),
                            "eval_count_mismatch_examples": [c for c in cap_bad if c][:5],
                            "eval_groups_with_a_variant_not_in_full_pool": subset_bad,
                            "eval_groups_whose_reference_text_differs": ref_changed,
                            "capped_groups_equal_to_first_100_unique": prefix100})
E["full_pool"] = fpd
print(json.dumps(fpd, indent=1)); save()

# ------------------------------------------------------------------ 4. MuRIL scores + features
print("4. MuRIL score file and features")
feat = pd.read_csv(P("MURIL", "Post_Processing", "MURIL", "Muril_surprisal_features.csv"), encoding="utf-8-sig")
E["muril_features_csv"] = {"rows": len(feat), "columns": list(feat.columns), "missing_values": int(feat.isna().sum().sum()),
                           "duplicate_sentence_ids": int(feat["Sentence ID"].duplicated().sum())}
FCOLS = ["Total Surprisal (Sum)", "Max Surprisal (Max)", "Std Dev", "Mean Surprisal", "Mean_Q1", "Max_2", "Max_3", "Max_Adj_Sum", "Max_Norm_Score"]
row_of = {sid: i for i, sid in enumerate(feat["Sentence ID"].values)}
F = feat[FCOLS].to_numpy(dtype=float)

def nine(scores, counts):
    s = np.asarray(scores, dtype=float); c = np.asarray(counts, dtype=float); n = len(s)
    srt = np.sort(s)[::-1]
    q = max(1, int(np.ceil(n * 0.25)))
    adj = np.max(s[:-1] + s[1:]) if n > 1 else s.max()
    with np.errstate(divide="ignore", invalid="ignore"):
        per = np.where(c > 0, s / np.where(c > 0, c, 1), 0.0)
    return np.array([s.sum(), s.max(), s.std(), s.mean(), srt[:q].mean(), srt[1] if n > 1 else 0, srt[2] if n > 2 else 0, adj, per.max()]), (s / (c + 1e-8)).max(), (s.max() / s.sum() if s.sum() else 0)

maxdiff = np.zeros(9); eps_diff = 0.0; dom_equal = 0; checked = 0; not_in_csv = 0
stats = collections.Counter(); var_dist = collections.Counter(); ref_len = []; groups_meta = {}
sub_ref = wrd_ref = sub_all = wrd_all = 0
with open(P("MURIL", "Post_Processing", "MURIL", "Muril_Clean_Surprisal.json"), encoding="utf-8") as fh:
    for line in fh:
        if not line.strip():
            continue
        for gid, g in json.loads(line).items():
            stats["groups"] += 1
            if "~" in gid: stats["backup_ids"] += 1
            sents = [(gid + ".0", g["reference"])] + [(f"{gid}.{i + 1}", v) for i, v in enumerate(g["variants"])]
            stats["variants"] += len(g["variants"]); var_dist[len(g["variants"])] += 1
            groups_meta[gid] = len(g["variants"])
            rt = g["reference"]["text"].split()
            ref_len.append(len(rt)); stats["reference_tokens"] += len(rt)
            c = collections.Counter(rt)
            if len(c) < len(rt):
                stats["references_with_a_repeated_word_form"] += 1
                stats["repeated_occurrences_beyond_first"] += len(rt) - len(c)
            vt = set()
            for sid, s in sents:
                m = s["metrics"]
                if not m:
                    stats["sentences_with_empty_metrics"] += 1; continue
                words = s["text"].split()
                if [x["word"] for x in m] != words: stats["sentences_where_metric_words_differ_from_text"] += 1
                sc = [x["score"] for x in m]; ct = [x["count"] for x in m]
                z = sum(x == 0 for x in ct); stats["zero_count_words_all_sentences"] += z
                sub_all += sum(ct); wrd_all += len(ct)
                if sid.endswith(".0") and sid == gid + ".0":
                    stats["zero_count_words_references"] += z; sub_ref += sum(ct); wrd_ref += len(ct)
                else:
                    if s["text"] == g["reference"]["text"]: stats["variants_identical_to_reference_text"] += 1
                    if s["text"] in vt: stats["duplicate_variant_texts_within_group"] += 1
                    vt.add(s["text"])
                    if sorted(words) != sorted(rt): stats["variants_not_a_permutation_of_reference_words"] += 1
                r = row_of.get(sid)
                if r is None:
                    not_in_csv += 1; continue
                f9, eps_version, dom = nine(sc, ct)
                maxdiff = np.maximum(maxdiff, np.abs(f9 - F[r]))
                eps_diff = max(eps_diff, abs(eps_version - F[r][8]))
                dom_equal += abs(dom - F[r][8]) < 1e-9
                checked += 1
E["muril_scores"] = dict(stats)
E["muril_scores"].update({
    "variants_per_reference_distribution": {str(k): var_dist[k] for k in sorted(var_dist)},
    "mean_variants_per_reference": stats["variants"] / stats["groups"],
    "reference_length_words_mean": st.mean(ref_len), "reference_length_words_median": st.median(ref_len),
    "reference_length_words_min": min(ref_len), "reference_length_words_max": max(ref_len),
    "subwords_per_word_references": sub_ref / wrd_ref, "subwords_per_word_all_sentences": sub_all / wrd_all})
E["muril_feature_check"] = {"sentences_checked": checked, "sentences_missing_from_csv": not_in_csv,
                            "max_abs_diff_per_feature": dict(zip(FCOLS, maxdiff.tolist())),
                            "max_abs_diff_if_epsilon_1e-8_were_used": eps_diff,
                            "rows_where_stored_value_equals_max_over_total": int(dom_equal)}
print(json.dumps(E["muril_scores"], indent=1)); print(json.dumps(E["muril_feature_check"], indent=1)); save()
with open(os.path.join(HERE, "muril_groups.json"), "w", encoding="utf-8") as fh:
    json.dump(groups_meta, fh)
ids_m = set(groups_meta)
E["eval_pool"]["reconstruction_vs_muril_clean"] = {
    "file_order_same_id_set": set(rec_file) == ids_m, "sorted_order_same_id_set": set(rec_sorted) == ids_m,
    "file_order_ids_only_in_reconstruction": len(set(rec_file) - ids_m), "file_order_ids_only_in_muril": len(ids_m - set(rec_file)),
    "file_order_groups_with_same_variant_count": sum(rec_file.get(k) == n for k, n in groups_meta.items())}
print(json.dumps(E["eval_pool"]["reconstruction_vs_muril_clean"], indent=1)); save()
del feat, F, row_of, ev

# ------------------------------------------------------------------ 5. MuRIL checkpoint
print("5. MuRIL checkpoint")
ck = {}
with open(P("MURIL", "muril_chk", "config.json"), encoding="utf-8") as fh:
    cfg = json.load(fh)
ck["config"] = {k: cfg[k] for k in ("architectures", "num_hidden_layers", "hidden_size", "num_attention_heads", "intermediate_size",
                                     "max_position_embeddings", "vocab_size", "transformers_version")}
with open(P("MURIL", "muril_chk", "model.safetensors"), "rb") as fh:
    n = struct.unpack("<Q", fh.read(8))[0]; hdr = json.loads(fh.read(n))
ck["safetensors"] = {"tensors": sum(k != "__metadata__" for k in hdr),
                     "parameters": int(sum(int(np.prod(v["shape"])) for k, v in hdr.items() if k != "__metadata__")),
                     "dtypes": sorted(set(v["dtype"] for k, v in hdr.items() if k != "__metadata__"))}
for name in ("checkpoint-10576", "checkpoint-13220"):
    with open(P("MURIL", "muril_chk", name, "trainer_state.json"), encoding="utf-8") as fh:
        ts = json.load(fh)
    logs = [l for l in ts["log_history"] if "loss" in l]
    ck[name] = {"epoch": ts["epoch"], "global_step": ts["global_step"], "max_steps": ts["max_steps"],
                "best_metric": ts.get("best_metric"), "best_model_checkpoint": ts.get("best_model_checkpoint"),
                "train_batch_size": ts.get("train_batch_size"),
                "first_logged": {k: logs[0][k] for k in ("step", "epoch", "loss")},
                "last_logged": {k: logs[-1][k] for k in ("step", "epoch", "loss")},
                "entries_with_eval_loss": sum("eval_loss" in l for l in ts["log_history"])}
E["muril_checkpoint"] = ck
print(json.dumps(ck, indent=1)); save()

# ------------------------------------------------------------------ 6. trees and word orders
print("6. trees and word-order labels")
NC = P("Qualitative Analysis", "Non-Canonical Order Classification")
tr = collections.Counter(); attach = collections.Counter(); pos_tags = collections.Counter()
cur = []
def flush(cur):
    if not cur: return
    tr["reference_trees"] += 1
    by = {t[0]: t for t in cur}
    for idx, pos, head, rel in cur:
        pos_tags[pos] += 1
        if rel in ("k1", "k2"):
            h = by.get(head)
            attach[f"{rel}->{h[1] if h else 'ROOT/none'}"] += 1
with open(os.path.join(NC, "reference_trees.conllu"), encoding="utf-8") as fh:
    for line in fh:
        if line.startswith("# sent_id"):
            flush(cur); cur = []
            continue
        p = line.rstrip("\n").split("\t")
        if len(p) >= 8 and p[0].isdigit():
            cur.append((int(p[0]), p[3].strip(), int(p[6]) if p[6].lstrip("-").isdigit() else 0, p[7].strip()))
flush(cur)
tr["reference_tree_tokens"] = sum(pos_tags.values())
with open(os.path.join(NC, "variant_trees.conllu"), encoding="utf-8") as fh:
    tr["variant_trees"] = sum(1 for line in fh if line.startswith("# sent_id"))
E["trees"] = dict(tr)
E["trees"]["k1_k2_attachment_by_head_pos"] = {k: v for k, v in attach.most_common(12)}
with open(os.path.join(NC, "word_orders.json"), encoding="utf-8") as fh:
    wo = json.load(fh)
E["word_orders_vm_only"] = {"references": dict(collections.Counter(wo["references"].values()).most_common()),
                            "n_references": len(wo["references"]), "n_variants": len(wo["variants"]),
                            "variants": dict(collections.Counter(wo["variants"].values()).most_common())}
with open(P("Qualitative Analysis", "Dependency_Locality", "expanded_word_orders.json"), encoding="utf-8") as fh:
    wx = json.load(fh)
E["word_orders_verb_group"] = {"references": dict(collections.Counter(wx["references"].values()).most_common()),
                               "n_references": len(wx["references"]), "n_variants": len(wx["variants"])}
print(json.dumps(E["trees"], indent=1)); print(json.dumps(E["word_orders_vm_only"]["references"])); print(json.dumps(E["word_orders_verb_group"]["references"]))
save()
print("PART A DONE")
