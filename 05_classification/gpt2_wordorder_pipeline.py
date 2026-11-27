import os, re, csv, json
from collections import defaultdict
from typing import Dict, List, Tuple, Optional

import pandas as pd
import numpy as np
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score

FEATURES_CSV     = "GPT_joachims_transformed.csv"
SURPRISAL_CSV    = "Muril_surprisal_analysis.csv"
SSF_DIR          = "Qualitative Analysis/HDTB/HDTB_pre_release_version-0.05/HDTB_pre_release_version-0.05/InterChunk/SSF"
REF_CONLLU       = "reference_trees.conllu"
VARIANT_CONLLU   = "variant_trees.conllu"
WORD_ORDER_JSON  = "word_orders.json"
RESULTS_CSV      = "GPT_inference_results.csv"

SUBJECT_DEPRELS  = {'k1', 'k1s', 'k1u', 'pk1'}       # karta (subject)
OBJECT_DEPRELS   = {'k2', 'k2p', 'k2s', 'k2u'}       # karma  (object)

FEATURE_EXPERIMENTS = {
    "1. Peak Difficulty"      : ["Max Surprisal (Max)", "Max_2", "Max_3", "Max_Norm_Score"],
    "2. Global Load"          : ["Total Surprisal (Sum)", "Mean Surprisal", "Mean_Q1"],
    "3. Variance"             : ["Std Dev", "Max_Adj_Sum", "Max_Norm_Score"],
    "4. Orthogonal Champions" : ["Max Surprisal (Max)", "Mean Surprisal", "Max_Norm_Score"],
    "5. Baseline (All)"       : [
        "Total Surprisal (Sum)", "Max Surprisal (Max)", "Std Dev",
        "Mean Surprisal", "Mean_Q1", "Max_2", "Max_3",
        "Max_Adj_Sum", "Max_Norm_Score"
    ]
}

print("Configuration loaded.")


df_feat = pd.read_csv(FEATURES_CSV)
print(f"Feature CSV:  {len(df_feat)} rows, columns: {list(df_feat.columns)}")

df_surp = pd.read_csv(SURPRISAL_CSV)
print(f"Surprisal CSV:{len(df_surp)} rows, columns: {list(df_surp.columns)}")

df_surp.columns = [c.strip() for c in df_surp.columns]
df_surp = df_surp.rename(columns={
    'Sentence ID': 'Var_ID',
    'Type'       : 'sent_type',
    'Text'       : 'text'
})

id_to_text: Dict[str, str] = dict(zip(df_surp['Var_ID'], df_surp['text']))

df_feat.head(4)


def parse_var_id(var_id: str) -> Tuple[str, str, str]:
    var_id = str(var_id).strip()
    if '__' not in var_id:
        return ('', '', '')
    prefix, rhs = var_id.split('__', 1)
    if '.' in rhs:
        sentnum, varnum = rhs.split('.', 1)
    else:
        sentnum, varnum = rhs, '0'
    return prefix, sentnum.strip(), varnum.strip()


def sentnum_variants(sentnum: str) -> List[str]:
    forms = {sentnum}
    try:
        forms.add(str(int(sentnum)))
    except ValueError:
        pass
    return list(forms)


file_tasks: Dict[str, set] = defaultdict(set)

id_columns = [c for c in ['Group_ID', 'Ref_ID', 'Var_ID'] if c in df_feat.columns]
print(f"Scanning ID columns: {id_columns}")

for col in id_columns:
    for raw_id in df_feat[col].dropna().unique():
        prefix, sentnum, _ = parse_var_id(str(raw_id))
        if prefix and sentnum:
            for form in sentnum_variants(sentnum):
                file_tasks[prefix].add(form)

total_targets = sum(len(v) for v in file_tasks.values())
print(f"Unique file prefixes : {len(file_tasks)}")
print(f"Unique sent_num keys : {total_targets}  (includes zero-padded variants)")

sample_prefix = list(file_tasks.keys())[0]
sample_ids    = sorted(file_tasks[sample_prefix])[:8]
print(f"Sample – prefix '{sample_prefix}': {sample_ids}")


SSF_JSON_PATH = "extracted_trees.json"

sentence_pattern = re.compile(
    r"<Sentence\s+id\s*=\s*['\"]?([^'\"\s>]+)['\"]?\s*>(.*?)</Sentence>",
    re.DOTALL | re.IGNORECASE
)

ENCODINGS = ['utf-8', 'utf-8-sig', 'latin-1', 'cp1252']

def read_file_with_fallback(fpath: str) -> Optional[str]:
    for enc in ENCODINGS:
        try:
            with open(fpath, 'r', encoding=enc, errors='strict') as fh:
                return fh.read()
        except (UnicodeDecodeError, UnicodeError):
            continue
        except OSError as e:
            print(f"  OS error reading {fpath}: {e}")
            return None
    try:
        with open(fpath, 'r', encoding='utf-8', errors='replace') as fh:
            return fh.read()
    except OSError:
        return None

remaining: Dict[str, set] = {p: set(ids) for p, ids in file_tasks.items()}
trees_dict: Dict[str, str] = {}
files_scanned = 0
files_matched = 0

print(f"Searching for trees in: {SSF_DIR}")
print(f"Target : {sum(len(v) for v in remaining.values())} sent_num keys across "
      f"{len(remaining)} file prefixes\n")

for root_dir, dirs, ssf_files in os.walk(SSF_DIR):
    for fname in ssf_files:
        files_scanned += 1
        file_base = os.path.splitext(fname)[0]

        if file_base not in remaining or not remaining[file_base]:
            continue

        files_matched += 1
        fpath        = os.path.join(root_dir, fname)
        content      = read_file_with_fallback(fpath)
        if content is None:
            print(f"  [SKIP – unreadable] {fpath}")
            continue

        target_ids = remaining[file_base]

        for raw_sid, sent_body in sentence_pattern.findall(content):
            raw_sid = raw_sid.strip()

            candidates = {raw_sid}
            try:
                candidates.add(str(int(raw_sid)))
            except ValueError:
                pass

            matched_key = next((c for c in candidates if c in target_ids), None)
            if matched_key is None:
                continue

            composite_key = f"{file_base}__{matched_key}"
            trees_dict[composite_key] = (
                f"<Sentence id='{matched_key}'>\n"
                f"{sent_body.strip()}\n</Sentence>"
            )
            for c in list(candidates):
                target_ids.discard(c)

with open(SSF_JSON_PATH, 'w', encoding='utf-8') as jf:
    json.dump(trees_dict, jf, ensure_ascii=False, indent=2)

still_missing_prefixes = {p: ids for p, ids in remaining.items() if ids}
total_missing = sum(len(v) for v in still_missing_prefixes.values())

print(f"Files scanned         : {files_scanned}")
print(f"Files matched (prefix): {files_matched}")
print(f"Trees extracted       : {len(trees_dict)}")
print(f"Still missing         : {total_missing} sent_ids across "
      f"{len(still_missing_prefixes)} prefixes")
print(f"Saved                 : {SSF_JSON_PATH}")


all_ssf_basenames: List[str] = []
for root_dir, dirs, files in os.walk(SSF_DIR):
    for fname in files:
        all_ssf_basenames.append(os.path.splitext(fname)[0])

print(f"Total SSF files on disk: {len(all_ssf_basenames)}")

disk_set = set(all_ssf_basenames)

print("\n── Missing prefix  →  closest disk match ──")
found_on_disk, not_on_disk = [], []

for prefix in sorted(still_missing_prefixes.keys()):
    if prefix in disk_set:
        found_on_disk.append(prefix)
    else:
        not_on_disk.append(prefix)

print(f"\nPrefixes ON disk but sent_ids still missing ({len(found_on_disk)}):")
for p in found_on_disk[:20]:
    print(f"  {p}  missing: {sorted(still_missing_prefixes[p])[:5]}")

print(f"\nPrefixes NOT found on disk at all ({len(not_on_disk)}):")
for p in not_on_disk[:20]:
    candidates = [b for b in disk_set if p[:10] in b or b[:10] in p]
    hint = candidates[:3] if candidates else ['(no similar file found)']
    print(f"  {p}  →  possible matches: {hint}")


def _attr(tag_string: str, attr_name: str) -> str:
    m = re.search(rf"{attr_name}=['\"]([^'\"]*)['\"]", tag_string, re.IGNORECASE)
    return m.group(1) if m else ''

def ssf_to_conllu(ssf_text: str, sent_id: str) -> str:
    lines = ssf_text.strip().split('\n')
    tokens: List[dict] = []

    chunk_info: Dict[str, dict] = {}
    current_chunk = None
    flat_id = 1

    for line in lines:
        line = line.strip()
        if not line or '<Sentence' in line or '</Sentence' in line:
            continue

        parts = line.split('\t')

        if len(parts) >= 3 and parts[1] == '((':
            fs_data = parts[3] if len(parts) > 3 else ''
            current_chunk = _attr(fs_data, 'name')
            drel = _attr(fs_data, 'drel') or _attr(fs_data, 'dmrel')

            if current_chunk:
                chunk_info[current_chunk] = {
                    'drel_raw': drel,
                    'token_ids': [],
                    'head_id': None
                }
            continue

        if len(parts) >= 2 and parts[1] == '))':
            current_chunk = None
            continue

        if len(parts) < 3 or parts[1] in ['((', '))']:
            continue

        form, pos = parts[1], parts[2]
        fs_data = parts[3] if len(parts) > 3 else ''
        tok_name = _attr(fs_data, 'name')

        af = _attr(fs_data, 'af')
        lemma = '_'
        feats_list: List[str] = []
        if af:
            af_parts = af.split(',')
            if len(af_parts) >= 8:
                lemma = af_parts[0] or '_'
                labels = ['cat', 'gen', 'num', 'pers', 'case', 'vib', 'tam']
                feats_list = [f"{lbl}-{af_parts[i+1]}" for i, lbl in enumerate(labels) if af_parts[i+1]]

        for extra in ['chunkId', 'chunkType', 'stype', 'voicetype']:
            val = _attr(fs_data, extra)
            if val: feats_list.append(f"{extra}-{val}")

        feats_str = '|'.join(feats_list) if feats_list else '_'

        tok = {
            'id': flat_id, 'form': form, 'lemma': lemma,
            'upos': pos, 'xpos': pos, 'feats': feats_str,
            'name': tok_name, 'chunk_name': current_chunk,
            'head': 0, 'deprel': 'dep'
        }
        tokens.append(tok)

        if current_chunk and current_chunk in chunk_info:
            chunk_info[current_chunk]['token_ids'].append(flat_id)
            if tok_name:
                chunk_info[current_chunk]['head_id'] = flat_id

        flat_id += 1

    for cname, cdata in chunk_info.items():
        if cdata['head_id'] is None and cdata['token_ids']:
            head_cand = cdata['token_ids'][0]
            for tid in reversed(cdata['token_ids']):
                t_pos = tokens[tid - 1]['upos']
                if t_pos not in ['PSP', 'SYM']:
                    head_cand = tid
                    break
            cdata['head_id'] = head_cand

    for tok in tokens:
        cname = tok['chunk_name']

        if not cname or cname not in chunk_info:
            if tok['upos'] == 'SYM' or tok['form'] in ['।', '?', '!']:
                tok['deprel'] = 'punct'
            continue

        cdata = chunk_info[cname]
        chunk_head_id = cdata['head_id']

        if tok['id'] == chunk_head_id:
            drel_raw = cdata['drel_raw']
            if drel_raw:
                if ':' in drel_raw:
                    rel, target_chunk = drel_raw.split(':', 1)
                    tok['deprel'] = rel
                    if target_chunk in chunk_info and chunk_info[target_chunk]['head_id']:
                        tok['head'] = chunk_info[target_chunk]['head_id']
                else:
                    tok['deprel'] = drel_raw
            else:
                tok['deprel'] = 'root'
        else:
            tok['head'] = chunk_head_id
            if tok['upos'] == 'PSP':
                tok['deprel'] = 'case'
            elif tok['upos'] in ['VAUX', 'AUX']:
                tok['deprel'] = 'aux'
            else:
                tok['deprel'] = 'compound'

    out = [f"# sent_id = {sent_id}"]
    for t in tokens:
        out.append(
            f"{t['id']}\t{t['form']}\t{t['lemma']}\t{t['upos']}\t{t['xpos']}"
            f"\t{t['feats']}\t{t['head']}\t{t['deprel']}\t_\t_"
        )
    return '\n'.join(out) + '\n\n'

print(f"Reading {SSF_JSON_PATH}…")
with open(SSF_JSON_PATH, 'r', encoding='utf-8') as jf:
    trees_dict = json.load(jf)

conll_lines: List[str] = []
failed = 0
for sent_id, ssf_block in trees_dict.items():
    try:
        ref_sent_id = sent_id if '.' in sent_id.split('__')[-1] else sent_id + '.0'
        conll_lines.append(ssf_to_conllu(ssf_block, ref_sent_id))
    except Exception as e:
        failed += 1

with open(REF_CONLLU, 'w', encoding='utf-8') as cf:
    cf.writelines(conll_lines)

print(f"Written : {len(conll_lines)} reference sentences → {REF_CONLLU}")
print(f"Skipped : {failed} (parse errors)")


def read_conllu(conllu_file: str) -> Dict[str, List[dict]]:
    sents: Dict[str, List[dict]] = defaultdict(list)
    current_sid: Optional[str] = None
    with open(conllu_file, 'r', encoding='utf-8') as fh:
        for raw in fh:
            line = raw.rstrip('\n')
            if '# sent_id' in line and '=' in line:
                raw_sid = line.split('=', 1)[1].strip()
                if re.search(r'__\d+$', raw_sid):
                    raw_sid += '.0'
                current_sid = raw_sid
                continue
            if line.startswith('#') or not line.strip() or current_sid is None:
                continue
            parts = line.split('\t')
            if len(parts) < 8 or '-' in parts[0] or '.' in parts[0]:
                continue
            try:
                idx = int(parts[0])
            except ValueError:
                continue
            sents[current_sid].append({
                'idx': idx, 'word': parts[1].strip(),
                'pos': parts[3].strip(),
                'head': int(parts[6]) if parts[6].lstrip('-').isdigit() else 0,
                'deprel': parts[7].strip()
            })
    for sid in sents:
        sents[sid].sort(key=lambda r: r['idx'])
    return dict(sents)


def lcs_align(var_words: List[str],
              ref_tokens: List[dict]) -> List[Tuple[str, Optional[int]]]:
    ref_words = [t['word'] for t in ref_tokens]
    ref_idxs  = [t['idx']  for t in ref_tokens]
    n, m = len(var_words), len(ref_words)
    dp = [[0]*(m+1) for _ in range(n+1)]
    for i in range(1, n+1):
        for j in range(1, m+1):
            dp[i][j] = (
                dp[i-1][j-1] + 1
                if var_words[i-1] == ref_words[j-1]
                else max(dp[i-1][j], dp[i][j-1])
            )
    matched: Dict[int, int] = {}
    i, j = n, m
    while i > 0 and j > 0:
        if var_words[i-1] == ref_words[j-1]:
            matched[i-1] = ref_idxs[j-1]
            i -= 1; j -= 1
        elif dp[i-1][j] >= dp[i][j-1]:
            i -= 1
        else:
            j -= 1
    return [(w, matched.get(pos)) for pos, w in enumerate(var_words)]


def project_variant(ref_tokens: List[dict],
                    var_seq: List[Tuple[str, Optional[int]]]) -> List[dict]:
    if not ref_tokens or not var_seq:
        return []
    ref_by_idx = {t['idx']: t for t in ref_tokens}
    word_to_ridxs: Dict[str, List[int]] = defaultdict(list)
    for t in ref_tokens:
        word_to_ridxs[t['word']].append(t['idx'])

    ref_to_vpos: Dict[int, int] = {}
    for vpos, (w, ridx) in enumerate(var_seq, 1):
        if ridx is not None and ridx not in ref_to_vpos:
            ref_to_vpos[ridx] = vpos

    out: List[dict] = []
    for vpos, (w, ridx) in enumerate(var_seq, 1):
        if ridx is not None and ridx in ref_by_idx:
            rt = ref_by_idx[ridx]
            out.append({'idx': vpos, 'word': w, 'pos': rt['pos'],
                        'head': ref_to_vpos.get(rt['head'], 0)
                                if rt['head'] != 0 else 0,
                        'deprel': rt['deprel']})
        else:
            pos, head, deprel = 'UNK', 0, 'dep'
            if w in word_to_ridxs:
                cand = word_to_ridxs[w][0]
                rt   = ref_by_idx[cand]
                pos, deprel = rt['pos'], rt['deprel']
                head = ref_to_vpos.get(rt['head'], 0) if rt['head'] != 0 else 0
            out.append({'idx': vpos, 'word': w, 'pos': pos,
                        'head': head, 'deprel': deprel})
    return out


print(f"Loading reference CoNLL-U from {REF_CONLLU}…")
ref_sents = read_conllu(REF_CONLLU)
print(f"  {len(ref_sents)} reference sentences loaded.")

df_var = df_surp[df_surp['sent_type'] == 'Variant'][['Var_ID', 'text']].dropna()
print(f"  {len(df_var)} variant sentences in surprisal CSV.")

written_var = 0
warn_no_ref: set = set()

with open(VARIANT_CONLLU, 'w', encoding='utf-8') as vf:
    for _, row in df_var.iterrows():
        var_id   = str(row['Var_ID']).strip()
        var_text = str(row['text']).strip()

        prefix, sentnum, varnum = parse_var_id(var_id)
        if not prefix or not sentnum:
            continue

        ref_sid = f"{prefix}__{sentnum}.0"
        ref_tokens = ref_sents.get(ref_sid)
        if not ref_tokens:
            if ref_sid not in warn_no_ref:
                warn_no_ref.add(ref_sid)
            continue

        var_words  = var_text.split()
        aligned    = lcs_align(var_words, ref_tokens)
        projected  = project_variant(ref_tokens, aligned)
        if not projected:
            continue

        vf.write(f"# sent_id = {var_id}\n")
        for t in projected:
            vf.write(f"{t['idx']}\t{t['word']}\t{t['pos']}\t{t['head']}\t{t['deprel']}\n")
        vf.write('\n')
        written_var += 1

print(f"Variant CoNLL written : {written_var} sentences → {VARIANT_CONLLU}")
print(f"Missing references    : {len(warn_no_ref)}")


import json
from collections import defaultdict
from typing import Dict, List, Optional
import pandas as pd

def detect_word_order(tokens: List[dict]) -> str:
     if not tokens:
         return 'UNKNOWN'

     verbs = [t for t in tokens if t["deprel"] in ["main", "root"] and t["pos"] == "VM"]
     if not verbs:
         verbs = [t for t in tokens if t["pos"] == "VM"]

     for verb in verbs:
         v_id = verb["idx"]
         s = None
         o = None

         for t in tokens:
             if t["head"] == v_id:
                 if t["deprel"] == "k1":
                     s = t["idx"]
                 elif t["deprel"] == "k2":
                     o = t["idx"]

         if s is not None and o is not None:
             positions = sorted([
                 ("S", s),
                 ("O", o),
                 ("V", v_id)
             ], key=lambda x: x[1])
             return "".join([x[0] for x in positions])

     return 'UNKNOWN'


def read_conllu_simple(conllu_file: str) -> Dict[str, List[dict]]:
    sents: Dict[str, List[dict]] = defaultdict(list)
    current_sid: Optional[str] = None
    with open(conllu_file, 'r', encoding='utf-8') as fh:
        for raw in fh:
            line = raw.rstrip('\n')
            if '# sent_id' in line and '=' in line:
                current_sid = line.split('=', 1)[1].strip()
                continue
            if line.startswith('#') or not line.strip() or current_sid is None:
                continue
            parts = line.split('\t')
            if len(parts) < 5:
                continue
            raw_id = parts[0].strip()
            if '-' in raw_id or (raw_id.count('.') > 0 and len(raw_id) < 5):
                continue
            try:
                idx = int(raw_id)
            except ValueError:
                continue
            if len(parts) >= 8:
                pos    = parts[3].strip()
                head   = int(parts[6]) if parts[6].lstrip('-').isdigit() else 0
                deprel = parts[7].strip()
            else:
                pos    = parts[2].strip()
                head   = int(parts[3]) if parts[3].lstrip('-').isdigit() else 0
                deprel = parts[4].strip()
            sents[current_sid].append({
                'idx': idx, 'word': parts[1].strip(),
                'pos': pos, 'head': head, 'deprel': deprel
            })
    for sid in sents:
        sents[sid].sort(key=lambda r: r['idx'])
    return dict(sents)


print("Detecting word orders for reference sentences…")
ref_trees  = read_conllu_simple(REF_CONLLU)
ref_orders = {sid: detect_word_order(toks) for sid, toks in ref_trees.items()}

print("Detecting word orders for variant sentences…")
var_trees  = read_conllu_simple(VARIANT_CONLLU)
var_orders = {sid: detect_word_order(toks) for sid, toks in var_trees.items()}

wo_cache = {'references': ref_orders, 'variants': var_orders}
with open(WORD_ORDER_JSON, 'w', encoding='utf-8') as jf:
    json.dump(wo_cache, jf, ensure_ascii=False, indent=2)
print(f"Word orders cached → {WORD_ORDER_JSON}")

print("\nReference word-order distribution:")
print(pd.Series(list(ref_orders.values())).value_counts().to_string())
print("\nVariant word-order distribution:")
print(pd.Series(list(var_orders.values())).value_counts().to_string())


def ref_id_from_var_id(var_id: str) -> str:
    prefix, sentnum, _ = parse_var_id(str(var_id))
    return f"{prefix}__{sentnum}.0" if prefix else var_id


df_feat['ref_key'] = df_feat['Ref_ID'].apply(
    lambda x: ref_id_from_var_id(x) if pd.notna(x) else None
)
df_feat['var_key'] = df_feat['Var_ID'].astype(str).str.strip()

df_feat['ref_order'] = df_feat['ref_key'].map(ref_orders).fillna('UNK')
df_feat['var_order'] = df_feat['var_key'].map(var_orders).fillna('UNK')

print("Word-order annotation complete.")
print(df_feat[['Var_ID', 'ref_key', 'ref_order', 'var_order', 'Label']].head(8).to_string())

known_ref = (df_feat['ref_order'] != 'UNK').sum()
known_var = (df_feat['var_order'] != 'UNK').sum()
print(f"\nRows with known ref order : {known_ref}/{len(df_feat)}")
print(f"Rows with known var order : {known_var}/{len(df_feat)}")


mask_O_to_S = (
    (df_feat['ref_order'] == 'OSV') &
    (df_feat['var_order'] == 'SOV')
)

test_groups = df_feat[mask_O_to_S]['Group_ID'].unique()

df_train = df_feat[~df_feat['Group_ID'].isin(test_groups)].copy()

df_test_O_to_S = df_feat[mask_O_to_S].copy()

print(f"Total rows in dataset       : {len(df_feat)}")
print(f"Clean Training rows         : {len(df_train)}")
print(f"Isolated Test groups        : {len(test_groups)}")
print(f"Test Set (OSV -> SOV): {len(df_test_O_to_S)} rows")

cols_show = ['Var_ID', 'ref_order', 'var_order', 'Label']
print("\n--- Test Set OSV -> SOV sample ---")
print(df_test_O_to_S[cols_show].head(5).to_string())


MODELS = {
    "Logistic Regression"  : make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
}

def evaluate_on_test(model, X_test, y_test) -> dict:
    if len(X_test) == 0:
        return {m: float('nan') for m in ['F1', 'Accuracy', 'Precision', 'Recall']}
    pred = model.predict(X_test)
    return {
        'F1'        : f1_score(y_test, pred, zero_division=0),
        'Accuracy'  : accuracy_score(y_test, pred),
        'Precision' : precision_score(y_test, pred, zero_division=0),
        'Recall'    : recall_score(y_test, pred, zero_division=0),
    }

print("Models and evaluation helpers ready.")


import copy

gkf = GroupKFold(n_splits=5)

y_train  = df_train['Label']
groups   = df_train['Group_ID']

y_test_O = df_test_O_to_S['Label']

all_results: List[dict] = []

for exp_name, features in FEATURE_EXPERIMENTS.items():

    valid_features = [f for f in features if f in df_train.columns]
    if not valid_features:
        print(f"[SKIP] {exp_name} – no valid features found.")
        continue

    X_train  = df_train[valid_features]
    X_test_O = df_test_O_to_S[valid_features] if len(df_test_O_to_S) else pd.DataFrame(columns=valid_features)

    print("="*80)
    print(f" {exp_name} ".center(80, '='))
    print(f" Features: {', '.join(valid_features)}")
    print("-" * 80)
    print(
        f"{'Model':<25} | {'CV-F1':>6} | {'CV-Acc':>6} "
        f"| {'O-F1':>6} | {'O-Acc':>6}"
    )
    print("-" * 80)

    for model_name, model_proto in MODELS.items():

        cv_scores = cross_validate(
            copy.deepcopy(model_proto),
            X_train, y_train, groups=groups, cv=gkf,
            scoring=['f1', 'accuracy', 'precision', 'recall'],
            n_jobs=-1
        )
        cv_f1   = cv_scores['test_f1'].mean()
        cv_acc  = cv_scores['test_accuracy'].mean()
        cv_prec = cv_scores['test_precision'].mean()
        cv_rec  = cv_scores['test_recall'].mean()

        fitted_model = copy.deepcopy(model_proto)
        fitted_model.fit(X_train, y_train)

        res_O = evaluate_on_test(fitted_model, X_test_O, y_test_O)

        print(
            f"{model_name:<25}"
            f" | {cv_f1:>6.4f} | {cv_acc:>6.4f}"
            f" | {res_O['F1']:>6.4f} | {res_O['Accuracy']:>6.4f}"
        )

        all_results.append({
            'Experiment'    : exp_name,
            'Features'      : ', '.join(valid_features),
            'Model'         : model_name,
            'CV_F1'         : cv_f1,
            'CV_Accuracy'   : cv_acc,
            'CV_Precision'  : cv_prec,
            'CV_Recall'     : cv_rec,
            'O_F1'          : res_O['F1'],
            'O_Accuracy'    : res_O['Accuracy'],
            'O_Precision'   : res_O['Precision'],
            'O_Recall'      : res_O['Recall'],
            'O_n_samples'   : len(X_test_O),
        })

    print()

print("\nAll experiments complete.")


results_df = pd.DataFrame(all_results)
results_df.to_csv(RESULTS_CSV, index=False)
print(f"Results saved → {RESULTS_CSV}")

print("\n" + "="*70)
print(" BEST MODELS (by F1) ".center(70, '='))
print("="*70)

for col, label in [('CV_F1', 'Cross-Validation (all data)'),
                   ('O_F1',  'Test Set: OSV ref -> SOV var')]:
    best = results_df.loc[results_df[col].idxmax()]
    print(f"\n{label}:")
    print(f"  Experiment : {best['Experiment']}")
    print(f"  Model      : {best['Model']}")
    print(f"  F1         : {best[col]:.4f}")

print("\n" + "="*70)
print(" SUMMARY TABLE (Baseline / All features experiment) ".center(70, '='))
print("="*70)
baseline = results_df[results_df['Experiment'].str.startswith('5.')]
summary = baseline[['Model', 'CV_F1', 'O_F1']].copy()
summary.columns = ['Model', 'CV F1 (all)', 'F1 OSV->SOV']
print(summary.to_string(index=False))


best_row = results_df.loc[results_df['O_F1'].idxmax()]
best_exp        = best_row['Experiment']
best_model_name = best_row['Model']

print(f"Best model for Test OSV->SOV: [{best_model_name}] in [{best_exp}]")

valid_features = [f for f in FEATURE_EXPERIMENTS[best_exp]
                  if f in df_train.columns]

X_train_best  = df_train[valid_features]

best_clf = copy.deepcopy(MODELS[best_model_name])
best_clf.fit(X_train_best, y_train)

def build_prediction_df(df_test, y_test, clf, features, id_to_text_map):
    if len(df_test) == 0:
        print("  (No samples in this test set)")
        return pd.DataFrame()
    X_test = df_test[features]
    preds  = clf.predict(X_test)
    out_df = df_test[['Var_ID', 'Ref_ID', 'ref_order', 'var_order', 'Label']].copy()
    out_df['Predicted']  = preds
    out_df['Correct']    = (out_df['Label'] == out_df['Predicted'])
    out_df['Ref_Text']   = out_df['Ref_ID'].map(id_to_text_map)
    out_df['Var_Text']   = out_df['Var_ID'].map(id_to_text_map)
    return out_df

print("\n--- Test Set: OSV ref -> SOV variant ---")

preds_O_to_S = build_prediction_df(df_test_O_to_S, y_test_O, best_clf, valid_features, id_to_text)

if len(preds_O_to_S):
    acc = preds_O_to_S['Correct'].mean()
    print(f"Accuracy on Test OSV->SOV: {acc:.4f}")
    print(preds_O_to_S[['Var_ID', 'Label', 'Predicted', 'Correct', 'Ref_Text', 'Var_Text']]
          .head(10).to_string(index=False))

if len(preds_O_to_S):
    preds_O_to_S.to_csv('GPT_predictions_OSV_to_SOV.csv', index=False)
    print("\nTest predictions saved -> GPT_predictions_OSV_to_SOV.csv")


test_subset = df_feat[(df_feat['ref_order'] == 'OSV') & (df_feat['var_order'] == 'SOV')]
print(f"Sentences with OSV reference and SOV variant: {len(test_subset)}")
print(f"Unique Group IDs in this subset: {test_subset['Group_ID'].nunique()}")
