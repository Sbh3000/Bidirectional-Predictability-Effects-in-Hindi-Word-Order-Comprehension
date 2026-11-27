import pandas as pd
import logging
import re
import os
from collections import defaultdict
from typing import List, Dict, Tuple, Optional

count = 0

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def split_variant_id(var_id: str) -> Tuple[str, int, int, bool]:
    if not isinstance(var_id, str):
        return ('', 9999, 0, False)

    var_id = var_id.strip()
    is_novar = var_id.endswith('-novar')
    base = var_id[:-6] if is_novar else var_id

    if '__' not in base:
        return ('', 9999, 0, is_novar)

    prefix, rhs = base.split('__', 1)
    if '.' not in rhs:
        try:
            return (prefix, int(rhs), 0, is_novar)
        except Exception:
            return ('', 9999, 0, is_novar)

    try:
        ref_str, sub_str = rhs.split('.', 1)
        ref_id = int(ref_str)
        sub_digits = [ch for ch in sub_str if ch.isdigit()]
        sub_id = int(''.join(sub_digits)) if sub_digits else 0
        return (prefix, ref_id, sub_id, is_novar)
    except Exception:
        return (prefix, 9999, 0, is_novar)


def canonical_ref_sid(prefix: str, ref_id: int) -> str:
    return f"{prefix}__{ref_id}.0"


def normalize_sent_id(sent_id: str) -> str:
    sent_id = sent_id.strip()
    if re.search(r'__\d+$', sent_id):
        return sent_id + '.0'
    return sent_id


def read_conllu_reference(conllu_file: str) -> Dict[str, List[Dict]]:
    sentences: Dict[str, List[Dict]] = defaultdict(list)
    current_sid: Optional[str] = None

    with open(conllu_file, 'r', encoding='utf-8') as fh:
        for raw_line in fh:
            line = raw_line.rstrip('\n')

            if '# sent_id' in line and '=' in line:
                current_sid = normalize_sent_id(line.split('=', 1)[1].strip())
                continue

            if line.startswith('#') or not line.strip():
                continue

            if current_sid is None:
                continue

            parts = line.split('\t')
            if len(parts) < 8:
                continue

            raw_id = parts[0].strip()
            if '-' in raw_id or '.' in raw_id:
                continue

            try:
                idx = int(raw_id)
            except ValueError:
                continue

            word   = parts[1].strip()
            pos    = parts[3].strip()
            try:
                head = int(parts[6].strip())
            except (ValueError, IndexError):
                head = 0
            deprel = parts[7].strip()

            if word:
                sentences[current_sid].append(
                    {'idx': idx, 'word': word, 'pos': pos,
                     'head': head, 'deprel': deprel}
                )

    for sid in sentences:
        sentences[sid].sort(key=lambda r: r['idx'])

    logging.info(f"Read {len(sentences)} sentences from: {conllu_file}")
    return dict(sentences)


def lcs_align(variant_words: List[str],
              ref_tokens: List[Dict]) -> List[Tuple[str, Optional[int]]]:
    ref_words = [t['word'] for t in ref_tokens]
    ref_idxs  = [t['idx']  for t in ref_tokens]
    n, m = len(variant_words), len(ref_words)

    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if variant_words[i - 1] == ref_words[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

    matched: Dict[int, int] = {}
    i, j = n, m
    while i > 0 and j > 0:
        if variant_words[i - 1] == ref_words[j - 1]:
            matched[i - 1] = ref_idxs[j - 1]
            i -= 1; j -= 1
        elif dp[i - 1][j] >= dp[i][j - 1]:
            i -= 1
        else:
            j -= 1

    return [(w, matched.get(pos)) for pos, w in enumerate(variant_words)]


def read_variant_csv(variant_csv: str,
                     sentences_by_sid: Dict[str, List[Dict]]
                     ) -> Dict[str, List[List[Tuple[str, Optional[int]]]]]:
    df = pd.read_csv(variant_csv, dtype=str, encoding='utf-8')
    df.columns = [c.strip() for c in df.columns]
    cols_upper = [c.upper() for c in df.columns]
    id_col   = df.columns[next((i for i, c in enumerate(cols_upper)
                                if c in ('ID', 'VARIANT_ID')), 0)]
    text_col = df.columns[next((i for i, c in enumerate(cols_upper)
                                if c in ('TEXT', 'SENTENCE', 'SENT')), 1)]

    variants: Dict[str, List[List[Tuple[str, Optional[int]]]]] = defaultdict(list)
    warned: set = set()

    for _, row in df.iterrows():
        var_id = str(row[id_col]).strip()
        text   = str(row[text_col]).strip()
        if not var_id or not text or var_id.lower() == 'nan':
            continue

        words = text.split()
        prefix, ref_id, _, _ = split_variant_id(var_id)
        if not prefix or ref_id == 9999:
            logging.warning(f"Cannot parse variant id '{var_id}'; skipping.")
            continue

        ref_sid  = canonical_ref_sid(prefix, ref_id)
        ref_rows = sentences_by_sid.get(ref_sid)

        if ref_rows:
            seq = lcs_align(words, ref_rows)
        else:
            if ref_sid not in warned:
                logging.warning(
                    f"Reference '{ref_sid}' not found (variant '{var_id}').")
                warned.add(ref_sid)
            seq = [(w, None) for w in words]

        variants[var_id].append(seq)

    logging.info(f"Read {len(variants)} variants from: {variant_csv}")
    return dict(variants)


def project_variant(ref_tokens: List[Dict],
                    variant_seq: List[Tuple[str, Optional[int]]],
                    sentence_id: str) -> List[Dict]:
    if not ref_tokens or not variant_seq:
        return []

    ref_by_idx: Dict[int, Dict] = {t['idx']: t for t in ref_tokens}

    word_to_ridxs: Dict[str, List[int]] = defaultdict(list)
    for t in ref_tokens:
        word_to_ridxs[t['word']].append(t['idx'])

    ref_to_vpos: Dict[int, int] = {}
    for vpos, (w, ridx) in enumerate(variant_seq, start=1):
        if ridx is not None and ridx not in ref_to_vpos:
            ref_to_vpos[ridx] = vpos

    out: List[Dict] = []
    for vpos, (w, ridx) in enumerate(variant_seq, start=1):
        if ridx is not None and ridx in ref_by_idx:
            ref_tok  = ref_by_idx[ridx]
            ref_head = ref_tok['head']
            new_head = ref_to_vpos.get(ref_head, 0) if ref_head != 0 else 0
            out.append({'idx': vpos, 'word': w,
                        'pos': ref_tok['pos'],
                        'head': new_head,
                        'deprel': ref_tok['deprel']})
        else:
            new_head = 0
            pos      = 'UNK'
            deprel   = 'dep'
            if w in word_to_ridxs:
                cand     = word_to_ridxs[w][0]
                ref_tok  = ref_by_idx[cand]
                ref_head = ref_tok['head']
                new_head = ref_to_vpos.get(ref_head, 0) if ref_head != 0 else 0
                pos      = ref_tok['pos']
                deprel   = ref_tok['deprel']
            out.append({'idx': vpos, 'word': w,
                        'pos': pos, 'head': new_head, 'deprel': deprel})

    return out


def write_conll_sentence(fh, tokens: List[Dict], sent_id: str) -> None:
    fh.write(f"# sent_id = {sent_id}\n")
    for t in tokens:
        fh.write(f"{t['idx']}\t{t['word']}\t{t['pos']}\t{t['head']}\t{t['deprel']}\n")
    fh.write('\n')


def generate_conll_output(conllu_file: str,
                          variant_csv: str,
                          ref_output_file: str,
                          var_output_file: str) -> None:
    sentences_by_sid = read_conllu_reference(conllu_file)
    variants         = read_variant_csv(variant_csv, sentences_by_sid)

    skip_counts: Dict[str, int] = {
        'unparseable_variant_id':  0,
        'missing_ref_sentence':    0,
        'empty_projected_sequence': 0,
        'no_sequence_for_variant': 0,
    }

    groups: Dict[Tuple[str, int], List[Tuple[str, int, bool]]] = defaultdict(list)
    for var_id in variants:
        prefix, ref_id, sub_id, is_novar = split_variant_id(var_id)
        if not prefix or ref_id == 9999:
            logging.warning(f"Skipping unparseable variant id: {var_id}")
            skip_counts['unparseable_variant_id'] += 1
            continue
        is_reference = is_novar or (sub_id == 0)
        groups[(prefix, ref_id)].append((var_id, sub_id, is_reference))

    written_refs = 0
    written_vars = 0

    os.makedirs(os.path.dirname(ref_output_file), exist_ok=True)
    os.makedirs(os.path.dirname(var_output_file), exist_ok=True)

    with open(ref_output_file, 'w', encoding='utf-8') as fh_ref, \
         open(var_output_file, 'w', encoding='utf-8') as fh_var:
        for (prefix, ref_id), items in sorted(
                groups.items(), key=lambda x: (x[0][0], x[0][1])):

            ref_sid    = canonical_ref_sid(prefix, ref_id)
            ref_tokens = sentences_by_sid.get(ref_sid)

            if not ref_tokens:
                logging.warning(
                    f"Reference sentence '{ref_sid}' not found; skipping group.")
                skip_counts['missing_ref_sentence'] += 1
                continue

            write_conll_sentence(fh_ref, ref_tokens, ref_sid)
            written_refs += 1

            for var_id, sub_id, is_ref in sorted(items, key=lambda t: t[1]):
                if is_ref:
                    continue   # .0 / -novar is the reference, written to the ref file
                seqs = variants.get(var_id)
                if not seqs:
                    logging.warning(f"No sequence for '{var_id}'; skipping.")
                    skip_counts['no_sequence_for_variant'] += 1
                    continue
                projected = project_variant(ref_tokens, seqs[0], var_id)
                if not projected:
                    logging.warning(
                        f"Empty projection for '{var_id}'; skipping.")
                    skip_counts['empty_projected_sequence'] += 1
                    continue

                write_conll_sentence(fh_var, projected, var_id)
                written_vars += 1

    total_skips = sum(skip_counts.values())
    logging.info(f"Wrote {written_refs} reference sentences to: {ref_output_file}")
    logging.info(f"Wrote {written_vars} variant sentences to: {var_output_file}")
    logging.info(f"Total skips: {total_skips}")
    for reason, n in skip_counts.items():
        if n:
            logging.info(f"  {reason}: {n}")


if __name__ == "__main__":
    conllu_file     = 'extracted_trees.conllu'
    variant_csv     = 'Qualitative Analysis/Mcnemar SPlit/both_wrong.csv'

    ref_output_file = 'Both_Wrong/reference_trees.csv'
    var_output_file = 'Both_Wrong/variant_trees.csv'

    generate_conll_output(conllu_file, variant_csv, ref_output_file, var_output_file)
