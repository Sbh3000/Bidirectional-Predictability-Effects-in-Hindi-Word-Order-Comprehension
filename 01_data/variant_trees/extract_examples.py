import os
import csv
from collections import defaultdict

def extract_sentences(filepath):
    sentences = {}
    current_sid = None
    current_tokens = []

    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            if line.startswith('# sent_id'):
                if current_sid and current_tokens:
                    sentences[current_sid] = current_tokens
                current_sid = line.split('=')[1].strip().rstrip(',')
                current_tokens = []
                continue

            if line.startswith('#'):
                continue

            parts = line.split()
            if len(parts) >= 5:
                try:
                    current_tokens.append({
                        'id': int(parts[0]),
                        'word': parts[1],
                        'deprel': parts[-1].rstrip(',')
                    })
                except ValueError:
                    continue

    if current_sid and current_tokens:
        sentences[current_sid] = current_tokens

    return sentences

def get_word_order(tokens):
    elems = {}
    for t in tokens:
        d = t['deprel']
        if d == 'k1'   and 'S' not in elems: elems['S'] = t['id']
        elif d == 'k2' and 'O' not in elems: elems['O'] = t['id']
        elif d == 'root' and 'V' not in elems: elems['V'] = t['id']

    if not elems:
        return 'UNKNOWN'
    return ''.join(k for k, _ in sorted(elems.items(), key=lambda x: x[1]))

def reconstruct_text(tokens):
    sorted_tokens = sorted(tokens, key=lambda x: x['id'])
    return " ".join([t['word'] for t in sorted_tokens])

def base_id(sid):
    return sid.rsplit('.', 1)[0] if '.' in sid else sid

def main():
    REF_FILE = 'reference_trees.csv'
    VAR_FILE = 'variant_trees.csv'
    OUTPUT_CSV = 'non_canonical_pairs.csv'

    print("Reading References...")
    refs = extract_sentences(REF_FILE)
    print("Reading Variants...")
    vars_ = extract_sentences(VAR_FILE)

    target_refs = {}
    for sid, tokens in refs.items():
        order = get_word_order(tokens)
        if order in ['OSV', 'OVS']:
            target_refs[base_id(sid)] = {
                'ref_id': sid,
                'order': order,
                'text': reconstruct_text(tokens)
            }

    print(f"Found {len(target_refs)} OSV/OVS base references. Mapping variants...")

    paired_data = []
    for var_sid, tokens in vars_.items():
        bid = base_id(var_sid)
        if bid in target_refs:
            ref_info = target_refs[bid]
            var_order = get_word_order(tokens)
            var_text = reconstruct_text(tokens)

            paired_data.append([
                bid,
                ref_info['ref_id'], ref_info['order'], ref_info['text'],
                var_sid, var_order, var_text
            ])

    print(f"Exporting {len(paired_data)} paired sentences to {OUTPUT_CSV}...")
    with open(OUTPUT_CSV, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['Base_ID', 'Ref_ID', 'Ref_Order', 'Ref_Text', 'Var_ID', 'Var_Order', 'Var_Text'])
        writer.writerows(paired_data)

    print("Success!")

if __name__ == '__main__':
    main()
