import re
from collections import defaultdict

def read_conll_trees(filepath):
    sentences = defaultdict(list)
    current_sid = None

    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            if line.startswith('# sent_id'):
                current_sid = line.split('=')[1].strip()
                continue

            if line.startswith('#'):
                continue

            parts = line.split()
            # 5-column variant-tree format: DEPREL is the last field, not column 8
            if len(parts) >= 5:
                try:
                    tok_id = int(parts[0])
                    deprel = parts[-1]
                    sentences[current_sid].append({
                        'id': tok_id,
                        'deprel': deprel
                    })
                except ValueError:
                    continue

    return sentences

def get_word_order(sentence_tokens):
    elements = {}

    for token in sentence_tokens:
        dep = token['deprel']
        if dep == 'k1' and 'S' not in elements:
            elements['S'] = token['id']
        elif dep == 'k2' and 'O' not in elements:
            elements['O'] = token['id']
        elif dep == 'root' and 'V' not in elements:
            elements['V'] = token['id']

    if not elements:
        return "UNKNOWN"

    sorted_elements = sorted(elements.items(), key=lambda x: x[1])

    word_order = "".join([item[0] for item in sorted_elements])
    return word_order

def get_base_id(sent_id):
    if '.' in sent_id:
        return sent_id.rsplit('.', 1)[0]
    return sent_id

def analyze_word_order_shifts(ref_file, var_file):
    print(f"Reading references from: {ref_file}")
    ref_sentences = read_conll_trees(ref_file)

    print(f"Reading variants from: {var_file}")
    var_sentences = read_conll_trees(var_file)

    ref_orders = {}
    for sent_id, tokens in ref_sentences.items():
        base_id = get_base_id(sent_id)
        ref_orders[base_id] = get_word_order(tokens)

    transitions = defaultdict(lambda: defaultdict(int))

    unmatched_variants = 0
    for sent_id, tokens in var_sentences.items():
        base_id = get_base_id(sent_id)
        var_order = get_word_order(tokens)

        ref_order = ref_orders.get(base_id)

        if ref_order:
            transitions[ref_order][var_order] += 1
        else:
            unmatched_variants += 1

    if unmatched_variants > 0:
        print(f"\nWarning: Found {unmatched_variants} variants that did not have a matching reference ID.")

    return transitions

if __name__ == "__main__":
    REF_FILE = 'reference_trees.csv'
    VAR_FILE = 'variant_trees.csv'

    try:
        results = analyze_word_order_shifts(REF_FILE, VAR_FILE)

        print("\n=== Word Order Transition Matrix ===\n")

        for ref_order, var_counts in sorted(results.items()):
            print(f"Reference Order: [{ref_order}]")
            total_variants = sum(var_counts.values())
            print(f"  Total Variants generated from [{ref_order}]: {total_variants}")

            for var_order, count in sorted(var_counts.items(), key=lambda x: x[1], reverse=True):
                print(f"    -> Shifted to [{var_order}]: {count} times")
            print("-" * 40)

    except FileNotFoundError as e:
        print(f"\nFile error: {e}")
        print("Please ensure the paths to your reference and variant CoNLL files are correct.")


import re
from collections import defaultdict

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False

def read_conll_trees(filepath):
    sentences = defaultdict(list)
    current_sid = None
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith('# sent_id'):
                current_sid = line.split('=')[1].strip()
                continue
            if line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) >= 5:
                try:
                    sentences[current_sid].append(
                        {'id': int(parts[0]), 'deprel': parts[-1]}
                    )
                except ValueError:
                    continue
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

def base_id(sid):
    return sid.rsplit('.', 1)[0] if '.' in sid else sid

def analyze(ref_file, var_file):
    refs = read_conll_trees(ref_file)
    vars_ = read_conll_trees(var_file)

    ref_orders = {base_id(sid): get_word_order(toks) for sid, toks in refs.items()}

    trans = defaultdict(lambda: defaultdict(int))
    unmatched = 0
    for sid, toks in vars_.items():
        bid = base_id(sid)
        vo  = get_word_order(toks)
        ro  = ref_orders.get(bid)
        if ro: trans[ro][vo] += 1
        else:  unmatched += 1

    return trans, len(refs), len(vars_), unmatched

SEP  = '─' * 72
THIN = '·' * 72

def print_report(trans, total_refs, total_vars, unmatched):
    all_refs = sorted(trans.keys())
    all_vars = sorted({v for counts in trans.values() for v in counts})

    um_note = f'  ·  {unmatched} unmatched' if unmatched else ''
    print(f'\n{SEP}')
    print(f'  WORD ORDER TRANSITIONS'
          f'   {total_refs} refs  ·  {total_vars} variants{um_note}')
    print(SEP)

    row_totals = {r: sum(trans[r].values()) for r in all_refs}

    def cell(r, v):
        n = trans[r].get(v, 0)
        if n == 0: return '—'
        return f'{n} {100*n/row_totals[r]:.0f}%'

    if HAS_PANDAS:
        data = {r: {v: cell(r, v) for v in all_vars} for r in all_refs}
        df = pd.DataFrame(data).T
        df.index.name = 'Ref \\ Var'
        df['Total'] = [f"{row_totals[r]:,}" for r in all_refs]
        print(df.to_string())
    else:
        cw = 11
        lw = 10
        header = f"  {'Ref\\Var':<{lw}}" + ''.join(f'{v:^{cw}}' for v in all_vars) + f"{'Total':>{cw}}"
        print(header)
        print(THIN)
        for r in all_refs:
            row = f"  {r:<{lw}}" + ''.join(f'{cell(r,v):^{cw}}' for v in all_vars) + f"{row_totals[r]:>{cw},}"
            print(row)
        print(THIN)
        col_tots = {v: sum(trans[r].get(v,0) for r in all_refs) for v in all_vars}
        grand = sum(row_totals.values())
        foot = f"  {'Total':<{lw}}" + ''.join(f'{col_tots[v]:^{cw},}' for v in all_vars) + f"{grand:>{cw},}"
        print(foot)

    print(f'\n{SEP}')
    print(f'  {"Order":<10} {"Retained":>10}   Shifts (count only, highest first)')
    print(SEP)

    def retention(r):
        t = row_totals[r]
        return trans[r].get(r, 0) / t if t else 1.0

    for r in sorted(all_refs, key=retention, reverse=True):
        total = row_totals[r]
        same  = trans[r].get(r, 0)
        pct   = 100 * same / total if total else 0
        shifts = sorted(
            [(v, c) for v, c in trans[r].items() if v != r],
            key=lambda x: x[1], reverse=True
        )
        shift_str = '  '.join(f'{v} {c}' for v, c in shifts) if shifts else 'no shifts'
        print(f'  {r:<10} {same:>5}/{total:<6} {pct:5.1f}%   {shift_str}')

    print(SEP + '\n')

if __name__ == '__main__':
    REF_FILE = 'reference_trees.csv'
    VAR_FILE = 'variant_trees.csv'
    try:
        trans, total_refs, total_vars, unmatched = analyze(REF_FILE, VAR_FILE)
        print_report(trans, total_refs, total_vars, unmatched)
    except FileNotFoundError as e:
        print(f'File not found: {e}')
