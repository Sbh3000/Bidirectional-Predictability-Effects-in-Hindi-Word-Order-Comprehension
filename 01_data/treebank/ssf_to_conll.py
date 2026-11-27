import json
import re

INPUT_JSON_PATH = r"extracted_trees.json"
OUTPUT_CONLL_PATH = r"extracted_trees.conllu"


def extract_attribute(tag_string, attr_name):
    pattern = rf"{attr_name}=['\"]([^'\"]*)['\"]"
    match = re.search(pattern, tag_string, re.IGNORECASE)
    return match.group(1) if match else ''

def ssf_to_conllu_ltrc(ssf_text, sent_id):
    lines = ssf_text.strip().split('\n')

    tokens = []
    name_to_id = {}
    chunk_to_head = {}

    current_chunk_name = None
    flat_id = 1

    for line in lines:
        line = line.strip()
        if not line or line.startswith('<Sentence') or line.startswith('</Sentence'):
            continue

        parts = line.split('\t')

        if len(parts) >= 3 and parts[1] == '((':
            fs_data = parts[3] if len(parts) > 3 else ''
            current_chunk_name = extract_attribute(fs_data, 'name')
            continue
        elif len(parts) >= 2 and parts[1] == '))':
            current_chunk_name = None
            continue

        if len(parts) >= 3 and parts[1] not in ['((', '))']:
            form = parts[1]
            pos = parts[2]
            fs_data = parts[3] if len(parts) > 3 else ''

            name = extract_attribute(fs_data, 'name')
            drel = extract_attribute(fs_data, 'drel')

            if not drel:
                drel = extract_attribute(fs_data, 'dmrel')

            # af format: lemma,cat,gen,num,pers,case,vib,tam
            af = extract_attribute(fs_data, 'af')
            lemma = '_'
            feats_list = []

            if af:
                af_parts = af.split(',')
                if len(af_parts) >= 8:
                    lemma = af_parts[0] if af_parts[0] else '_'
                    cat = af_parts[1] if af_parts[1] else '-'
                    gen = af_parts[2] if af_parts[2] else '-'
                    num = af_parts[3] if af_parts[3] else '-'
                    pers = af_parts[4] if af_parts[4] else '-'
                    case = af_parts[5] if af_parts[5] else '-'
                    vib = af_parts[6] if af_parts[6] else '-'
                    tam = af_parts[7] if af_parts[7] else '-'

                    feats_list = [
                        f"cat-{cat}", f"gen-{gen}", f"num-{num}", f"pers-{pers}",
                        f"case-{case}", f"vib-{vib}", f"tam-{tam}"
                    ]

            chunkId = extract_attribute(fs_data, 'chunkId')
            if chunkId: feats_list.append(f"chunkId-{chunkId}")

            chunkType = extract_attribute(fs_data, 'chunkType')
            if chunkType: feats_list.append(f"chunkType-{chunkType}")

            stype = extract_attribute(fs_data, 'stype')
            if stype: feats_list.append(f"stype-{stype}")

            voicetype = extract_attribute(fs_data, 'voicetype')
            if voicetype: feats_list.append(f"voicetype-{voicetype}")

            feats_str = '|'.join(feats_list) if feats_list else '_'

            tokens.append({
                'id': flat_id,
                'form': form,
                'lemma': lemma,
                'upos': pos,
                'xpos': pos,
                'feats': feats_str,
                'drel_raw': drel,
                'name': name,
                'chunk_name': current_chunk_name
            })

            if name:
                name_to_id[name] = flat_id

            if current_chunk_name and current_chunk_name not in chunk_to_head:
                chunk_to_head[current_chunk_name] = flat_id

            flat_id += 1

    for token in tokens:
        head_id = 0
        deprel = 'root'

        if token['drel_raw']:
            if ':' in token['drel_raw']:
                rel, target = token['drel_raw'].split(':', 1)
                deprel = rel

                if target in name_to_id:
                    head_id = name_to_id[target]
                elif target in chunk_to_head:
                    head_id = chunk_to_head[target]
            else:
                deprel = token['drel_raw']
        else:
            if token['upos'] == 'SYM' or token['form'] in ['।', '?']:
                deprel = 'rsym'
            elif token['chunk_name'] and token['id'] != chunk_to_head.get(token['chunk_name']):
                head_id = chunk_to_head.get(token['chunk_name'], 0)
                deprel = 'lwg__psp' if token['upos'] == 'PSP' else 'lwg__ext'

        token['head'] = head_id
        token['deprel'] = deprel

    conll_lines = [f"# sent_id = {sent_id}"]
    for t in tokens:
        line = f"{t['id']}\t{t['form']}\t{t['lemma']}\t{t['upos']}\t{t['xpos']}\t{t['feats']}\t{t['head']}\t{t['deprel']}\t_\t_"
        conll_lines.append(line)

    return '\n'.join(conll_lines) + '\n\n'

def main():
    print(f"Reading SSF trees from {INPUT_JSON_PATH}...")

    with open(INPUT_JSON_PATH, 'r', encoding='utf-8') as f:
        trees_dict = json.load(f)

    conll_output = []

    for sent_id, ssf_content in trees_dict.items():
        try:
            conll_string = ssf_to_conllu_ltrc(ssf_content, sent_id)
            conll_output.append(conll_string)
        except Exception as e:
            print(f"Warning: Could not parse tree {sent_id}. Error: {e}")

    print(f"Writing {len(conll_output)} LTRC-formatted CoNLL trees to {OUTPUT_CONLL_PATH}...")
    with open(OUTPUT_CONLL_PATH, 'w', encoding='utf-8') as f:
        f.writelines(conll_output)

    print("Conversion Complete!")

if __name__ == "__main__":
    main()
