import json
import os

def check_jsonl_duplicates(file_path):
    if not os.path.exists(file_path):
        print(f"❌ Error: The file '{file_path}' was not found.")
        return

    ref_tracker = {}
    duplicate_refs = []
    duplicate_variants = []
    entry_count = 0

    print(f"📂 Processing '{file_path}'...")

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line_number, line in enumerate(f, start=1):
                line = line.strip()
                if not line: continue

                try:
                    entry = json.loads(line)
                    entry_count += 1

                    for key, value in entry.items():

                        ref_obj = value.get('reference', {})
                        ref_text = ref_obj.get('text', "").strip()

                        if ref_text:
                            if ref_text in ref_tracker:
                                ref_tracker[ref_text].append(key)
                                if len(ref_tracker[ref_text]) == 2:
                                    duplicate_refs.append(ref_text)
                            else:
                                ref_tracker[ref_text] = [key]

                        variants = value.get('variants', [])
                        seen_variants_in_id = set()

                        for i, variant in enumerate(variants):
                            var_text = variant.get('text', "").strip()

                            if var_text:
                                if var_text in seen_variants_in_id:
                                    duplicate_variants.append({
                                        "id": key,
                                        "variant_text": var_text,
                                        "index": i
                                    })
                                else:
                                    seen_variants_in_id.add(var_text)

                except json.JSONDecodeError as e:
                    print(f"⚠️ Warning: Skipped invalid JSON on line {line_number}: {e}")

    except Exception as e:
        print(f"❌ Error reading file: {e}")
        return

    print(f"\n✅ Finished processing {entry_count} entries.\n")
    print("--- Analysis Report ---")

    if duplicate_refs:
        print(f"❌ Found {len(duplicate_refs)} distinct references that appear multiple times:")
        for ref in duplicate_refs:
            ids = ref_tracker[ref]
            print(f"  • Ref: '{ref[:50]}...' found in IDs: {ids}")
    else:
        print("✅ No duplicate references found across IDs.")

    if duplicate_variants:
        print(f"\n❌ Found {len(duplicate_variants)} duplicate variants within specific IDs:")
        for d in duplicate_variants:
            print(f"  • ID: {d['id']} | Duplicate Variant at index {d['index']}: '{d['variant_text'][:50]}...'")
    else:
        print("✅ No duplicate variants found within any ID.")

input_filename = 'Muril_Clean_Surprisal.json'
check_jsonl_duplicates(input_filename)


import json

file_path = 'Muril_Clean_Surprisal.json'

def count_backups(filename):
    backup_count = 0
    total_count = 0

    try:
        with open(filename, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                total_count += 1
                try:
                    entry = json.loads(line)
                    entry_id = next(iter(entry))

                    if '~' in entry_id:
                        backup_count += 1

                except (json.JSONDecodeError, StopIteration):
                    continue

        print(f"File Analysis for: {filename}")
        print(f"---------------------------")
        print(f"Total entries processed: {total_count}")
        print(f"Backup-type entries (~): {backup_count}")

    except FileNotFoundError:
        print(f"Error: The file '{filename}' was not found.")

if __name__ == "__main__":
    count_backups(file_path)


import json

input_file = 'filtered_sentences.json'
output_file = 'data_final_clean.json'

def final_clean():
    seen_texts = set()
    unique_entries = []

    backup_removed = 0
    content_duplicates_removed = 0

    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line: continue

            try:
                entry = json.loads(line)
                entry_id = next(iter(entry))
                ref_text = entry[entry_id]['reference']['text'].strip()

                if '~' in entry_id:
                    backup_removed += 1
                    continue

                if ref_text in seen_texts:
                    content_duplicates_removed += 1
                    continue

                seen_texts.add(ref_text)
                unique_entries.append(entry)

            except:
                continue

    with open(output_file, 'w', encoding='utf-8') as f_out:
        for entry in unique_entries:
            f_out.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"--- Final Cleanup Results ---")
    print(f"Backup IDs removed: {backup_removed}")
    print(f"Repeat sentences removed: {content_duplicates_removed}")
    print(f"Total unique entries saved: {len(unique_entries)}")

if __name__ == "__main__":
    final_clean()
