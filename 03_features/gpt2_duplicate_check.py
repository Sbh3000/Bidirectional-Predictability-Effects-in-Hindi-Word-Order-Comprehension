import json
import os


def normalize_dict(d):
    return tuple(sorted(d.items()))


def load_json_safely(filename):
    encodings = ['utf-8', 'utf-16', 'latin-1']

    for enc in encodings:
        try:
            with open(filename, 'r', encoding=enc) as f:
                first_char = f.read(1)
                f.seek(0)

                if first_char == '{':
                    print(f"Detected FULL JSON file (encoding={enc})")
                    return json.load(f), "json"

                else:
                    print(f"Detected JSONL file (encoding={enc})")
                    data = {}
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        entry = json.loads(line)
                        data.update(entry)
                    return data, "jsonl"

        except Exception:
            continue

    raise Exception("❌ Could not decode file with common encodings.")


def check_duplicates(filename):
    if not os.path.exists(filename):
        print("❌ File not found.")
        return

    data, file_type = load_json_safely(filename)

    print(f"\nTotal entries loaded: {len(data)}\n")

    ref_tracker = {}
    duplicate_refs = []
    duplicate_variants = []
    backup_count = 0

    for entry_id, value in data.items():
        if "~" in entry_id:
            backup_count += 1

        ref_dict = value.get("reference", {})
        normalized_ref = normalize_dict(ref_dict)

        if normalized_ref in ref_tracker:
            ref_tracker[normalized_ref].append(entry_id)
            if len(ref_tracker[normalized_ref]) == 2:
                duplicate_refs.append(normalized_ref)
        else:
            ref_tracker[normalized_ref] = [entry_id]

        variants = value.get("variants", [])
        seen_variants = set()

        for i, variant in enumerate(variants):
            normalized_variant = normalize_dict(variant)

            if normalized_variant in seen_variants:
                duplicate_variants.append((entry_id, i))
            else:
                seen_variants.add(normalized_variant)

    print("---- ANALYSIS REPORT ----\n")

    print(f"Backup IDs (~): {backup_count}")

    if duplicate_refs:
        print(f"\n❌ Duplicate references found: {len(duplicate_refs)}")
        for ref in duplicate_refs[:5]:
            print("IDs:", ref_tracker[ref])
        if len(duplicate_refs) > 5:
            print("... truncated ...")
    else:
        print("\n✅ No duplicate references found.")

    if duplicate_variants:
        print(f"\n❌ Duplicate variants found: {len(duplicate_variants)}")
        print("Example:", duplicate_variants[:5])
    else:
        print("\n✅ No duplicate variants found.")


def clean_file(input_file, output_file):
    data, file_type = load_json_safely(input_file)

    seen_refs = set()
    cleaned_data = {}

    removed_backups = 0
    removed_duplicates = 0
    removed_variant_duplicates = 0

    for entry_id, value in data.items():
        if "~" in entry_id:
            removed_backups += 1
            continue

        ref_dict = value.get("reference", {})
        normalized_ref = normalize_dict(ref_dict)

        if normalized_ref in seen_refs:
            removed_duplicates += 1
            continue

        seen_refs.add(normalized_ref)

        unique_variants = []
        seen_variants = set()

        for variant in value.get("variants", []):
            normalized_variant = normalize_dict(variant)

            if normalized_variant not in seen_variants:
                seen_variants.add(normalized_variant)
                unique_variants.append(variant)
            else:
                removed_variant_duplicates += 1

        value["variants"] = unique_variants
        cleaned_data[entry_id] = value

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(cleaned_data, f, ensure_ascii=False, indent=2)

    print("\n---- CLEANING COMPLETE ----\n")
    print("Backup IDs removed:", removed_backups)
    print("Duplicate references removed:", removed_duplicates)
    print("Duplicate variants removed:", removed_variant_duplicates)
    print("Final entries saved:", len(cleaned_data))


if __name__ == "__main__":
    input_filename = "GPT2_surprisal.json"
    output_filename = "GPT2_without_duplicates_surprisal.json"

    check_duplicates(input_filename)
    clean_file(input_filename, output_filename)


import json
import os


def normalize_dict(d):
    return tuple(sorted(d.items()))


def load_json_safely(filename):
    encodings = ['utf-8', 'utf-16', 'latin-1']

    for enc in encodings:
        try:
            with open(filename, 'r', encoding=enc) as f:
                first_char = f.read(1)
                f.seek(0)

                if first_char == '{':
                    print(f"Detected FULL JSON file (encoding={enc})")
                    return json.load(f), "json"

                else:
                    print(f"Detected JSONL file (encoding={enc})")
                    data = {}
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        entry = json.loads(line)
                        data.update(entry)
                    return data, "jsonl"

        except Exception:
            continue

    raise Exception("❌ Could not decode file with common encodings.")


def check_duplicates(filename):
    if not os.path.exists(filename):
        print("❌ File not found.")
        return

    data, file_type = load_json_safely(filename)

    print(f"\nTotal entries loaded: {len(data)}\n")

    ref_tracker = {}
    duplicate_refs = []
    duplicate_variants = []
    identical_to_reference = 0
    backup_count = 0

    for entry_id, value in data.items():
        if "~" in entry_id:
            backup_count += 1

        ref_dict = value.get("reference", {})
        normalized_ref = normalize_dict(ref_dict)

        if normalized_ref in ref_tracker:
            ref_tracker[normalized_ref].append(entry_id)
            if len(ref_tracker[normalized_ref]) == 2:
                duplicate_refs.append(normalized_ref)
        else:
            ref_tracker[normalized_ref] = [entry_id]

        variants = value.get("variants", [])
        seen_variants = set()

        for variant in variants:
            normalized_variant = normalize_dict(variant)

            if normalized_variant == normalized_ref:
                identical_to_reference += 1

            if normalized_variant in seen_variants:
                duplicate_variants.append(entry_id)
            else:
                seen_variants.add(normalized_variant)

    print("---- ANALYSIS REPORT ----\n")
    print("Backup IDs (~):", backup_count)
    print("Duplicate references:", len(duplicate_refs))
    print("Duplicate variants:", len(duplicate_variants))
    print("Variants identical to reference:", identical_to_reference)


def clean_file(input_file, output_file):
    if not os.path.exists(input_file):
        print("❌ File not found.")
        return

    data, file_type = load_json_safely(input_file)

    seen_refs = set()
    cleaned_data = {}

    removed_backups = 0
    removed_duplicate_refs = 0
    removed_duplicate_variants = 0
    removed_identical_variants = 0
    removed_empty_references = 0

    for entry_id, value in data.items():
        if "~" in entry_id:
            removed_backups += 1
            continue

        ref_dict = value.get("reference", {})
        normalized_ref = normalize_dict(ref_dict)

        if normalized_ref in seen_refs:
            removed_duplicate_refs += 1
            continue

        seen_refs.add(normalized_ref)

        unique_variants = []
        seen_variants = set()

        for variant in value.get("variants", []):
            normalized_variant = normalize_dict(variant)

            if normalized_variant == normalized_ref:
                removed_identical_variants += 1
                continue

            if normalized_variant not in seen_variants:
                seen_variants.add(normalized_variant)
                unique_variants.append(variant)
            else:
                removed_duplicate_variants += 1

        if len(unique_variants) == 0:
            removed_empty_references += 1
            continue

        value["variants"] = unique_variants
        cleaned_data[entry_id] = value

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(cleaned_data, f, ensure_ascii=False, indent=2)

    print("\n---- CLEANING COMPLETE ----\n")
    print("Backup IDs removed:", removed_backups)
    print("Duplicate references removed:", removed_duplicate_refs)
    print("Variants identical to reference removed:", removed_identical_variants)
    print("Duplicate variants removed:", removed_duplicate_variants)
    print("References removed (0 variants left):", removed_empty_references)
    print("Final entries saved:", len(cleaned_data))


if __name__ == "__main__":
    input_filename = "GPT2_without_duplicates_surprisal.json"
    output_filename = "xyz.json"

    print("\n🔎 Checking file...")
    check_duplicates(input_filename)

    print("\n🧹 Cleaning file...")
    clean_file(input_filename, output_filename)

    print("\n✅ Done.")
