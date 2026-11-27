import csv
import os
import re
import json
from collections import defaultdict

CSV_DIR = "Qualitative Analysis/Mcnemar SPlit"

CSV_FILES = [
    'model1_correct_model2_wrong.csv',
    'model1_wrong_model2_correct.csv',
    'both_wrong.csv'
]

SSF_DIR_PATH = "Qualitative Analysis/HDTB/HDTB_pre_release_version-0.05/HDTB_pre_release_version-0.05/IntraChunk/SSF"

OUTPUT_JSON_PATH = r"extracted_trees.json"


def main():
    file_tasks = defaultdict(set)
    total_targets = 0

    for csv_file in CSV_FILES:
        csv_path = os.path.join(CSV_DIR, csv_file)
        print(f"Reading CSV file: {csv_path}")

        try:
            with open(csv_path, mode='r', encoding='utf-8') as csvfile:
                reader = csv.DictReader(csvfile)
                for row in reader:
                    full_id = row['ID'].strip()

                    # ID format: {filename}__{sentence_id}.{variant}
                    if '__' in full_id:
                        file_part, sentence_info = full_id.split('__')
                        sent_id = sentence_info.split('.')[0]

                        file_tasks[file_part].add(sent_id)
                        total_targets += 1
        except FileNotFoundError:
            print(f"  -> WARNING: Could not find {csv_file} in {CSV_DIR}")
        except Exception as e:
            print(f"  -> ERROR reading {csv_file}: {e}")

    unique_base_ids = sum(len(ids) for ids in file_tasks.values())
    print(f"\nFinished reading CSVs. Found {total_targets} total rows, translating to {unique_base_ids} unique base trees to extract.")

    trees_dict = {}
    sentence_pattern = re.compile(r"<Sentence id=['\"](.*?)['\"]>(.*?)</Sentence>", re.DOTALL | re.IGNORECASE)

    print(f"\nSearching for trees in: {SSF_DIR_PATH}")

    for root, dirs, ssf_files in os.walk(SSF_DIR_PATH):
        for file in ssf_files:
            file_base_name = os.path.splitext(file)[0]

            if file_base_name in file_tasks:
                file_path = os.path.join(root, file)
                target_sent_ids = file_tasks[file_base_name]

                try:
                    with open(file_path, mode='r', encoding='utf-8') as f:
                        content = f.read()

                    matches = sentence_pattern.findall(content)

                    for sent_id, sent_content in matches:
                        if sent_id in target_sent_ids:
                            composite_key = f"{file_base_name}__{sent_id}"

                            trees_dict[composite_key] = f"<Sentence id='{sent_id}'>\n{sent_content.strip()}\n</Sentence>"

                            target_sent_ids.remove(sent_id)

                except UnicodeDecodeError:
                    pass
                except Exception as e:
                    print(f"Error reading {file_path}: {e}")

    print(f"\nSaving {len(trees_dict)} extracted trees to {OUTPUT_JSON_PATH}...")

    with open(OUTPUT_JSON_PATH, mode='w', encoding='utf-8') as json_file:
        json.dump(trees_dict, json_file, ensure_ascii=False, indent=4)

    print("Extraction Complete!")

if __name__ == "__main__":
    main()
