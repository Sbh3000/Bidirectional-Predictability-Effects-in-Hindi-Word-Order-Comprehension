import json
import csv
import statistics
import sys

try:
    from tqdm import tqdm
except ImportError:
    print("tqdm not installed. Running 'pip install tqdm' makes the progress bar prettier!")
    def tqdm(iterable, **kwargs): return iterable

input_filename = 'Muril_Clean_Surprisal.json'
output_filename = 'Muril_surprisal_analysis.csv'

data = {}
print(f"Reading from {input_filename}...")

try:
    with open(input_filename, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):

            if line_num % 1000 == 0:
                print(f"Loading line {line_num}...", end='\r')

            line = line.strip()
            if line:
                try:
                    chunk = json.loads(line)
                    data.update(chunk)
                except json.JSONDecodeError as e:
                    print(" " * 50, end='\r')
                    print(f"Warning: Skipping invalid JSON on line {line_num}: {e}")

    print(f"Loading complete. Found {len(data)} items.        ")

except FileNotFoundError:
    print(f"Error: The file '{input_filename}' was not found.")
    sys.exit()

def calculate_metrics(metrics_list):
    scores = [item['score'] for item in metrics_list]

    if not scores:
        return 0.0, 0.0, 0.0, 0.0

    total_surprisal = sum(scores)
    max_surprisal = max(scores)
    mean_surprisal = total_surprisal / len(scores)

    if len(scores) > 1:
        std_dev = statistics.stdev(scores)
    else:
        std_dev = 0.0

    return total_surprisal, max_surprisal, std_dev, mean_surprisal

rows = []
headers = [
    "Sentence ID",
    "Type",
    "Total Surprisal (Sum)",
    "Max Surprisal (Max)",
    "Std Dev",
    "Mean Surprisal",
    "Text"
]

if not data:
    print("No data loaded. Please check your JSON file content.")
else:
    for base_id, content in tqdm(data.items(), desc="Processing", unit=" item"):

        ref_data = content.get('reference', {})
        ref_metrics = ref_data.get('metrics', [])
        ref_text = ref_data.get('text', "")

        t_sum, t_max, t_std, t_mean = calculate_metrics(ref_metrics)

        ref_id = f"{base_id}.0"

        rows.append([
            ref_id,
            "Reference",
            round(t_sum, 4),
            round(t_max, 4),
            round(t_std, 4),
            round(t_mean, 4),
            ref_text
        ])

        variants = content.get('variants', [])

        for index, variant in enumerate(variants, start=1):
            var_metrics = variant.get('metrics', [])
            var_text = variant.get('text', "")

            v_sum, v_max, v_std, v_mean = calculate_metrics(var_metrics)

            var_id = f"{base_id}.{index}"

            rows.append([
                var_id,
                "Variant",
                round(v_sum, 4),
                round(v_max, 4),
                round(v_std, 4),
                round(v_mean, 4),
                var_text
            ])

    print("Writing to CSV...")
    try:
        with open(output_filename, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            writer.writerows(rows)
        print(f"Success! Processed {len(data)} items.")
        print(f"Output saved to: {output_filename}")

    except PermissionError:
        print(f"Error: Could not write to '{output_filename}'. Please close the file if it is open in Excel.")
