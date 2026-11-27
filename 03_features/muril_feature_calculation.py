import json
import pandas as pd
import numpy as np


def calculate_features(metrics_list):
    if not metrics_list:
        return {
            "Total Surprisal (Sum)": 0,
            "Max Surprisal (Max)": 0,
            "Std Dev": 0,
            "Mean Surprisal": 0,
            "Mean_Q1": 0,
            "Max_2": 0,
            "Max_3": 0,
            "Max_Adj_Sum": 0,
            "Max_Norm_Score": 0,
            "Peak_ZScore": 0
        }

    scores = np.array([m.get("score", 0) for m in metrics_list], dtype=float)
    counts = np.array([m.get("count", 1) for m in metrics_list], dtype=float)

    n = len(scores)

    total_surprisal = np.sum(scores)
    max_surprisal = np.max(scores)
    mean_surprisal = np.mean(scores)
    std_dev = np.std(scores)

    scores_sorted = np.sort(scores)[::-1]

    q1_count = max(1, int(np.ceil(n * 0.25)))
    mean_q1 = np.mean(scores_sorted[:q1_count])

    max_2 = scores_sorted[1] if n > 1 else 0
    max_3 = scores_sorted[2] if n > 2 else 0

    if n > 1:
        adjacent_sums = scores[:-1] + scores[1:]
        max_adj_sum = np.max(adjacent_sums)
    else:
        max_adj_sum = max_surprisal

    epsilon = 1e-8
    norm_scores = scores / (counts + epsilon)
    max_norm_score = np.max(norm_scores)

    peak_zscore = (max_surprisal - mean_surprisal) / std_dev if std_dev > 0 else 0

    return {
        "Total Surprisal (Sum)": float(total_surprisal),
        "Max Surprisal (Max)": float(max_surprisal),
        "Std Dev": float(std_dev),
        "Mean Surprisal": float(mean_surprisal),
        "Mean_Q1": float(mean_q1),
        "Max_2": float(max_2),
        "Max_3": float(max_3),
        "Max_Adj_Sum": float(max_adj_sum),
        "Max_Norm_Score": float(max_norm_score),
        "Peak_ZScore": float(peak_zscore)
    }


input_file = "Muril_Clean_Surprisal.json"

print(f"Loading {input_file}...")

try:
    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)

except json.JSONDecodeError:
    print("Standard JSON load failed. Attempting JSON Lines load...")
    data = {}
    with open(input_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    data.update(json.loads(line))
                except json.JSONDecodeError:
                    continue

rows = []

if isinstance(data, dict):

    for group_id, content in data.items():

        if "reference" in content and "metrics" in content["reference"]:
            ref_metrics = content["reference"]["metrics"]
            ref_features = calculate_features(ref_metrics)
            ref_features["Sentence ID"] = f"{group_id}.0"
            rows.append(ref_features)

        if "variants" in content:
            for i, variant in enumerate(content["variants"]):
                if "metrics" in variant:
                    var_metrics = variant["metrics"]
                    var_features = calculate_features(var_metrics)
                    var_features["Sentence ID"] = f"{group_id}.{i+1}"
                    rows.append(var_features)

else:
    print("Error: JSON structure is not a dictionary.")

df = pd.DataFrame(rows)

if not df.empty:

    columns_order = [
        "Sentence ID",
        "Total Surprisal (Sum)",
        "Max Surprisal (Max)",
        "Std Dev",
        "Mean Surprisal",
        "Mean_Q1",
        "Max_2",
        "Max_3",
        "Max_Adj_Sum",
        "Max_Norm_Score",
        "Peak_ZScore"
    ]

    df = df[columns_order]

    output_file = "joachims_transformed.csv"
    df.to_csv(output_file, index=False)

    print(f"✅ Success! Saved {len(df)} rows to {output_file}")
    print(df.head())

else:
    print("No data processed. Check JSON structure.")
