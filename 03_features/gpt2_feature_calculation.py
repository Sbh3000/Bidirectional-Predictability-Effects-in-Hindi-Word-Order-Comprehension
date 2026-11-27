import json
import pandas as pd
import numpy as np


def calculate_features(score_dict):
    if not score_dict:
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

    scores = list(score_dict.values())
    n = len(scores)

    scores_array = np.array(scores)

    total_surprisal = np.sum(scores_array)
    max_surprisal = np.max(scores_array)
    mean_surprisal = np.mean(scores_array)
    std_dev = np.std(scores_array)

    scores_sorted = np.sort(scores_array)[::-1]

    q1_count = max(1, int(np.ceil(n * 0.25)))
    mean_q1 = np.mean(scores_sorted[:q1_count])

    max_2 = scores_sorted[1] if n > 1 else 0
    max_3 = scores_sorted[2] if n > 2 else 0

    if n > 1:
        adjacent_sums = scores_array[:-1] + scores_array[1:]
        max_adj_sum = np.max(adjacent_sums)
    else:
        max_adj_sum = max_surprisal

    # Dominance ratio (length-independent)
    max_norm_score = max_surprisal / total_surprisal if total_surprisal != 0 else 0

    peak_zscore = (max_surprisal - mean_surprisal) / std_dev if std_dev != 0 else 0

    return {
        "Total Surprisal (Sum)": total_surprisal,
        "Max Surprisal (Max)": max_surprisal,
        "Std Dev": std_dev,
        "Mean Surprisal": mean_surprisal,
        "Mean_Q1": mean_q1,
        "Max_2": max_2,
        "Max_3": max_3,
        "Max_Adj_Sum": max_adj_sum,
        "Max_Norm_Score": max_norm_score,
        "Peak_ZScore": peak_zscore
    }


input_file = "GPT2_without_duplicates_surprisal.json"

with open(input_file, "r", encoding="utf-8") as f:
    data = json.load(f)

rows = []

for group_id, content in data.items():
    if "reference" in content:
        features = calculate_features(content["reference"])
        features["Sentence ID"] = f"{group_id}.0"
        rows.append(features)

    if "variants" in content:
        for i, variant in enumerate(content["variants"]):
            features = calculate_features(variant)
            features["Sentence ID"] = f"{group_id}.{i+1}"
            rows.append(features)

df = pd.DataFrame(rows)

cols = [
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

df = df[cols]

output_file = "GPT2_Features.csv"
df.to_csv(output_file, index=False)

print(f"✅ Saved {len(df)} rows to {output_file}")
print(df.head())
