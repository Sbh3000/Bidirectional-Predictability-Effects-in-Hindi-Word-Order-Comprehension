import pandas as pd


df = pd.read_csv("GPT2_Features.csv")


def parse_id(sentence_id):
    group, variant = str(sentence_id).rsplit(".", 1)
    return group, int(variant)

df[["Group_ID", "Variant_Num"]] = df["Sentence ID"].apply(
    lambda x: pd.Series(parse_id(x))
)


df_ref = df[df["Variant_Num"] == 0].copy()
df_var = df[df["Variant_Num"] > 0].copy()

ref_counts = df_ref.groupby("Group_ID").size()
if (ref_counts > 1).any():
    raise ValueError("❌ Multiple references found in some groups.")


merged = pd.merge(
    df_var,
    df_ref,
    on="Group_ID",
    suffixes=("_Var", "_Ref"),
    how="inner"
)


feature_cols = [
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


pos_df = pd.DataFrame()
pos_df["Group_ID"] = merged["Group_ID"]
pos_df["Ref_ID"] = merged["Sentence ID_Ref"]
pos_df["Var_ID"] = merged["Sentence ID_Var"]

for col in feature_cols:
    pos_df[col] = merged[f"{col}_Ref"] - merged[f"{col}_Var"]

pos_df["Label"] = 1


neg_df = pd.DataFrame()
neg_df["Group_ID"] = merged["Group_ID"]
neg_df["Ref_ID"] = merged["Sentence ID_Ref"]
neg_df["Var_ID"] = merged["Sentence ID_Var"]

for col in feature_cols:
    neg_df[col] = merged[f"{col}_Var"] - merged[f"{col}_Ref"]

neg_df["Label"] = 0


final_df = pd.concat([pos_df, neg_df], ignore_index=True)

final_df = final_df.sort_values(
    by=["Group_ID", "Var_ID", "Label"],
    ascending=[True, True, False]
).reset_index(drop=True)


output_file = "joachims_transformed.csv"
final_df.to_csv(output_file, index=False)

print(f"✅ Saved {len(final_df)} rows to {output_file}")
print(final_df.head())
