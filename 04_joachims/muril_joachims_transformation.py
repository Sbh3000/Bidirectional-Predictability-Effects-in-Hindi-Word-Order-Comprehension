import pandas as pd

df = pd.read_csv('Muril_surprisal_features.csv')

def parse_id(row_id):
    parts = str(row_id).rsplit('.', 1)
    return parts[0], int(parts[1])

df['Group_ID'], df['Variant_Num'] = zip(*df['Sentence ID'].apply(parse_id))

df_ref = df[df['Variant_Num'] == 0].copy()
df_var = df[df['Variant_Num'] > 0].copy()

merged = pd.merge(df_ref, df_var, on='Group_ID', suffixes=('_Ref', '_Var'))

feature_cols = [
    'Total Surprisal (Sum)',
    'Max Surprisal (Max)',
    'Std Dev',
    'Mean Surprisal',
    'Mean_Q1',
    'Max_2',
    'Max_3',
    'Max_Adj_Sum',
    'Max_Norm_Score'
]

pos_df = pd.DataFrame()
pos_df['Group_ID'] = merged['Group_ID']
pos_df['Ref_ID'] = merged['Sentence ID_Ref']
pos_df['Var_ID'] = merged['Sentence ID_Var']

for col in feature_cols:
    pos_df[col] = merged[f'{col}_Ref'] - merged[f'{col}_Var']

pos_df['Label'] = 1

neg_df = pd.DataFrame()
neg_df['Group_ID'] = merged['Group_ID']
neg_df['Ref_ID'] = merged['Sentence ID_Ref']
neg_df['Var_ID'] = merged['Sentence ID_Var']

for col in feature_cols:
    neg_df[col] = merged[f'{col}_Var'] - merged[f'{col}_Ref']

neg_df['Label'] = 0

final_df = pd.concat([pos_df, neg_df], ignore_index=True)

final_df = final_df.sort_values(by=['Group_ID', 'Var_ID', 'Label'], ascending=[True, True, False])

output_filename = 'joachims_transformed.csv'
final_df.to_csv(output_filename, index=False)

print(f"Transformation Complete. Saved {len(final_df)} rows to {output_filename}")
print(final_df.head())
