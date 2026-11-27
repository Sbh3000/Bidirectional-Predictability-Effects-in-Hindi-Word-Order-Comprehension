import pandas as pd

files = [
    'model1_correct_model2_wrong.csv',
    'model1_wrong_model2_correct.csv',
    'both_correct.csv',
    'both_wrong.csv'
]

text_data = pd.read_csv('Muril_surprisal_analysis.csv')

# col 0 = Ref ID, col 6 = Text
text_dict = dict(zip(text_data.iloc[:, 0], text_data.iloc[:, 6]))

for file in files:
    df = pd.read_csv(file)

    df = df.drop_duplicates(subset='Ref ID')

    df['Text'] = df['Ref ID'].map(text_dict)

    df = df[['Ref ID', 'Text']]
    df.columns = ['ID', 'Text']

    df.to_csv(file, index=False)

    print(f"saved deduped data back to {file} ({len(df)} rows)")
