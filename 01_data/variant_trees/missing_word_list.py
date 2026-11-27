import pandas as pd
import re

def load_vocab(txt_path):
    with open(txt_path, "r", encoding="utf-8") as f:
        text = f.read()

    text = re.sub(r"[^\w\s]", " ", text)

    return set(text.split())


def tokenize(text):
    text = re.sub(r"[^\w\s]", " ", text)
    return text.split()


def generate_missing_words_csv(csv_path, txt_path, output_path):
    df = pd.read_csv(csv_path)
    vocab = load_vocab(txt_path)

    rows = []

    for ref_id, group in df.groupby("Ref_ID"):
        ref_text = group.iloc[0]["Ref_Text"]

        words = tokenize(ref_text)
        missing_words = [w for w in words if w not in vocab]

        rows.append({
            "Ref_ID": ref_id,
            "Ref_Text": ref_text,
            "Missing_Words": " ".join(sorted(set(missing_words))),
            "Missing_Count": len(set(missing_words))
        })

    result_df = pd.DataFrame(rows)
    result_df.to_csv(output_path, index=False)

    print(f"Saved output to: {output_path}")


generate_missing_words_csv(
    csv_path="GPT_Correct/non_canonical_pairs.csv",
    txt_path="hindi_text_clean.txt",
    output_path="GPT_Correct/missing_words_output.csv"
)


import pandas as pd
import re

def load_vocab(txt_path):
    with open(txt_path, "r", encoding="utf-8") as f:
        text = f.read()

    text = re.sub(r"[^\w\s]", " ", text)

    return set(text.split())


def tokenize(text):
    text = re.sub(r"[^\w\s]", " ", text)
    return text.split()


def generate_missing_words_csv(csv_path, txt_path, output_path):
    df = pd.read_csv(csv_path)
    vocab = load_vocab(txt_path)

    rows = []

    for ref_id, group in df.groupby("Ref_ID"):
        ref_text = group.iloc[0]["Ref_Text"]

        words = tokenize(ref_text)
        missing_words = [w for w in words if w not in vocab]

        rows.append({
            "Ref_ID": ref_id,
            "Ref_Text": ref_text,
            "Missing_Words": " ".join(sorted(set(missing_words))),
            "Missing_Count": len(set(missing_words))
        })

    result_df = pd.DataFrame(rows)
    result_df.to_csv(output_path, index=False)

    print(f"Saved output to: {output_path}")


generate_missing_words_csv(
    csv_path="Muril_Correct/non_canonical_pairs.csv",
    txt_path="hindi_text_clean.txt",
    output_path="Muril_Correct/missing_words_output.csv"
)


import pandas as pd
import re

def load_vocab(txt_path):
    with open(txt_path, "r", encoding="utf-8") as f:
        text = f.read()

    text = re.sub(r"[^\w\s]", " ", text)

    return set(text.split())


def tokenize(text):
    text = re.sub(r"[^\w\s]", " ", text)
    return text.split()


def generate_missing_words_csv(csv_path, txt_path, output_path):
    df = pd.read_csv(csv_path)
    vocab = load_vocab(txt_path)

    rows = []

    for ref_id, group in df.groupby("Ref_ID"):
        ref_text = group.iloc[0]["Ref_Text"]

        words = tokenize(ref_text)
        missing_words = [w for w in words if w not in vocab]

        rows.append({
            "Ref_ID": ref_id,
            "Ref_Text": ref_text,
            "Missing_Words": " ".join(sorted(set(missing_words))),
            "Missing_Count": len(set(missing_words))
        })

    result_df = pd.DataFrame(rows)
    result_df.to_csv(output_path, index=False)

    print(f"Saved output to: {output_path}")


generate_missing_words_csv(
    csv_path="Both_Wrong/non_canonical_pairs.csv",
    txt_path="hindi_text_clean.txt",
    output_path="Both_Wrong/missing_words_output.csv"
)
