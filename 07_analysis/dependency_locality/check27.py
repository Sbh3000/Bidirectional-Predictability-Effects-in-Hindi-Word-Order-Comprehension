import os, json, sys, io
import pandas as pd
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
NC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Non-Canonical Order Classification")
gpt = pd.read_csv(os.path.join(NC, "GPT_joachims_transformed.csv"), usecols=["Group_ID","Var_ID"])
mur = pd.read_csv(os.path.join(NC, "Muril_joachims_transformed.csv"), usecols=["Group_ID","Var_ID"])
g = set(gpt.Var_ID.astype(str).str.strip()); m = set(mur.Var_ID.astype(str).str.strip())
only_g = g - m; only_m = m - g
print(f"variant IDs only in GPT  : {len(only_g)}")
print(f"variant IDs only in MuRIL: {len(only_m)}")
with open(os.path.join(NC,"word_orders.json"), encoding="utf-8") as fh:
    wo = json.load(fh)
have_tree = set(wo["variants"].keys())
print(f"of the GPT-only variants, how many LACK a reconstructed tree: "
      f"{len(only_g - have_tree)} / {len(only_g)}")
print(f"of the MuRIL-only variants, how many LACK a tree: {len(only_m - have_tree)} / {len(only_m)}")
print(f"total variants in Joachims union lacking a tree: {len((g|m) - have_tree)}")
print("sample GPT-only IDs:", sorted(only_g)[:5])
