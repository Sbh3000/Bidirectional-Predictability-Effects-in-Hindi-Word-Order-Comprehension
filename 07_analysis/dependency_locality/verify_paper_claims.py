import json, os, sys, io
import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
NC = os.path.join(HERE, "..", "Non-Canonical Order Classification")


def count_sent_ids(path):
    n = 0
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("# sent_id"):
                n += 1
    return n


print("=" * 72)
print("A. CORPUS COUNTS")
print("=" * 72)
n_ref = count_sent_ids(os.path.join(NC, "reference_trees.conllu"))
n_var = count_sent_ids(os.path.join(NC, "variant_trees.conllu"))
print(f"reference_trees.conllu sentences : {n_ref:,}   (paper: 19,436 references)")
print(f"variant_trees.conllu   sentences : {n_var:,}   (paper: 382,415 variants)")
print(f"sum                              : {n_ref + n_var:,}   "
      f"(paper: 401,851 surprisal entries)")
print(f"paper 382,415 - trees {n_var:,} = {382415 - n_var}")

wo_csv = pd.read_csv(os.path.join(NC, "word_orders.csv"))
print(f"word_orders.csv rows             : {len(wo_csv):,}")
print("  by Type:", dict(wo_csv["Type"].value_counts()))

print()
print("=" * 72)
print("B. JOACHIMS MATRICES")
print("=" * 72)
gpt = pd.read_csv(os.path.join(NC, "GPT_joachims_transformed.csv"))
mur = pd.read_csv(os.path.join(NC, "Muril_joachims_transformed.csv"))
print(f"GPT   rows {len(gpt):,}  (paper 764,606)   cols: {list(gpt.columns)}")
print(f"MuRIL rows {len(mur):,}  (paper 764,830)   cols: {list(mur.columns)}")
print(f"row difference = {len(mur) - len(gpt)}  (paper: 224 rows = 112 pairs)")
gpt_feats = [c for c in gpt.columns if c not in ("Group_ID", "Ref_ID", "Var_ID", "Label")]
mur_feats = [c for c in mur.columns if c not in ("Group_ID", "Ref_ID", "Var_ID", "Label")]
print(f"GPT feature columns  : {len(gpt_feats)}  -> {gpt_feats}")
print(f"MuRIL feature columns: {len(mur_feats)}  -> {mur_feats}")
print(f"extra in GPT: {sorted(set(gpt_feats) - set(mur_feats))}")
print(f"112 pairs as % of GPT pairs: {112 / (len(gpt) / 2) * 100:.4f}%  (paper: 0.03%)")

print()
print("=" * 72)
print("C. WORD-ORDER DISTRIBUTION (VM-only rule, word_orders.json)")
print("=" * 72)
with open(os.path.join(NC, "word_orders.json"), encoding="utf-8") as fh:
    wo = json.load(fh)
ref_o = pd.Series(list(wo["references"].values())).value_counts()
var_o = pd.Series(list(wo["variants"].values())).value_counts()
print("references:", dict(ref_o))
print("variants  :", dict(var_o))
print("paper claims complete orders left are: SOV, OSV, SVO, OVS")


def ref_key(v):
    v = str(v).strip()
    if "__" not in v:
        return v
    p, rhs = v.split("__", 1)
    return f"{p}__{rhs.split('.', 1)[0]}.0"


print()
print("=" * 72)
print("D. STRICT MASKS  (mask A = ref OSV & var SOV;  mask B = ref O* & var S*)")
print("=" * 72)
for name, df in [("GPT", gpt), ("MuRIL", mur)]:
    rk = df["Ref_ID"].map(ref_key)
    vk = df["Var_ID"].astype(str).str.strip()
    ro = rk.map(wo["references"]).fillna("UNK")
    vo = vk.map(wo["variants"]).fillna("UNK")
    A = (ro == "OSV") & (vo == "SOV")
    B = ro.str.startswith("O") & vo.str.startswith("S")
    extra = B & ~A
    print(f"{name}: mask A {A.sum():,} rows / {df.loc[A,'Group_ID'].nunique()} groups"
          f"   mask B {B.sum():,} rows / {df.loc[B,'Group_ID'].nunique()} groups")
    print(f"      B minus A = {extra.sum()} rows = {extra.sum()//2} pairs "
          f"({df.loc[extra,'Group_ID'].nunique()} groups); "
          f"variant orders: {dict(vo[extra].value_counts())}")
