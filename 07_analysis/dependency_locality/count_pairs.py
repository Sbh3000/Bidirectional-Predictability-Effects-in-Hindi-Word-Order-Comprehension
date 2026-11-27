import os, json, sys, io
import pandas as pd
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
NC = os.path.join(HERE, "..", "Non-Canonical Order Classification")

def ref_key(v):
    v = str(v).strip()
    if "__" not in v: return v
    p, rhs = v.split("__", 1)
    return f"{p}__{rhs.split('.',1)[0]}.0"

with open(os.path.join(NC, "word_orders.json"), encoding="utf-8") as fh:
    vm = json.load(fh)
with open(os.path.join(HERE, "expanded_word_orders.json"), encoding="utf-8") as fh:
    vg = json.load(fh)

for model, f in [("GPT", "GPT_joachims_transformed.csv"),
                 ("MuRIL", "Muril_joachims_transformed.csv")]:
    df = pd.read_csv(os.path.join(NC, f), usecols=["Group_ID","Ref_ID","Var_ID","Label"])
    rk = df["Ref_ID"].map(ref_key); vk = df["Var_ID"].astype(str).str.strip()
    print(f"\n===== {model} =====")
    for name, wo in [("VM-only rule (paper)", vm), ("verb-group rule (expanded)", vg)]:
        ro = rk.map(wo["references"]).fillna("UNK"); vo = vk.map(wo["variants"]).fillna("UNK")
        for mname, mask in [("A: ref OSV -> var SOV", (ro=="OSV") & (vo=="SOV")),
                            ("B: ref O* -> var S*", ro.str.startswith("O") & vo.str.startswith("S"))]:
            d = df[mask]
            if len(d) == 0: continue
            print(f"  [{name}] {mname}")
            print(f"      rows {len(d):,}   pairs {d['Var_ID'].nunique():,}   "
                  f"label-1 rows {int((d['Label']==1).sum()):,}   "
                  f"reference groups {d['Group_ID'].nunique()}   "
                  f"distinct OSV references {d['Ref_ID'].map(ref_key).nunique()}")
