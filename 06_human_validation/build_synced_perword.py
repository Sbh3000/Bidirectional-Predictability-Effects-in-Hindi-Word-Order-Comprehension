import pandas as pd
import json, io, re

log = io.StringIO()
def p(*a): print(*a, file=log)

STRIP = lambda s: str(s).strip()
R4 = lambda x: (None if x is None or pd.isna(x) else round(float(x), 4))

muril = pd.read_csv("Muril Surprisal/sentence_surprisals.tsv", sep="\t")
gpt = pd.concat(
    [pd.read_csv(f"GPT Surprisal/set{i}_surprisal.csv").assign(Set=i) for i in range(1, 5)],
    ignore_index=True,
)

for df in (muril, gpt):
    df["_pid"] = df["Participant_ID"].map(STRIP)
    df["_ch"]  = df["Column_Header"].map(STRIP)
    df["_sent"] = df["Sentence"].map(STRIP)
    df["_key"] = df["_pid"] + "␟" + df["_ch"] + "␟" + df["_sent"]

gpt = gpt.reset_index(drop=True)
ch_order = {}
for s in range(1, 5):
    for i, ch in enumerate(gpt.loc[gpt["Set"] == s, "_ch"]):
        ch_order.setdefault((s, ch), i)

def pid_rank(pid):
    if pid == "Gold":
        return -1
    m = re.match(r"P(\d+)", pid)
    return int(m.group(1)) if m else 9999

muril_d = muril.drop_duplicates("_key", keep="first").copy()
gpt_d = gpt.drop_duplicates("_key", keep="first").copy()
p(f"MURIL rows {len(muril)} -> {len(muril_d)} after dedupe")
p(f"GPT   rows {len(gpt)} -> {len(gpt_d)} after dedupe")

gpt_use = gpt_d[["_key", "Set", "_pid", "_ch", "_sent",
                 "Total_Surprisal", "Word_Surprisals"]].rename(
    columns={"Total_Surprisal": "GPT_Total", "Word_Surprisals": "GPT_WS"})
mur_use = muril_d[["_key", "Total_Surprisal", "Word_Surprisals"]].rename(
    columns={"Total_Surprisal": "MURIL_Total", "Word_Surprisals": "MURIL_WS"})

merged = gpt_use.merge(mur_use, on="_key", how="inner")
matched_keys = set(merged["_key"])
gpt_only = gpt_use[~gpt_use["_key"].isin(matched_keys)].copy()
gpt_only["MURIL_Total"] = None
gpt_only["MURIL_WS"] = None
p(f"Matched sentences: {len(merged)}   GPT-only sentences: {len(gpt_only)}")

def parse(x):
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return {}
    try:
        return json.loads(x)
    except Exception:
        return {}

def prep(frame, source, sid_prefix):
    f = frame.copy()
    f["_src"] = source
    f["_chrank"] = [ch_order.get((s, ch), 9999) for s, ch in zip(f["Set"], f["_ch"])]
    f["_pidrank"] = f["_pid"].map(pid_rank)
    f = f.sort_values(["Set", "_chrank", "_pidrank"]).reset_index(drop=True)
    f["Sentence_ID"] = [f"{sid_prefix}{i+1:04d}" for i in range(len(f))]
    return f

m = prep(merged, "matched", "S")
g = prep(gpt_only, "gpt_only", "G")
sent_all = pd.concat([m, g], ignore_index=True)

perword_rows = []
sent_rows = []
key_mismatch = 0
for _, r in sent_all.iterrows():
    gws = parse(r["GPT_WS"])
    mws = parse(r["MURIL_WS"])
    words = list(gws.keys()) + [w for w in mws.keys() if w not in gws]
    if r["_src"] == "matched" and set(gws) != set(mws):
        key_mismatch += 1
    for pos, w in enumerate(words, start=1):
        perword_rows.append({
            "Sentence_ID": r["Sentence_ID"],
            "Word_Pos": pos,
            "Word": w,
            "GPT_Surprisal": R4(gws.get(w)),
            "MURIL_Surprisal": R4(mws.get(w)),
        })
    sent_rows.append({
        "Sentence_ID": r["Sentence_ID"],
        "Source": r["_src"],
        "Set": r["Set"],
        "Participant_ID": r["_pid"],
        "Column_Header": r["_ch"],
        "Sentence": r["_sent"],
        "N_Words": len(words),
        "GPT_Total": R4(r["GPT_Total"]),
        "MURIL_Total": R4(r["MURIL_Total"]),
    })

perword = pd.DataFrame(perword_rows)
sentences = pd.DataFrame(sent_rows)
p(f"Per-word rows: {len(perword)}   (matched + gpt-only sentences: {len(sentences)})")
p(f"Sentences with word-key mismatch (matched): {key_mismatch}")

summary = pd.DataFrame({
    "Metric": [
        "Total sentences", "  matched (both models)", "  GPT-only (MURIL blank)",
        "Total per-word rows",
        "Distinct participants", "Distinct column headers",
        "Sentences with word-key mismatch",
    ],
    "Value": [
        len(sentences), int((sentences.Source == "matched").sum()),
        int((sentences.Source == "gpt_only").sum()),
        len(perword),
        sentences["Participant_ID"].nunique(), sentences["Column_Header"].nunique(),
        key_mismatch,
    ],
})

perword.to_csv("PerWord_Surprisal.csv", index=False, encoding="utf-8-sig")
sentences.to_csv("Sentences_Lookup.csv", index=False, encoding="utf-8-sig")

out_path = "Synced_PerWord_Surprisal_MURIL_GPT.xlsx"
with pd.ExcelWriter(out_path, engine="openpyxl") as xw:
    perword.to_excel(xw, sheet_name="PerWord", index=False)
    sentences.to_excel(xw, sheet_name="Sentences", index=False)
    summary.to_excel(xw, sheet_name="Summary", index=False)

from openpyxl import load_workbook
wb = load_workbook(out_path)
w_pw = {"Sentence_ID": 12, "Word_Pos": 9, "Word": 16, "GPT_Surprisal": 14, "MURIL_Surprisal": 16}
w_se = {"Sentence_ID": 12, "Source": 10, "Set": 5, "Participant_ID": 14,
        "Column_Header": 50, "Sentence": 60, "N_Words": 9, "GPT_Total": 11, "MURIL_Total": 12}
for sheet, wmap, cols in (("PerWord", w_pw, perword.columns), ("Sentences", w_se, sentences.columns)):
    ws = wb[sheet]
    for idx, col in enumerate(cols, start=1):
        ws.column_dimensions[ws.cell(row=1, column=idx).column_letter].width = wmap.get(col, 12)
    ws.freeze_panes = "A2"
wb.save(out_path)

p(f"\nWrote: PerWord_Surprisal.csv, Sentences_Lookup.csv, {out_path}")
with open("_build_out.txt", "w", encoding="utf-8") as f:
    f.write(log.getvalue())
print("done")
