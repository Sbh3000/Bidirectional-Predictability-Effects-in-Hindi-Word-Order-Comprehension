import json

def inspect_json(obj, indent=0):
    spacing = " " * indent
    if isinstance(obj, dict):
        for key, value in obj.items():
            print(f"{spacing}Key: {key} | Type: {type(value).__name__}")
            inspect_json(value, indent + 4)
    elif isinstance(obj, list):
        print(f"{spacing}List of {len(obj)} items | First item type: {type(obj[0]).__name__} (if not empty)")
        if obj:
            inspect_json(obj[0], indent + 4)

with open("surprisal_embed_rank_2_of_4.jsonl", "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        obj = json.loads(line)
        print(f"\n--- Object {i} ---")
        inspect_json(obj)
        if i >= 4:
            break


import json

def inspect_json(obj, indent=0):
    spacing = " " * indent
    if isinstance(obj, dict):
        for key, value in obj.items():
            print(f"{spacing}Key: {key} | Type: {type(value).__name__}")
            inspect_json(value, indent + 4)
    elif isinstance(obj, list):
        print(f"{spacing}List of {len(obj)} items | First item type: {type(obj[0]).__name__} (if not empty)")
        if obj:
            inspect_json(obj[0], indent + 4)

with open("surprisal_embed_rank_2_of_4.jsonl", "r", encoding="utf-8") as f:
    first_line = f.readline().strip()
    first_obj = json.loads(first_line)

print("--- First Object ---")
inspect_json(first_obj)


import json

N = 5

with open("surprisal_embed_rank_2_of_4.jsonl", "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        if i >= N:
            break
        obj = json.loads(line.strip())
        print(f"\n--- Object {i} ---")
        print(json.dumps(obj, indent=4))
