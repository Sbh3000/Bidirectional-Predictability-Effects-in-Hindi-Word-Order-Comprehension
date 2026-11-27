import json

with open('Eval_Ref-Var_HUTB.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

if isinstance(data, dict):
    print(f"Total keys in the JSON: {len(data)}")

    if 'references' in data:
        num_references = len(data['references']) if isinstance(data['references'], list) else 1
        print(f"Number of references: {num_references}")

    if 'variants' in data:
        num_variants = len(data['variants']) if isinstance(data['variants'], list) else 1
        print(f"Number of variants: {num_variants}")

    print(f"\nTop-level keys: {list(data.keys())}")

elif isinstance(data, list):
    print(f"Total items in the JSON array: {len(data)}")
    print(f"\nFirst item structure: {list(data[0].keys()) if data and isinstance(data[0], dict) else 'Not a dictionary'}")


import pandas as pd
from collections import Counter

total_references = len(data)
print(f"Total number of references: {total_references}\n")

variant_counts = []
variant_distribution = {}

for key, entry in data.items():
    num_variants = len(entry.get('variants', []))
    variant_counts.append(num_variants)

    if num_variants not in variant_distribution:
        variant_distribution[num_variants] = []
    variant_distribution[num_variants].append(key)

print("Variant Distribution Summary:")
print("-" * 50)
for num_variants in sorted(variant_distribution.keys()):
    count = len(variant_distribution[num_variants])
    print(f"  {num_variants} variant(s): {count} reference(s)")

print(f"\nTotal variants across all references: {sum(variant_counts)}")
print(f"Average variants per reference: {sum(variant_counts) / len(variant_counts):.2f}")
print(f"Min variants in a reference: {min(variant_counts)}")
print(f"Max variants in a reference: {max(variant_counts)}")

print("\n\nDetailed Breakdown:")
print("-" * 50)
breakdown_data = []
for key, entry in data.items():
    num_variants = len(entry.get('variants', []))
    breakdown_data.append({
        'Reference Key': key,
        'Reference Text': entry.get('reference', '')[:50] + '...',
        'Number of Variants': num_variants
    })

df = pd.DataFrame(breakdown_data)
print(df.to_string(index=False))
