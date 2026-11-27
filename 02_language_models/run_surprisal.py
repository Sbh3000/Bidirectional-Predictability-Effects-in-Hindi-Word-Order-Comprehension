import json
import torch
import torch.nn.functional as F
import numpy as np
import os
import sys
import argparse
import gc
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForMaskedLM
from transformers.trainer_utils import get_last_checkpoint

# ==================================================
# CONFIG
# ==================================================
INPUT_JSON_FILE = "Data/Reference_Variants/Eval_Ref-Var_HUTB.json"
SAVED_MODEL_PATH = "MURIL/muril_chk/"
GPU_BATCH_SIZE = 16  # safe for RTX 2080 Ti

# ==================================================
# SURPRISAL FUNCTION
# ==================================================
def calculate_word_surprisals(text, tokenizer, model, device):
    if not text or not isinstance(text, str):
        return []

    inputs = tokenizer(
        text,
        return_tensors="pt",
        return_offsets_mapping=True,
        add_special_tokens=True
    )

    input_ids = inputs["input_ids"][0]
    offsets = inputs["offset_mapping"][0]

    special_mask = [t in tokenizer.all_special_ids for t in input_ids.tolist()]
    token_positions = [i for i, s in enumerate(special_mask) if not s]

    if not token_positions:
        return []

    results = []
    mask_id = tokenizer.mask_token_id

    for i in range(0, len(token_positions), GPU_BATCH_SIZE):
        batch_pos = token_positions[i:i + GPU_BATCH_SIZE]
        batch = input_ids.repeat(len(batch_pos), 1)

        for b, pos in enumerate(batch_pos):
            batch[b, pos] = mask_id

        batch = batch.to(device)

        with torch.no_grad():
            logits = model(batch).logits

        for b, pos in enumerate(batch_pos):
            probs = F.softmax(logits[b, pos], dim=0)
            p = probs[input_ids[pos]].item()
            results.append({
                "token_id": input_ids[pos].item(),
                "offset": offsets[pos].tolist(),
                "surprisal": -np.log2(p + 1e-12)
            })

        del batch, logits

    # Token → word aggregation
    words = text.split()
    char_map = {}
    idx = 0
    for wi, w in enumerate(words):
        start = text.find(w, idx)
        start = start if start != -1 else idx
        end = start + len(w)
        for c in range(start, end):
            char_map[c] = wi
        idx = end

    word_scores = {
        i: {"word": w, "score": 0.0, "count": 0}
        for i, w in enumerate(words)
    }

    for r in results:
        start, _ = r["offset"]
        if start in char_map:
            wi = char_map[start]
            word_scores[wi]["score"] += r["surprisal"]
            word_scores[wi]["count"] += 1

    return list(word_scores.values())

# ==================================================
# MAIN
# ==================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--num_shards", type=int, required=True)
    parser.add_argument("--model_dir", type=str, default=None)
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()

    # ---------- CUDA (SLURM-SAFE) ----------
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")

    num_gpus = torch.cuda.device_count()
    local_rank = args.rank % num_gpus

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    print(
        f"[Rank {args.rank}] Using GPU {local_rank}/{num_gpus} "
        f"({torch.cuda.get_device_name(local_rank)})",
        flush=True
    )

    # ---------- OUTPUT ----------
    assert args.output_dir.startswith("/ssd_scratch"), "Unsafe output directory"
    os.makedirs(args.output_dir, exist_ok=True)

    output_file = os.path.join(
        args.output_dir,
        f"surprisal_rank_{args.rank}_of_{args.num_shards}.jsonl"
    )

    # ---------- MODEL ----------
    model_root = args.model_dir if args.model_dir else SAVED_MODEL_PATH
    if os.path.exists(os.path.join(model_root, "config.json")):
        model_path = model_root
    else:
        model_path = get_last_checkpoint(model_root) or model_root

    # ✅ SAFE FOR MURIL / BERT — NO MISTRAL PATCH
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        strip_accents=False,
        keep_accents=True,
        do_lower_case=False
    )

    model = AutoModelForMaskedLM.from_pretrained(model_path).to(device)
    model.eval()

    # ---------- DATA ----------
    with open(INPUT_JSON_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    keys = sorted(data.keys())
    my_keys = keys[args.rank::args.num_shards]

    print(f"[Rank {args.rank}] Processing {len(my_keys)} items", flush=True)

    # ---------- RUN ----------
    with open(output_file, "w", encoding="utf-8") as fout:
        for i, key in enumerate(tqdm(my_keys)):
            if i % 50 == 0:
                gc.collect()
                torch.cuda.empty_cache()

            try:
                item = data[key]

                ref = calculate_word_surprisals(
                    item["reference"], tokenizer, model, device
                )

                variants = [
                    {
                        "text": v,
                        "metrics": calculate_word_surprisals(v, tokenizer, model, device)
                    }
                    for v in item["variants"]
                ]

                fout.write(json.dumps({
                    key: {
                        "reference": {"text": item["reference"], "metrics": ref},
                        "variants": variants
                    }
                }, ensure_ascii=False) + "\n")

            except Exception as e:
                print(f"[Rank {args.rank}] Error on {key}: {e}")

    print(f"[Rank {args.rank}] DONE")

if __name__ == "__main__":
    main()
