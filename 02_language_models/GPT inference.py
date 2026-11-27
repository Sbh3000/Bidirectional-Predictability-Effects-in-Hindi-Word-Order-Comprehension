import os
import json
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from torch.nn import DataParallel


CHECKPOINT_DIR = "/kaggle/input/models/raveeshvyas/hindi-gpt-emille/transformers/default/1/checkpoint-7656" 
INPUT_JSON = "/kaggle/input/datasets/raveeshvyas/eval-hutb/Eval_Ref-Var_HUTB.json"
OUTPUT_JSON = "/kaggle/working/surprisal_scores.json"

BATCH_SIZE = 32  

tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT_DIR, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(CHECKPOINT_DIR)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model.to(device)
model.eval()


def compute_batch_surprisals(sentences):    
    inputs = tokenizer(
        sentences, 
        padding=True,
        truncation=True,   
        max_length=256,
        return_offsets_mapping=True, 
        return_tensors="pt"
    )
    
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]
    offsets = inputs["offset_mapping"]
    
    batch_size = input_ids.shape[0]
    
    eos_tokens = torch.full((batch_size, 1), tokenizer.eos_token_id, dtype=torch.long)
    eos_masks = torch.ones((batch_size, 1), dtype=torch.long)
    
    model_input_ids = torch.cat([eos_tokens, input_ids], dim=1).to(device)
    model_attention_mask = torch.cat([eos_masks, attention_mask], dim=1).to(device)
    
    with torch.no_grad():
        outputs = model(input_ids=model_input_ids, attention_mask=model_attention_mask)
        
    logits = outputs.logits.cpu()  
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids.cpu().contiguous() 
    
    loss_fct = torch.nn.CrossEntropyLoss(reduction='none')
    token_surprisals = loss_fct(
        shift_logits.view(-1, shift_logits.size(-1)), 
        shift_labels.view(-1)
    ).view(batch_size, -1).tolist()
    
    batch_results = []
    for batch_idx, sentence in enumerate(sentences):
        words = sentence.split()
        
        word_spans = []
        search_start = 0
        for w in words:
            start = sentence.find(w, search_start)
            end = start + len(w)
            word_spans.append({"word": w, "start": start, "end": end, "score": 0.0})
            search_start = end
            
        for token_idx, (tok_start, tok_end) in enumerate(offsets[batch_idx]):
            if tok_start == tok_end:
                continue
                
            token_score = token_surprisals[batch_idx][token_idx]
            
            for word_info in word_spans:
                if tok_start < word_info["end"] and tok_end > word_info["start"]:
                    word_info["score"] += token_score
                    break
                    
        formatted_words = {w["word"]: round(w["score"], 4) for w in word_spans}
        batch_results.append(formatted_words)
        
    return batch_results


with open(INPUT_JSON, "r", encoding="utf-8") as f:
    eval_data = json.load(f)

unique_sentences = set()
for key, data in eval_data.items():
    unique_sentences.add(data["reference"])
    for variant in data["variants"]:
        unique_sentences.add(variant)

unique_sentences = list(unique_sentences)
sentence_to_scores = {}

for i in tqdm(range(0, len(unique_sentences), BATCH_SIZE)):
    batch = unique_sentences[i : i + BATCH_SIZE]
    batch_scores = compute_batch_surprisals(batch)
    
    for sentence, scores in zip(batch, batch_scores):
        sentence_to_scores[sentence] = scores


final_output = {}

for key, data in eval_data.items():
    final_output[key] = {
        "reference": sentence_to_scores[data["reference"]],
        "variants": [sentence_to_scores[var] for var in data["variants"]]
    }

with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(final_output, f, ensure_ascii=False, indent=4)

print(f"scores saved to {OUTPUT_JSON}")