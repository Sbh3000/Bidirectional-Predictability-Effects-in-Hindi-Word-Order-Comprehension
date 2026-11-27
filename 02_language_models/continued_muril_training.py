import os
import re
import torch
import wandb
import sys

from transformers import (
    AutoTokenizer,
    AutoModelForMaskedLM,
    DataCollatorForLanguageModeling,
    TrainingArguments,
    Trainer
)
# Import utility to find the last checkpoint automatically
from transformers.trainer_utils import get_last_checkpoint
from datasets import Dataset

# ==================================================
# 0. Weights & Biases (SAFE)
# ==================================================
os.environ.setdefault("WANDB_PROJECT", "muril-hindi-dapt")
os.environ.setdefault("WANDB_LOG_MODEL", "false")
os.environ.setdefault("WANDB_WATCH", "false")

if int(os.environ.get("LOCAL_RANK", 0)) == 0:
    try:
        wandb.login()
    except Exception as e:
        print("⚠️ W&B login failed:", e)

# ==================================================
# 1. Configuration
# ==================================================
MODEL_CHECKPOINT = "google/muril-base-cased"
MAX_LEN = 128
OUTPUT_DIR = "MURIL/muril_chk"
RAW_TEXT_FILE = "hindi_text_clean.txt"

# ==================================================
# 2. Tokenizer (Hindi-safe)
# ==================================================
if int(os.environ.get("LOCAL_RANK", 0)) == 0:
    print("⬇️ Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_CHECKPOINT,
    strip_accents=False,   # Preserve matras
    keep_accents=True,
    do_lower_case=False
)

# ==================================================
# 3. Data Cleaning (Unicode-safe)
# ==================================================
def clean_hindi_text_safe(lines):
    backslash_pattern = re.compile(r'\\')
    xml_pattern = re.compile(r'<.*?>')

    cleaned = []
    for line in lines:
        line = backslash_pattern.sub("", line)
        line = xml_pattern.sub("", line)
        line = line.strip()
        if len(line) > 5:
            cleaned.append(line)
    return cleaned

if int(os.environ.get("LOCAL_RANK", 0)) == 0:
    print(f"📖 Reading {RAW_TEXT_FILE}...")

with open(RAW_TEXT_FILE, "r", encoding="utf-8") as f:
    texts = clean_hindi_text_safe(f.readlines())

dataset = Dataset.from_dict({"text": texts})

# ==================================================
# 4. Tokenization
# ==================================================
def tokenize_function(batch):
    return tokenizer(
        batch["text"],
        truncation=True,
        padding="max_length",
        max_length=MAX_LEN,
        return_special_tokens_mask=True
    )

if int(os.environ.get("LOCAL_RANK", 0)) == 0:
    print("🔄 Tokenizing dataset...")

dataset = dataset.map(
    tokenize_function,
    batched=True,
    num_proc=16,
    remove_columns=["text"]
)

dataset = dataset.train_test_split(test_size=0.1)

# ==================================================
# 5. Model (MLM Head Only)
# ==================================================
if int(os.environ.get("LOCAL_RANK", 0)) == 0:
    print("✨ Loading MuRIL MLM model...")

model = AutoModelForMaskedLM.from_pretrained(MODEL_CHECKPOINT)

# ==================================================
# 6. Training Arguments
# ==================================================
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    # IMPORTANT: Set to False so we don't wipe the checkpoint we want to load
    overwrite_output_dir=False, 

    num_train_epochs=5,

    # 4 GPUs Config
    # Batch = 4 (per_GPU) * 4 (GPUs) * 4 (Accum) = 64 Effective Batch Size
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,

    # FP16 is SAFE and RECOMMENDED for RTX 2080 Ti & RTX 4080
    fp16=True,

    learning_rate=2e-5,
    weight_decay=0.01,
    warmup_ratio=0.05,
    lr_scheduler_type="linear",

    logging_steps=200,
    save_strategy="epoch",
    save_total_limit=2,

    dataloader_num_workers=8,
    dataloader_drop_last=True,

    remove_unused_columns=False,

    # W&B
    report_to="wandb",
    run_name=f"muril-dapt-{os.environ.get('SLURM_JOB_ID', 'local')}",

    ddp_find_unused_parameters=False
)

# ==================================================
# 7. MLM Data Collator
# ==================================================
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=True,
    mlm_probability=0.15
)

# ==================================================
# 8. Trainer
# ==================================================
trainer = Trainer(
    model=model,
    args=training_args,
    data_collator=data_collator,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"]
)

# ==================================================
# 9. Train (Resume Logic)
# ==================================================
if __name__ == "__main__":
    
    # Check for existing checkpoints in OUTPUT_DIR
    last_checkpoint = None
    if os.path.isdir(OUTPUT_DIR):
        last_checkpoint = get_last_checkpoint(OUTPUT_DIR)
    
    if int(os.environ.get("LOCAL_RANK", 0)) == 0:
        if last_checkpoint:
            print(f"♻️  Found checkpoint in {OUTPUT_DIR}. Resuming training from: {last_checkpoint}")
        else:
            print(f"🚀 No checkpoint found. Starting from scratch...")

    # Pass the detected checkpoint (or None) to the train method
    trainer.train(resume_from_checkpoint=last_checkpoint)

    if int(os.environ.get("LOCAL_RANK", 0)) == 0:
        print("💾 Saving final model...")
        trainer.save_model(OUTPUT_DIR)
        tokenizer.save_pretrained(OUTPUT_DIR)
        print(f"🎉 Final model saved to {OUTPUT_DIR}")