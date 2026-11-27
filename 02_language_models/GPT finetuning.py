import os
import re
import torch
import wandb
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    DataCollatorForLanguageModeling,
    TrainingArguments,
    Trainer
)
from datasets import Dataset


INPUT_FILE_PATH = "/kaggle/input/emille-written/written.txt"
OUTPUT_DIR = "/kaggle/working/gpt2-hindi-chk"
CLEAN_FILE = "/kaggle/working/hindi_text_clean.txt"

os.environ["WANDB_DISABLED"] = "true" 

MODEL_CHECKPOINT = "surajp/gpt2-hindi"
BLOCK_SIZE = 128


def clean_and_save_text(input_path, output_path, reverse=False):
    
    devanagari_pattern = re.compile(r'[^\u0900-\u097F\s]')
    multi_space = re.compile(r'\s+')
    
    with open(input_path, 'r', encoding='utf-8', errors='ignore') as f_in, \
         open(output_path, 'w', encoding='utf-8') as f_out:
        
        for line in f_in:
            line = devanagari_pattern.sub(' ', line)

            line = multi_space.sub(' ', line).strip()

            if len(line) > 10:
                if reverse:
                    words = line.split()
                    line = " ".join(words[::-1])

                f_out.write(line + '\n')

    print(f"Cleaned {'(Reversed)' if reverse else ''} text saved to: {output_path}")


if os.path.exists(INPUT_FILE_PATH):
    clean_and_save_text(INPUT_FILE_PATH, CLEAN_FILE)
elif os.path.exists("spoken.txt"):
    clean_and_save_text("spoken.txt", CLEAN_FILE)
else:
    print("No input file found. Creating dummy data.")
    with open(CLEAN_FILE, "w", encoding="utf-8") as f:
        f.write("नमस्ते दुनिया\n" * 100)


print("Loading Tokenizer & Model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_CHECKPOINT)
model = AutoModelForCausalLM.from_pretrained(MODEL_CHECKPOINT)

tokenizer.pad_token = tokenizer.eos_token


model.resize_token_embeddings(len(tokenizer))

print("Loading dataset...")
dataset = Dataset.from_text(CLEAN_FILE)

def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=BLOCK_SIZE,
        padding="max_length"
    )

tokenized_datasets = dataset.map(tokenize_function, batched=True, remove_columns=["text"])
tokenized_datasets = tokenized_datasets.train_test_split(test_size=0.1)

data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    overwrite_output_dir=True,
    num_train_epochs=3,
    per_device_train_batch_size=32,
    gradient_accumulation_steps=1,
    learning_rate=5e-5,
    weight_decay=0.01,
    fp16=True,
    save_strategy="epoch",
    logging_steps=100,
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["test"],
    data_collator=data_collator,
)

print("Starting Training...")
trainer.train()

trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"Saved to {OUTPUT_DIR}")