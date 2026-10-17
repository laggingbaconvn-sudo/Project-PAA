# -*- coding: utf-8 -*-
"""
training/train_gatekeeper_colab.py — Fine-Tuning Script for SmolLM2-135M-Instruct
Can be run on Google Colab (Free T4 GPU) or locally if you have PyTorch + CUDA.

Instructions for Google Colab:
1. Upload this script and `dataset.jsonl` to Google Colab.
2. In Colab menu, choose: Runtime -> Change runtime type -> T4 GPU.
3. Run: python train_gatekeeper_colab.py
4. Download the generated `gatekeeper-135m-q8_0.gguf` file to your PC!
"""

import os
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
)
from trl import SFTTrainer
from peft import LoraConfig, get_peft_model

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
DATASET_PATH = "dataset.jsonl"
OUTPUT_DIR = "gatekeeper_output"

def main():
    print(f"Loading tokenizer & base model: {MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        trust_remote_code=True,
    )

    # LoRA Configuration
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    print(f"Loading dataset from {DATASET_PATH}...")
    dataset = load_dataset("json", data_files=DATASET_PATH, split="train")

    def format_chat(batch):
        formatted = []
        for msgs in batch["messages"]:
            text = tokenizer.apply_chat_template(msgs, tokenize=False)
            formatted.append(text)
        return {"text": formatted}

    dataset = dataset.map(format_chat, batched=True)

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=3,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=2,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        fp16=torch.cuda.is_available(),
        logging_steps=20,
        save_strategy="epoch",
        optim="adamw_torch",
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=512,
        tokenizer=tokenizer,
        args=training_args,
    )

    print("Starting training on GPU...")
    trainer.train()

    print("Saving fine-tuned LoRA weights...")
    trainer.model.save_pretrained(os.path.join(OUTPUT_DIR, "lora"))
    tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "lora"))

    print("Merging LoRA weights with base model...")
    merged_model = model.merge_and_unload()
    merged_dir = os.path.join(OUTPUT_DIR, "merged")
    merged_model.save_pretrained(merged_dir)
    tokenizer.save_pretrained(merged_dir)

    print(f"Done! Merged model saved at: {merged_dir}")
    print("Now convert to GGUF using llama.cpp:")
    print(f"python llama.cpp/convert_hf_to_gguf.py {merged_dir} --outtype q8_0 --outfile gatekeeper-135m-q8_0.gguf")

if __name__ == "__main__":
    main()
