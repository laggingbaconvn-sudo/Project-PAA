# -*- coding: utf-8 -*-
"""
training/train_gatekeeper_colab.py — High-Performance Fine-Tuning for Qwen2.5-0.5B-Instruct
Optimized for Google Colab T4 GPU (15GB VRAM) with aggressive LoRA settings.

Model: Qwen/Qwen2.5-0.5B-Instruct (~490M parameters)
Features:
  - LoRA Rank 32 / Alpha 64 (High capacity adaptation)
  - All Linear Target Modules (q, k, v, o, gate, up, down)
  - FP16 Mixed Precision on T4
  - Full ChatML compatibility with dataset.jsonl
  - Automatic model merging and export ready for GGUF conversion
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

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
DATASET_PATH = "dataset.jsonl"
OUTPUT_DIR = "gatekeeper_qwen05b_output"

def main():
    print(f"🚀 [1/5] Loading tokenizer & base model: {MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load model in FP16 to maximize T4 GPU performance
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        trust_remote_code=True,
    )

    print("⚙️ [2/5] Configuring Max-Setting LoRA (Rank 32, Alpha 64)...")
    lora_config = LoraConfig(
        r=32,
        lora_alpha=64,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    print(f"📂 [3/5] Loading dataset from {DATASET_PATH}...")
    dataset = load_dataset("json", data_files=DATASET_PATH, split="train")

    def format_chat(batch):
        formatted = []
        for msgs in batch["messages"]:
            text = tokenizer.apply_chat_template(msgs, tokenize=False)
            formatted.append(text)
        return {"text": formatted}

    dataset = dataset.map(format_chat, batched=True)

    print("🔥 [4/5] Setting up Training Arguments for T4 GPU...")
    try:
        from trl import SFTConfig
        training_args = SFTConfig(
            output_dir=OUTPUT_DIR,
            num_train_epochs=3,
            per_device_train_batch_size=8,
            gradient_accumulation_steps=2,
            learning_rate=2e-4,
            lr_scheduler_type="cosine",
            warmup_steps=30,
            fp16=torch.cuda.is_available(),
            logging_steps=25,
            save_strategy="epoch",
            optim="adamw_torch",
            report_to="none",
            max_seq_length=512,
            dataset_text_field="text",
        )
        trainer = SFTTrainer(
            model=model,
            train_dataset=dataset,
            args=training_args,
        )
    except Exception:
        training_args = TrainingArguments(
            output_dir=OUTPUT_DIR,
            num_train_epochs=3,
            per_device_train_batch_size=8,
            gradient_accumulation_steps=2,
            learning_rate=2e-4,
            lr_scheduler_type="cosine",
            warmup_steps=30,
            fp16=torch.cuda.is_available(),
            logging_steps=25,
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


    print("⚡ Starting Training on GPU T4...")
    trainer.train()

    print("💾 [5/5] Saving fine-tuned LoRA weights...")
    lora_dir = os.path.join(OUTPUT_DIR, "lora")
    trainer.model.save_pretrained(lora_dir)
    tokenizer.save_pretrained(lora_dir)

    print("🔄 Merging LoRA weights with Qwen2.5-0.5B base...")
    merged_model = model.merge_and_unload()
    merged_dir = os.path.join(OUTPUT_DIR, "merged")
    merged_model.save_pretrained(merged_dir)
    tokenizer.save_pretrained(merged_dir)

    print("\n" + "="*60)
    print("✅ HOÀN THÀNH HUẤN LUYỆN XUẤT SẮC!")
    print(f"Model đã gộp lưu tại: {merged_dir}")
    print("Bây giờ bạn có thể convert sang GGUF:")
    print(f"!python llama.cpp/convert_hf_to_gguf.py {merged_dir} --outtype q8_0 --outfile gatekeeper-qwen05b-q8_0.gguf")
    print("="*60)

if __name__ == "__main__":
    main()
