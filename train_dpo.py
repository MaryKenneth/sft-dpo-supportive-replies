"""Step 3b: DPO on top of the SFT model, with LoRA, using TRL."""
import os

import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

BASE = "Qwen/Qwen2.5-0.5B-Instruct"
SFT_ADAPTER = "sft_model"
SFT_MERGED = "sft_merged"   # the SFT model with its LoRA weights built in
OUTPUT = "dpo_model"

# DPO needs a frozen reference copy of the model it starts from. So we first
# build one full model "SFT done", then train new LoRA weights on top of it.
if not os.path.exists(SFT_MERGED):
    model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float16)
    model = PeftModel.from_pretrained(model, SFT_ADAPTER).merge_and_unload()
    model.save_pretrained(SFT_MERGED)
    AutoTokenizer.from_pretrained(BASE).save_pretrained(SFT_MERGED)
    del model
    print("Saved merged SFT model to", SFT_MERGED)

data = load_dataset(
    "json", data_files={"train": "data/dpo_train.jsonl", "validation": "data/dpo_val.jsonl"}
)

lora = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    task_type="CAUSAL_LM",
)

config = DPOConfig(
    output_dir=OUTPUT,
    num_train_epochs=1,
    learning_rate=5e-5,
    beta=0.1,                        # how far the model may move away from the SFT model
    per_device_train_batch_size=1,
    gradient_accumulation_steps=16,
    gradient_checkpointing=True,
    fp16=True,
    max_length=384,
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=50,
    per_device_eval_batch_size=1,
    save_strategy="no",
    report_to="none",
    seed=42,
    model_init_kwargs={"torch_dtype": torch.float16, "use_kernels": False},
)

trainer = DPOTrainer(
    model=SFT_MERGED,
    args=config,
    train_dataset=data["train"],
    eval_dataset=data["validation"],
    peft_config=lora,
)
trainer.train()
trainer.save_model(OUTPUT)
print("Saved LoRA weights to", OUTPUT)
