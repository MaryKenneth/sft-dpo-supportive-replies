"""Step 2: SFT with LoRA on ESConv, using TRL."""
import torch
from datasets import load_dataset   ## Load custom datasets on huggingface
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
OUTPUT = "sft_model"
MAX_EXAMPLES = 5000  # first run: small and quick. Set to None to use all 13,870.

data = load_dataset(
    "json",
    data_files={"train": "data/sft_train.jsonl", "validation": "data/sft_val.jsonl"},
)
train = data["train"].shuffle(seed=42)
if MAX_EXAMPLES:
    train = train.select(range(MAX_EXAMPLES))
validation = data["validation"].select(range(200))

# LoRA: freeze the model and train only small extra matrices on the attention layers.
lora = LoraConfig(
    r=16,                 # size of the extra matrices (bigger = more to learn, more memory)
    lora_alpha=32,        # how strongly the extra matrices count
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    task_type="CAUSAL_LM",
)

config = SFTConfig(
    output_dir=OUTPUT,
    num_train_epochs=1,
    learning_rate=2e-4,              # LoRA can use a higher rate than full fine-tuning
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,   # 4 x 4 = 16 examples per update
    gradient_checkpointing=True,     # saves memory (4GB card)
    fp16=True,
    max_length=512,
    completion_only_loss=True,       # the loss counts only the supporter's reply
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=100,
    save_strategy="no",
    report_to="none",
    seed=42,
    model_init_kwargs={"torch_dtype": torch.float16, "use_kernels": False},
)

trainer = SFTTrainer(
    model=MODEL,
    args=config,
    train_dataset=train,
    eval_dataset=validation,
    peft_config=lora,
)
trainer.train()
trainer.save_model(OUTPUT)  # saves only the LoRA weights (a few MB)
print("Saved LoRA weights to", OUTPUT)
