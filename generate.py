"""Reply to the test set. Same settings as baseline.py, so scores can be compared.

Usage:
    python generate.py                       -> original model, writes baseline2_replies.csv
    python generate.py sft_model sft         -> model with LoRA weights from sft_model, writes sft_replies.csv
    python generate.py dpo_model dpo sft_merged -> DPO weights on top of the merged SFT model
"""
import csv
import re
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
adapter = sys.argv[1] if len(sys.argv) > 1 else None
name = sys.argv[2] if len(sys.argv) > 2 else "baseline2"
if len(sys.argv) > 3:
    MODEL = sys.argv[3]


def read_test_set(path):
    items, current = [], None
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line.startswith("ID:"):
                current = line.split(":", 1)[1].strip()
            match = re.match(r"(English|Pidgin [ab])[^:]*:\s*(.+)", line)
            if current and match:
                items.append((current, match.group(1), match.group(2)))
    return items


device = "cuda" if torch.cuda.is_available() else "cpu"
print("Running on", device)
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16)
if adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, adapter)
model = model.to(device).eval()

rows = []
for test_id, version, message in read_test_set("test_set.txt"):
    chat = [{"role": "user", "content": message}]
    text = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=512, do_sample=False)
    reply = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    rows.append([test_id, version, message, reply.strip()])
    print(test_id, version, "done")

with open(f"{name}_replies.csv", "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow(["id", "version", "message", "reply"])
    writer.writerows(rows)
print("Saved", len(rows), "replies to", f"{name}_replies.csv")
