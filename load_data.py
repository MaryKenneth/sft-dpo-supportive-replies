"""Step 1 of SFT: turn ESConv conversations into training examples.

ESConv: Liu et al., ACL 2021, https://github.com/thu-coai/Emotional-Support-Conversation
Licence: CC BY-NC 4.0, academic use. The data is downloaded here, never committed.
"""
import json
import random
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/thu-coai/Emotional-Support-Conversation/main/ESConv.json"
DATA = Path("data")
ROLES = {"seeker": "user", "supporter": "assistant"}
MAX_PROMPT_TURNS = 9  # keep it odd, so a trimmed prompt still starts with the user


def download():
    DATA.mkdir(exist_ok=True)
    path = DATA / "ESConv.json"
    if not path.exists():
        print("Downloading ESConv...")
        urllib.request.urlretrieve(URL, path)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------- WORKED EXAMPLE (read this one) ----------
def merge_turns(dialog):
    """Rename speakers to user/assistant and join back-to-back messages.

    People often send two messages in a row. A chat model expects the
    two sides to take turns, so we glue those messages together.
    """
    turns = []
    for message in dialog:
        role = ROLES[message["speaker"]]
        text = message["content"].strip()
        if not text:
            continue
        if turns and turns[-1]["role"] == role:
            turns[-1]["content"] += " " + text
        else:
            turns.append({"role": role, "content": text})
    # A training example must start with the person asking for support.
    if turns and turns[0]["role"] == "assistant":
        turns = turns[1:]
    return turns


# ---------- YOUR TURN ----------
def make_examples(turns):
    """Return one example for EVERY assistant turn in the conversation.

    Each example is a dictionary with two keys:
        "prompt":     all the turns BEFORE that assistant turn (a list)
        "completion": a list holding just that assistant turn

    For turns = [user1, assistant1, user2, assistant2] you should return:
        {"prompt": [user1],                    "completion": [assistant1]}
        {"prompt": [user1, assistant1, user2], "completion": [assistant2]}

    Hint: loop with  for i, turn in enumerate(turns):
    """

    examples = []
    for i, turn in enumerate(turns):
        if turn["role"] == "assistant":
            examples.append({
                "prompt": turns[:i],      # conversation history up to this point
                "completion": [turn],     # the assistant turn itself
            })
    return examples


def check_make_examples():
    u1, a1 = {"role": "user", "content": "u1"}, {"role": "assistant", "content": "a1"}
    u2, a2 = {"role": "user", "content": "u2"}, {"role": "assistant", "content": "a2"}
    expected = [
        {"prompt": [u1], "completion": [a1]},
        {"prompt": [u1, a1, u2], "completion": [a2]},
    ]
    got = make_examples([u1, a1, u2, a2])
    assert got == expected, f"Not quite.\nExpected: {expected}\nGot:      {got}"
    assert make_examples([u1]) == [], "A conversation with no reply should give no examples."
    print("make_examples passed the check.")


def build(conversations):
    examples = []
    for conversation in conversations:
        for example in make_examples(merge_turns(conversation["dialog"])):
            example["prompt"] = example["prompt"][-MAX_PROMPT_TURNS:]
            examples.append(example)
    return examples


def save(examples, name):
    with open(DATA / name, "w", encoding="utf-8") as f:
        for example in examples:
            f.write(json.dumps(example, ensure_ascii=False) + "\n")
    print(f"Saved {len(examples)} examples to {DATA / name}")


def main():
    check_make_examples()
    conversations = download()
    # Split by conversation, so no conversation is in both files.
    random.Random(42).shuffle(conversations)
    n_val = len(conversations) // 20  # 5% to watch the training loss
    save(build(conversations[n_val:]), "sft_train.jsonl")
    save(build(conversations[:n_val]), "sft_val.jsonl")


if __name__ == "__main__":
    main()
