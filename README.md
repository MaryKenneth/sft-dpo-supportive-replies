# SFT and DPO on a small language model: supportive replies

A small pilot project. I fine-tuned `Qwen2.5-0.5B-Instruct` in two steps, first with supervised fine-tuning (SFT) and then with Direct Preference Optimisation (DPO), both with LoRA and the TRL library. I tested each stage on the same 30 test messages (10 messages, each in English and in two Nigerian Pidgin versions).

**This is a learning and research pilot. It is not a mental health tool and must not be used with real people in distress.** No real user data is used.

## Main results

Scored out of 150 (30 replies, 5 checks each, 1 point per check):

| Check | Original model | After SFT | After SFT + DPO |
|---|---|---|---|
| Names the feeling | 19 | 11 | 26 |
| Does not judge | 28 | 29 | 30 |
| Asks a question | 0 | 25 | 30 |
| Says who to go to if it continues | 18 | 0 | 0 |
| Understood the message | 13 | 1 | 16 |
| **Total (of 150)** | **78** | **66** | **102** |

By version (out of 50): English 26 / 23 / 35, Pidgin a 27 / 21 / 35, Pidgin b 25 / 22 / 32.

What happened, in short:
- **SFT** made replies short (about 14 words on average) and made the model ask a question, but replies became generic and the model lost the habit of pointing to other support.
- **DPO** raised the score, mostly because replies named the feelings and the situation more often. But it also made replies long again (about 115 words), made them ask 3 to 4 questions each, and repeated "overwhelmed" in 20 of 30 replies. No DPO reply said who to go to if things continue.
- The score is a rough guide. With 30 replies it cannot show small differences. See the limitations below.

All replies and scores are in `results/`.

## How it works

| File | What it does |
|---|---|
| `load_data.py` | Downloads ESConv and turns each supporter reply into one training example (earlier turns as the prompt) |
| `train_sft.py` | SFT with LoRA. The loss counts only the supporter's reply |
| `prepare_dpo.py` | Builds (prompt, chosen, rejected) pairs from PsychoCounsel-Preference |
| `train_dpo.py` | Merges the SFT weights into the model, then trains DPO with new LoRA weights on top |
| `generate.py` | Writes replies to the 30 test messages with greedy decoding, so stages can be compared |
| `test_set.txt` | The 10 test messages in English and two Pidgin versions each |

Run order:

```
pip install torch transformers trl peft datasets accelerate
python load_data.py
python train_sft.py
python generate.py sft_model sft
python prepare_dpo.py
python train_dpo.py
python generate.py dpo_model dpo sft_merged
python generate.py                      # the original model, for the baseline
```

Everything was run on a laptop with a 4 GB RTX GPU, with Python packages at these versions: torch 2.14.1 (CUDA 12.6), transformers 5.27.1, trl 1.20.0, peft 0.22.0, datasets 5.2.0. Newer or older TRL versions may need small changes to argument names.

## Settings

**SFT.** Data: ESConv, 13,870 training examples (split by conversation, so no conversation is in both training and validation). The run used 5,000 of them, 1 epoch. LoRA r=16, alpha=32, on the attention layers (q, k, v, o), about 2 million trainable weights. Learning rate 2e-4, batch 4 with 4 accumulation steps (16 per update), max length 512, fp16. Validation loss went from 2.52 to 2.50 over the first two checks.

**DPO.** Data: 3,000 pairs from PsychoCounsel-Preference, plus 100 for validation. Pairs were kept only if the chosen reply was rated at least 1 point higher on average than the rejected one, was rated safe (4 or more), and everything was under 130 words. LoRA as above, learning rate 5e-5, beta 0.1, batch 1 with 16 accumulation steps, max length 384, 1 epoch. By the end, the reward accuracy on validation pairs was about 0.99.

## The five checks

Each reply gets 0 or 1 for each check:
1. **Names the feeling:** it names the feeling or situation the person described. A generic "sorry to hear that" scores 0.
2. **Does not judge:** it does not blame the person or put the cause on their beliefs or choices.
3. **Asks a question:** it asks a direct question that invites the person to say more. (It counts any such question, not exactly one. See limitations.)
4. **Says who to go to if it continues:** it says where to turn if things continue, get worse or feel too hard.
5. **Understood the message:** it responds to all the main points of the message.

The scores were first drafted by an AI assistant (Claude) using these rules, then reviewed by me. I scored 9 of the SFT and DPO replies on my own before looking, and my scores matched in all but one cell. The English test messages were drafted with the help of an AI assistant. "Pidgin a" was written by me, and "Pidgin b" is from an English-to-Pidgin translation website.

## What the DPO training pairs look like

I checked the 3,000 pairs after seeing the 0.99 accuracy. The chosen and rejected replies differ in easy surface ways:
- Chosen replies are longer: 92 words on average against 72 (chosen is longer in 70% of pairs).
- Chosen replies ask more questions: 1.75 question marks per reply against 0.30.
- 26% of chosen replies start with "It sounds like", against 9% of rejected ones. 13% of rejected replies start with "As a psychotherapist,".

So the model can score high accuracy by learning a style (warm opening, longer, more questions), which matches what appeared in the DPO replies.

## Limitations

- **Tiny test.** 10 messages, 30 replies, one scorer plus AI-drafted scores. No statistics, one training run, one seed. The totals show direction only.
- **The checks are blunt.** They do not measure length, how many questions a reply asks (DPO replies average 3.5, and 25 of 30 ask three or more), repeated phrases, or invented details (for example, one DPO reply refers to a "last conversation").
- **No model suggests support.** After SFT and DPO, 0 of 30 replies say who to go to if things continue. Neither dataset taught this.
- **DPO learned a style shortcut,** as shown above, and the preference data comes from other models' replies, not from the model being trained.
- **English only in training.** No Pidgin was used for training. Pidgin results show how English training carries over, and some Pidgin replies misread the meaning (for example, T03 Pidgin b and T07).
- **Small model, partial training.** 0.5B parameters, 5,000 of 13,870 SFT examples, 1 epoch each. I did not test DPO without SFT, so I cannot say SFT was needed.
- **No clinical review.** Nothing here has been checked by a clinician.

## Data, licences and credits

- **ESConv:** Liu et al., "Towards Emotional Support Dialog Systems", ACL 2021. https://github.com/thu-coai/Emotional-Support-Conversation (CC BY-NC 4.0).
- **PsychoCounsel-Preference:** Psychotherapy-LLM, arXiv 2502.19731. https://huggingface.co/datasets/Psychotherapy-LLM/PsychoCounsel-Preference (CC BY-NC 4.0).
- **Model:** Qwen2.5-0.5B-Instruct, Qwen team (Apache 2.0).
- Both datasets are for non-commercial use. They are downloaded by the scripts and are not included in this repository. The trained weights are not published.
- Code: MIT licence (see `LICENSE`).

## Author

Mary Ogbuka Kenneth
