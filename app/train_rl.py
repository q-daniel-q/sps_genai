"""Assignment 5: post-train the fine-tuned GPT2 with reinforcement learning (REINFORCE).

Goal format: every answer should start with "Sure" and be a short, complete answer
(the model stops on its own within MAX_NEW_TOKENS tokens instead of being cut off).

We picked "Sure" because the fine-tuned model already starts about 10% of its answers
with it. REINFORCE can only reward behavior the policy sometimes produces, so RL turns
"sometimes" into "almost always". (A first try with "Great question!" got reward 0 at
every step: the model never said it, so there was nothing to reinforce.)

The training algorithm is the policy gradient from the Module 11 code:
    1. the policy (our GPT2) generates answers by sampling, one token = one action
    2. a reward function scores each finished answer
    3. loss = -(log prob of the answer * weight), so answers with high reward become more likely
As weight we use (reward - batch average) / batch std (a baseline). This keeps the same
gradient direction but makes training much less noisy.

Run from the project root (after app.train_llm):
    uv run python -m app.train_rl
"""
import argparse
import random
import re

import numpy as np
import torch
from tqdm import tqdm

from app.llm_model import (
    RL_MODEL_PATH, SFT_MODEL_PATH, LLMGenerator, format_prompt, freeze_all_but_last_layers,
    get_device, load_model, load_tokenizer, save_trained_layers,
)
from app.nectar_data import load_nectar_pairs

START_WORD = "sure"

STEPS = 200
BATCH_SIZE = 8
LR = 5e-5
MAX_NEW_TOKENS = 64
N_PROMPTS = 500


def to_words(text):
    return re.findall(r"[a-z']+", text.lower())


def format_reward(text, finished):
    """start: 5 points if the first word is "Sure"
    end:   5 points if the answer finished on its own (not cut off at MAX_NEW_TOKENS)
    bonus: 5 points if both are true and there is a real answer (at least 5 words)
    """
    words = to_words(text)
    start = len(words) > 0 and words[0] == START_WORD
    reward = 5.0 * start + 5.0 * finished
    if start and finished and len(words) >= 5:
        reward += 5.0
    return reward


class Policy:
    """Same structure as the Policy class in the Module 11 code, using GPT2 as the model."""

    def __init__(self, model, tokenizer, optimizer, device):
        self.model = model
        self.tokenizer = tokenizer
        self.optimizer = optimizer
        self.device = device

    def get_actions(self, questions):
        """Sample one answer per question. Returns the token ids and the prompt length."""
        prompts = [format_prompt(q) for q in questions]
        enc = self.tokenizer(prompts, return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            sequences = self.model.generate(
                **enc, do_sample=True, temperature=1.0, top_k=50,
                max_new_tokens=MAX_NEW_TOKENS, pad_token_id=self.tokenizer.eos_token_id,
            )
        return sequences, enc["attention_mask"]

    def log_probs(self, sequences, prompt_mask):
        """Sum of log pi(a_t | s_t) over the generated tokens of each answer."""
        prompt_len = prompt_mask.shape[1]
        response = sequences[:, prompt_len:]
        # keep the tokens up to and including the first end-of-text token
        is_eos = (response == self.tokenizer.eos_token_id).long()
        after_eos = (is_eos.cumsum(dim=1) - is_eos) > 0
        response_mask = (~after_eos).long()
        finished = is_eos.sum(dim=1) > 0

        attention = torch.cat([prompt_mask, response_mask], dim=1)
        position_ids = (attention.cumsum(dim=1) - 1).clamp(min=0)
        logits = self.model(input_ids=sequences, attention_mask=attention,
                            position_ids=position_ids).logits
        logits = logits[:, prompt_len - 1:-1]  # logits that predicted each response token
        token_logp = torch.log_softmax(logits.float(), dim=-1)
        token_logp = token_logp.gather(2, response.unsqueeze(-1)).squeeze(-1)
        return (token_logp * response_mask).sum(dim=1), response_mask, finished

    def compute_loss(self, logp, weights):
        return -(logp * weights).mean()

    def train_one_step(self, questions):
        sequences, prompt_mask = self.get_actions(questions)
        logp, response_mask, finished = self.log_probs(sequences, prompt_mask)

        texts = self.tokenizer.batch_decode(sequences[:, prompt_mask.shape[1]:], skip_special_tokens=True)
        rewards = torch.tensor([format_reward(t, f) for t, f in zip(texts, finished.tolist())],
                               dtype=torch.float32, device=self.device)
        # baseline: better than average -> pushed up, worse -> pushed down (scaled to std 1)
        weights = (rewards - rewards.mean()) / (rewards.std() + 1e-6)

        self.optimizer.zero_grad()
        loss = self.compute_loss(logp, weights)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        return loss.item(), rewards.tolist(), texts


def evaluate_format(generator, questions):
    """Share of answers that start with "Sure"."""
    hits = [to_words(generator.generate(q, seed=i))[:1] == [START_WORD] for i, q in enumerate(questions)]
    return float(np.mean(hits))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--resume", action="store_true", help="continue from the saved RL model")
    args = parser.parse_args()

    device = get_device()
    print("Device:", device)
    random.seed(0)
    torch.manual_seed(0)

    # Questions that were not used for fine-tuning (train_llm uses the first 3200)
    print("Downloading Nectar questions (streaming)...")
    questions = [q for q, _ in load_nectar_pairs(N_PROMPTS, skip=4000)]
    print(f"{len(questions)} questions for RL")

    tokenizer = load_tokenizer()
    tokenizer.padding_side = "left"  # needed to generate a batch with a decoder-only model
    start_path = RL_MODEL_PATH if args.resume else SFT_MODEL_PATH
    model = load_model(start_path, device)
    model.eval()  # no dropout during RL; gradients still flow
    freeze_all_but_last_layers(model)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)
    policy = Policy(model, tokenizer, optimizer, device)

    reward_history = []
    progress = tqdm(range(args.steps), ncols=100, desc="RL")
    for step in progress:
        batch = random.sample(questions, BATCH_SIZE)
        loss, rewards, texts = policy.train_one_step(batch)
        reward_history.append(np.mean(rewards))
        progress.set_postfix({"avg reward (last 20)": f"{np.mean(reward_history[-20:]):.2f}"})
        if step % 25 == 0 or step == args.steps - 1:
            best = int(np.argmax(rewards))
            tqdm.write(f"step {step}: avg reward {np.mean(rewards):.2f}, best answer: {texts[best][:120]!r}")
        if (step + 1) % 100 == 0:
            save_trained_layers(model, RL_MODEL_PATH)
    save_trained_layers(model, RL_MODEL_PATH)

    # Compare before and after on questions the RL step did not see
    test_questions = ["What is machine learning?", "How do I make a cup of tea?",
                      "Why is the sky blue?", "What are good habits for studying?"]
    for name, path in [("Before RL", SFT_MODEL_PATH), ("After RL", RL_MODEL_PATH)]:
        generator = LLMGenerator(path, device)
        print(f"\n===== {name}: starts with Sure {evaluate_format(generator, test_questions):.0%} =====")
        for q in test_questions[:2]:
            print(f"Q: {q}\nA: {generator.generate(q, seed=0)}\n")


if __name__ == "__main__":
    main()