"""Module 9 Activity: fine-tune GPT2 (openai-community/gpt2) for question answering on Nectar.

Run from the project root:
    uv run python -m app.train_llm
"""
import argparse

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from app.llm_model import (
    MAX_LEN, SFT_MODEL_PATH, LLMGenerator, format_prompt, freeze_all_but_last_layers,
    get_device, load_model, load_tokenizer, save_trained_layers,
)
from app.nectar_data import load_nectar_pairs

N_TRAIN = 3000
N_TEST = 200
EPOCHS = 2
BATCH_SIZE = 8
LR = 5e-5


class QADataset(Dataset):
    """Each example is "Question: ...\\nAnswer: ...<eos>". The loss is only computed on the answer."""

    def __init__(self, pairs, tokenizer):
        self.examples = []
        for question, answer in pairs:
            prompt_ids = tokenizer(format_prompt(question))["input_ids"]
            answer_ids = tokenizer(" " + answer)["input_ids"] + [tokenizer.eos_token_id]
            input_ids = (prompt_ids + answer_ids)[:MAX_LEN]
            labels = ([-100] * len(prompt_ids) + answer_ids)[:MAX_LEN]
            self.examples.append((input_ids, labels))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


def make_collate_fn(pad_id):
    def collate(batch):
        max_len = max(len(ids) for ids, _ in batch)
        input_ids, labels, attention = [], [], []
        for ids, labs in batch:
            pad = max_len - len(ids)
            input_ids.append(ids + [pad_id] * pad)
            labels.append(labs + [-100] * pad)  # padding is ignored by the loss
            attention.append([1] * len(ids) + [0] * pad)
        return torch.tensor(input_ids), torch.tensor(labels), torch.tensor(attention)
    return collate


def evaluate(model, data_loader, device):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for input_ids, labels, attention in data_loader:
            out = model(input_ids=input_ids.to(device), attention_mask=attention.to(device),
                        labels=labels.to(device))
            total += out.loss.item()
    model.train()
    return total / max(len(data_loader), 1)


def train_llm(model, train_loader, test_loader, optimizer, device, epochs):
    model.train()
    for epoch in range(epochs):
        total = 0.0
        progress = tqdm(train_loader, ncols=100, desc=f"Epoch {epoch + 1}/{epochs}")
        for step, (input_ids, labels, attention) in enumerate(progress):
            optimizer.zero_grad()
            # Hugging Face shifts the labels inside the model, so labels = input ids (next-token loss)
            out = model(input_ids=input_ids.to(device), attention_mask=attention.to(device),
                        labels=labels.to(device))
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += out.loss.item()
            progress.set_postfix({"avg loss": f"{total / (step + 1):.4f}"})
        print(f"Epoch {epoch + 1}: train loss {total / len(train_loader):.4f}, "
              f"test loss {evaluate(model, test_loader, device):.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--n-train", type=int, default=N_TRAIN)
    args = parser.parse_args()

    device = get_device()
    print("Device:", device)

    print("Downloading Nectar examples (streaming)...")
    pairs = load_nectar_pairs(args.n_train + N_TEST)
    train_pairs, test_pairs = pairs[:args.n_train], pairs[args.n_train:]
    print(f"Train: {len(train_pairs)}, test: {len(test_pairs)}")

    tokenizer = load_tokenizer()
    collate = make_collate_fn(tokenizer.pad_token_id)
    train_loader = DataLoader(QADataset(train_pairs, tokenizer), batch_size=BATCH_SIZE,
                              shuffle=True, collate_fn=collate)
    test_loader = DataLoader(QADataset(test_pairs, tokenizer), batch_size=BATCH_SIZE,
                             collate_fn=collate)

    # The "base model": pre-trained GPT2 from Hugging Face
    model = load_model(device=device)
    freeze_all_but_last_layers(model)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)

    print(f"Test loss before fine-tuning: {evaluate(model, test_loader, device):.4f}")
    train_llm(model, train_loader, test_loader, optimizer, device, args.epochs)
    save_trained_layers(model, SFT_MODEL_PATH)

    generator = LLMGenerator(SFT_MODEL_PATH, device)
    for q in ["What is machine learning?", "How do I make a cup of tea?"]:
        print(f"\nQ: {q}\nA: {generator.generate(q, seed=0)}")


if __name__ == "__main__":
    main()