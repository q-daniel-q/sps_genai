"""GPT2 question-answering model shared by the SFT (Module 9) and RL (Assignment 5) code.

GPT2 has 12 transformer blocks. To keep the saved weights small enough for GitHub
(the full model is about 500MB, GitHub allows 100MB per file), we only fine-tune the
last N_TRAIN_LAYERS blocks plus the final layer norm. We save only those weights
(in float16) and load them on top of the original pre-trained GPT2 at run time.
"""
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = os.environ.get("LLM_BASE_MODEL", "openai-community/gpt2")
N_TRAIN_LAYERS = 2
MAX_LEN = 256

SFT_MODEL_PATH = "app/models/gpt2_qa.pth"   # Module 9: fine-tuned on Nectar
RL_MODEL_PATH = "app/models/gpt2_rl.pth"    # Assignment 5: post-trained with RL


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def format_prompt(question):
    """Every question is turned into the same template, in training and at inference."""
    return f"Question: {question.strip()}\nAnswer:"


def load_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.pad_token = tokenizer.eos_token  # GPT2 has no pad token
    return tokenizer


def trainable_prefixes(model):
    n_layers = model.config.n_layer
    blocks = [f"transformer.h.{i}." for i in range(n_layers - N_TRAIN_LAYERS, n_layers)]
    return tuple(blocks + ["transformer.ln_f."])


def freeze_all_but_last_layers(model):
    """Only the last N_TRAIN_LAYERS blocks and the final layer norm are trained."""
    prefixes = trainable_prefixes(model)
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith(prefixes)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {n_train:,} of {n_total:,}")


def save_trained_layers(model, path):
    prefixes = trainable_prefixes(model)
    weights = {k: v.detach().half().cpu() for k, v in model.state_dict().items() if k.startswith(prefixes)}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(weights, path)
    print(f"Saved {len(weights)} tensors to {path}")


def load_model(weights_path=None, device=None):
    """Pre-trained GPT2, with our fine-tuned last layers on top if weights_path exists."""
    device = device or get_device()
    # "eager" attention: the default (sdpa) does not support dropout on Apple MPS during training
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, attn_implementation="eager")
    if weights_path and os.path.exists(weights_path):
        weights = torch.load(weights_path, map_location="cpu")
        weights = {k: v.float() for k, v in weights.items()}
        model.load_state_dict(weights, strict=False)
        print(f"Loaded fine-tuned layers from {weights_path}")
    elif weights_path:
        print(f"WARNING: {weights_path} not found, using the original GPT2")
    return model.to(device)


class LLMGenerator:
    """Used by the API: answers a question with a fine-tuned GPT2."""

    def __init__(self, weights_path, device=None):
        self.device = device or get_device()  # MPS on a Mac, CPU inside Docker
        self.tokenizer = load_tokenizer()
        self.model = load_model(weights_path, self.device)
        self.model.eval()

    @torch.no_grad()
    def generate(self, question, max_new_tokens=60, temperature=0.7, seed=None):
        if seed is not None:
            torch.manual_seed(seed)
        inputs = self.tokenizer(format_prompt(question), return_tensors="pt").to(self.device)
        output = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=0.9,
            repetition_penalty=1.2,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        new_tokens = output[0, inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()