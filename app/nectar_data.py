"""Loads single-turn question/answer pairs from the Nectar dataset (berkeley-nest/Nectar).

Each Nectar row has a prompt like "\\n\\nHuman: <question>\\n\\nAssistant: " and a list of
answers from several chat models, ranked from 1 (best) to 7. We keep the best answer.
The dataset is large, so we stream it and stop once we have enough examples.
"""
from datasets import load_dataset


def parse_row(row, max_question_chars=300, max_answer_chars=600):
    prompt = row["prompt"]
    if prompt.count("Human:") != 1:  # skip multi-turn conversations
        return None
    question = prompt.split("Human:", 1)[1].split("Assistant:", 1)[0].strip()
    best = min(row["answers"], key=lambda a: a["rank"])
    answer = best["answer"].strip()
    if not question or not answer:
        return None
    if len(question) > max_question_chars or len(answer) > max_answer_chars:
        return None  
    return question, answer


def load_nectar_pairs(n, skip=0):
    """Return n (question, answer) pairs, after skipping the first `skip` valid pairs."""
    stream = load_dataset("berkeley-nest/Nectar", split="train", streaming=True)
    pairs, seen = [], 0
    for row in stream:
        pair = parse_row(row)
        if pair is None:
            continue
        seen += 1
        if seen <= skip:
            continue
        pairs.append(pair)
        if len(pairs) >= n:
            break
    return pairs