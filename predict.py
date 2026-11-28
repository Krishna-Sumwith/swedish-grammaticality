"""Score Swedish text from JSONL using a fine-tuned Transformers checkpoint."""

import argparse
from itertools import islice
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MAX_LENGTH = 512
DEFAULT_MODEL = Path(__file__).resolve().parent / "runs" / "submission"
MODEL_ID = "Sumwith/swedish-grammaticality"
REVISION = "340f3901cb1fe996da4e96d66ced132bfb028891"
CPU_BATCHES_PER_WINDOW = 16


def batches(rows, size):
    iterator = iter(rows)
    while batch := list(islice(iterator, size)):
        yield batch


def load_model(checkpoint, device, revision=None):
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint, revision=revision, attn_implementation="sdpa"
    )
    if model.config.num_labels != 1:
        raise ValueError("The checkpoint must have exactly one output logit")
    return tokenizer, model.to(device).eval()


def encode(tokenizer, texts, device, max_length):
    return tokenizer(
        texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
    ).to(device)


@torch.inference_mode()
def score_texts(tokenizer, model, texts, batch_size, max_length=MAX_LENGTH):
    for batch in batches(texts, batch_size):
        tokens = encode(tokenizer, batch, model.device, max_length)
        logits = model(**tokens).logits[:, 0]
        yield from logits.float().sigmoid().tolist()


def score_rows(tokenizer, model, rows, batch_size, max_length, sort_by_length):
    order = range(len(rows))
    if sort_by_length:
        order = sorted(order, key=lambda index: len(rows[index]["text"]))
    texts = (rows[index]["text"] for index in order)
    scores = [0.0] * len(rows)
    for index, score in zip(order, score_texts(tokenizer, model, texts, batch_size, max_length), strict=True):
        scores[index] = score
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", help="Checkpoint directory or Hub ID")
    parser.add_argument("--revision", help="Optional Hub commit for --model")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH, help="Token limit (default: %(default)s)")
    args = parser.parse_args()
    if args.batch_size < 1 or args.cpu_threads < 1:
        parser.error("batch size and CPU thread count must be positive")
    if args.max_length < 2:
        parser.error("--max-length must be at least 2")
    if args.input.resolve() == args.output.resolve():
        parser.error("input and output must be different files")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = args.model or os.getenv("SWEDISH_GRAMMAR_MODEL") or MODEL_ID or DEFAULT_MODEL
    revision = args.revision or os.getenv("SWEDISH_GRAMMAR_REVISION")
    if checkpoint == MODEL_ID and revision is None:
        revision = REVISION

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(args.cpu_threads)
    sort_by_length = device == "cpu"
    window_size = args.batch_size * CPU_BATCHES_PER_WINDOW if sort_by_length else args.batch_size

    temporary = None
    try:
        with args.input.open(encoding="utf-8") as source, NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=args.output.parent, delete=False
        ) as output:
            temporary = Path(output.name)
            rows = (json.loads(line) for line in source)
            tokenizer = model = None
            for batch in batches(rows, window_size):
                if model is None:
                    tokenizer, model = load_model(checkpoint, device, revision)
                scores = score_rows(
                    tokenizer, model, batch, args.batch_size, args.max_length, sort_by_length
                )
                for row, score in zip(batch, scores, strict=True):
                    output.write(json.dumps(
                        {"id": row["id"], "score": score}, ensure_ascii=False, allow_nan=False
                    ) + "\n")
        temporary.replace(args.output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
