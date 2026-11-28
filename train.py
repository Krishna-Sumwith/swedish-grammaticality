"""Fine-tune ModernBERT on binary or graded targets with the same training recipe."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import random
from time import perf_counter

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from transformers import (
    AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup, set_seed,
)

from predict import batches, encode
from prepare_data import SEED, TRAIN_SIZE

BASE_MODEL = "AI-Sweden-Models/ModernBERT-base"
BASE_REVISION = "0bf738233da3c1bd32bc88cdbeb2c2c01dbac0eb"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/prepared/train.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("runs/submission"))
    parser.add_argument("--target", choices=("binary", "graded"), default="binary")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--train-size", type=int, default=TRAIN_SIZE, help="Use 0 for all rows")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.train_size < 0 or min(args.epochs, args.batch_size, args.max_length) < 1:
        parser.error("invalid training size, epoch count, batch size, or sequence length")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("the output directory must be empty")

    set_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 1))

    snapshot = args.data.read_bytes()
    rows = [json.loads(line) for line in snapshot.splitlines()]
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    rows = rows[:args.train_size] if args.train_size else rows
    if not rows:
        parser.error("training data is empty")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, revision=BASE_REVISION, num_labels=1, attn_implementation="sdpa"
    ).to(device)
    model.config.grading_max_length = args.max_length
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    steps = args.epochs * ((len(rows) + args.batch_size - 1) // args.batch_size)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.06 * steps), steps)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler(device, enabled=use_amp)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    field = "label" if args.target == "binary" else "target"
    hardware = torch.cuda.get_device_name(0) if use_amp else "CPU"
    print(f"Training on {hardware} with {len(rows)} rows and {steps} steps", flush=True)

    start = perf_counter()
    step = 0
    for epoch in range(args.epochs):
        rng.shuffle(rows)
        for batch in batches(rows, args.batch_size):
            tokens = encode(tokenizer, [row["text"] for row in batch], device, args.max_length)
            targets = torch.tensor([row[field] for row in batch], dtype=torch.float32, device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
                logits = model(**tokens).logits[:, 0]
                loss = loss_fn(logits, targets)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= previous_scale:
                scheduler.step()
            step += 1
            if step == 1 or step % 100 == 0 or step == steps:
                print(
                    f"Epoch {epoch + 1} step {step}/{steps} | loss {loss.item():.4f} "
                    f"| elapsed {perf_counter() - start:.1f}s",
                    flush=True,
                )

    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    metadata = {
        "arguments": vars(args),
        "source_model": BASE_MODEL,
        "source_revision": BASE_REVISION,
        "training_file_sha256": sha256(snapshot).hexdigest(),
        "training_rows": len(rows),
        "device": hardware,
        "torch_version": torch.__version__,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "elapsed_seconds": round(perf_counter() - start, 2),
    }
    (args.output / "training.json").write_text(
        json.dumps(metadata, default=str, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
