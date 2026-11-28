"""Build reproducible training and evaluation splits from DaLAJ-GED 2.0."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import random
import unicodedata
from urllib.request import urlretrieve
from zipfile import ZipFile

ARCHIVE_URL = (
    "https://svn.spraakbanken.gu.se/sb-arkiv/pub/dalaj/"
    "dalaj-ged-superlim/dalaj-ged-superlim.zip"
)
ARCHIVE_SHA256 = "7f40e1ea3ac11bb33263d1b81f4158ff9b438d3263006362247072acf95f0146"
SEED = 42
TRAIN_SIZE = 10000


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def read_source(archive, split):
    member = f"dalaj-ged-superlim/dalaj-ged-superlim_{split}.jsonl"
    with archive.open(member) as stream:
        for index, line in enumerate(stream):
            raw = json.loads(line)
            text = raw["sentence"]
            good = raw["label"] == "correct"
            meta = raw["meta"]
            edit = None
            clean = text if good else None
            if not good:
                start, stop = (meta["error_span"][field] for field in ("start", "stop"))
                original = meta["confusion_pair"]["incorrect_span"]
                correction = meta["confusion_pair"]["correction"]
                if (
                    isinstance(start, int) and isinstance(stop, int)
                    and 0 <= start <= stop <= len(text)
                    and isinstance(original, str) and isinstance(correction, str)
                    and text[start:stop] == original and original != correction
                ):
                    candidate = text[:start] + correction + text[stop:]
                    if normalize(candidate) and normalize(candidate) != normalize(text):
                        clean = candidate
                        edit = (start, start + len(correction), original)

            family = normalize(clean if clean is not None else text)
            category = meta["error_label"]
            target = 0.95 if good else 0.45
            if not good and category == "O":
                target = 0.65
            yield {
                "id": f"dalaj-{split}-{index}",
                "text": text,
                "label": int(good),
                "target": target,
                "group": sha256(family.encode()).hexdigest(),
                "source": meta["data_source"],
                "error": category,
                "corrected_text": clean if edit is not None else None,
            }, edit


def filter_split(records, blocked):
    seen = set()
    filtered = []
    for row, edit in records:
        text = normalize(row["text"])
        if not text or row["group"] in blocked or text in blocked or text in seen:
            continue
        filtered.append((row, edit))
        seen.add(text)
    return filtered


def add_blocked(blocked, rows):
    for row, _ in rows:
        blocked.update((row["group"], normalize(row["text"])))


def make_training_rows(records, blocked, max_synthetic):
    rows = [row for row, _ in records]
    seen = {normalize(row["text"]) for row in rows} | blocked
    attested_clean = {normalize(row["text"]) for row in rows if row["label"]}
    edits_by_clean = defaultdict(list)
    for row, edit in records:
        clean = row["corrected_text"]
        categories = set(row["error"].split(", "))
        if (
            edit is not None and normalize(clean) in attested_clean
            and categories.intersection({"M", "S"}) and categories <= {"M", "S", "O"}
        ):
            edits_by_clean[clean].append((row, edit))

    synthetic = []
    for clean, edits in edits_by_clean.items():
        for (row, first), (other, second) in combinations(edits, 2):
            left, right = sorted((first, second))
            if left[1] >= right[0]:
                continue
            text = clean[:left[0]] + left[2] + clean[left[1]:right[0]] + right[2] + clean[right[1]:]
            key = normalize(text)
            if not key or key in seen:
                continue
            seen.add(key)
            synthetic.append({
                "id": f"combined-{row['id']}-{other['id']}",
                "text": text,
                "label": 0,
                "target": 0.20,
                "group": row["group"],
                "source": "DaLAJ training edits combined",
                "error": f"{row['error']} + {other['error']}",
                "corrected_text": clean,
            })
            break

    random.Random(SEED).shuffle(synthetic)
    return rows + synthetic[:max_synthetic]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path(".cache/dalaj.zip"))
    parser.add_argument("--output", type=Path, default=Path("data/prepared"))
    parser.add_argument("--max-synthetic", type=int, default=2500)
    args = parser.parse_args()
    if args.max_synthetic < 0:
        parser.error("--max-synthetic must be non-negative")
    if not args.archive.is_file():
        args.archive.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(ARCHIVE_URL, args.archive)
    if sha256(args.archive.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("DaLAJ archive checksum differs from the pinned release")

    blocked = set()
    dataset = {}
    with ZipFile(args.archive) as archive:
        for split in ("test", "dev", "train"):
            records = filter_split(read_source(archive, split), blocked)
            if split == "train":
                dataset[split] = make_training_rows(records, blocked, args.max_synthetic)
            else:
                dataset[split] = [row for row, _ in records]
                add_blocked(blocked, records)

    args.output.mkdir(parents=True, exist_ok=True)
    for split, rows in dataset.items():
        write_jsonl(args.output / f"{split}.jsonl", rows)
        print(split, len(rows), dict(Counter(row["target"] for row in rows)))
    sample = dataset["train"].copy()
    random.Random(SEED).shuffle(sample)
    (args.output / "train_sample_ids.txt").write_text(
        "".join(f"{row['id']}\n" for row in sample[:TRAIN_SIZE]), encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
