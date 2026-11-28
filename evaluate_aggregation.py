"""Compare fixed sentence aggregations on development data and diagnostic probes."""

import argparse
import json
from pathlib import Path
import re
from statistics import mean, median
from time import perf_counter

from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
import torch

from evaluate_local import read_rows
from predict import DEFAULT_MODEL, batches, load_model, score_rows
from prepare_data import normalize

BOUNDARY = re.compile(r"""[.!?]+[”’"'»\])}]*(?=\s|$)""")
ABBREVIATION = re.compile(r"(?<!\w)(?:t\.\s?ex|bl\.\s?a|osv|ca|kl|kr|m\.\s?m)\.$", re.IGNORECASE)
VARIANTS = ("full", "min", "blend", "min_mean")


def split_sentences(text):
    sentences = []
    start = 0
    for match in BOUNDARY.finditer(text):
        end = match.end()
        if match.group() == "." and ABBREVIATION.search(text, max(start, end - 12), end):
            continue
        sentences.append(text[start:end].strip())
        start = end
    if tail := text[start:].strip():
        sentences.append(tail)
    return sentences if len(sentences) > 1 else [text]


def aggregate(variant, full_score, sentence_scores):
    if variant == "full" or len(sentence_scores) == 1:
        return full_score
    worst = min(sentence_scores)
    if variant == "min":
        return worst
    if variant == "blend":
        return 0.5 * worst + 0.5 * full_score
    return 0.7 * worst + 0.3 * mean(sentence_scores)


def score_pool(tokenizer, model, texts, max_length):
    rows = [{"text": text} for text in texts]
    return [
        score
        for window in batches(rows, 256)
        for score in score_rows(tokenizer, model, window, 16, max_length, True)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--data", type=Path, default=Path("data/prepared/dev.jsonl"))
    parser.add_argument("--triplets", type=Path, default=Path("data/severity.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    tokenizer, model = load_model(args.model, "cuda" if torch.cuda.is_available() else "cpu")
    rows = read_rows(args.data)
    triplets = read_rows(args.triplets)
    clean = {normalize(row["text"]): row["text"] for row in rows if row["label"]}
    pairs = [(row["text"], clean[normalize(row["corrected_text"])]) for row in rows
             if row["corrected_text"] and normalize(row["corrected_text"]) in clean]
    documents = dict.fromkeys(
        [row["text"] for row in rows] + [text for case in triplets for text in case["texts"]]
    )
    parts = {text: split_sentences(text) for text in documents}
    pool = list(dict.fromkeys([*documents, *(sentence for group in parts.values() for sentence in group)]))
    scores = dict(zip(pool, score_pool(tokenizer, model, pool, 512), strict=True))
    late = next(case for case in triplets if case["id"] == "late-error")
    prefix = " ".join([late["texts"][0]] * 10)
    long_probe = [f"{prefix} {text}" for text in late["texts"]]
    report = {
        "dev_rows": len(rows),
        "multi_sentence_dev_rows": sum(len(parts[row["text"]]) > 1 for row in rows),
        "attested_pairs": len(pairs),
        "device": str(model.device),
        "long_probe_token_lengths": [len(ids) for ids in tokenizer(long_probe)["input_ids"]],
        "long_probe": {cap: score_pool(tokenizer, model, long_probe, cap) for cap in (256, 512)},
        "variants": {},
    }
    for variant in VARIANTS:
        by_doc = {
            text: aggregate(variant, scores[text], [scores[sentence] for sentence in sentences])
            for text, sentences in parts.items()
        }
        predictions = [by_doc[row["text"]] for row in rows]
        triplet_scores = {case["id"]: [by_doc[text] for text in case["texts"]] for case in triplets}
        late_scores = triplet_scores["late-error"]
        report["variants"][variant] = {
            "roc_auc": float(roc_auc_score([row["label"] for row in rows], predictions)),
            "weak_target_spearman": float(spearmanr([row["target"] for row in rows], predictions).statistic),
            "attested_pair_wins": sum(by_doc[good] > by_doc[bad] for bad, good in pairs),
            "triplets_ordered": sum(a > b > c for a, b, c in triplet_scores.values()),
            "late_scores": late_scores,
            "late_clean_minus_single": late_scores[0] - late_scores[1],
        }

    baseline = report["variants"]["full"]
    metrics = ("roc_auc", "weak_target_spearman", "attested_pair_wins", "triplets_ordered")
    report["quality_eligible"] = [
        variant for variant in VARIANTS[1:]
        if all(report["variants"][variant][key] >= baseline[key] for key in metrics)
        and report["variants"][variant]["late_clean_minus_single"] > baseline["late_clean_minus_single"]
        and report["variants"][variant]["late_scores"][0] > report["variants"][variant]["late_scores"][1]
        > report["variants"][variant]["late_scores"][2]
    ]

    model.to("cpu")
    short_texts = [row["text"] for row in rows[:120]]
    short_lengths = [len(ids) for ids in tokenizer(short_texts)["input_ids"]]
    assert max(short_lengths) < 256
    score_pool(tokenizer, model, short_texts, 256)
    timings = {256: [], 512: []}
    for order in ((256, 512), (512, 256), (256, 512)):
        for cap in order:
            start = perf_counter()
            score_pool(tokenizer, model, short_texts, cap)
            timings[cap].append(perf_counter() - start)
    report["short_inference_seconds"] = {cap: median(times) for cap, times in timings.items()}
    report["short_max_tokens"] = max(short_lengths)
    output = json.dumps(report, indent=2) + "\n"
    args.output.write_text(output, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
