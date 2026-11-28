"""Evaluate binary discrimination and within-family grammaticality ordering."""

import argparse
import json
from pathlib import Path

from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
import torch

from predict import load_model, score_texts
from prepare_data import normalize


def read_rows(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", type=Path, default=Path("data/prepared/dev.jsonl"))
    parser.add_argument("--challenge", type=Path, default=Path("data/severity.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(4)
    tokenizer, model = load_model(args.model, device)

    rows = read_rows(args.data)
    challenge = read_rows(args.challenge)
    clean_texts = {normalize(row["text"]): row["text"] for row in rows if row["label"]}
    pairs = [
        (row, clean_texts[normalize(row["corrected_text"])])
        for row in rows
        if row["corrected_text"] and normalize(row["corrected_text"]) in clean_texts
    ]
    texts = list(dict.fromkeys(
        [row["text"] for row in rows]
        + [text for item in challenge for text in item["texts"]]
    ))
    scores = dict(zip(texts, score_texts(tokenizer, model, texts, 32), strict=True))
    predictions = [scores[row["text"]] for row in rows]
    pair_wins = sum(scores[clean] > scores[row["text"]] for row, clean in pairs)
    cases = [
        {**item, "scores": [scores[text] for text in item["texts"]]} for item in challenge
    ]
    clean_wins = sum(case["scores"][0] > case["scores"][1] for case in cases)
    severity_wins = sum(case["scores"][1] > case["scores"][2] for case in cases)
    full_order = sum(case["scores"][0] > case["scores"][1] > case["scores"][2] for case in cases)
    metrics = {
        "data": str(args.data),
        "rows": len(rows),
        "roc_auc": roc_auc_score([row["label"] for row in rows], predictions),
        "target_spearman": spearmanr([row["target"] for row in rows], predictions).statistic,
        "learner_pair_wins": pair_wins,
        "learner_pairs": len(pairs),
        "clean_above_single_error": clean_wins,
        "single_above_multiple_errors": severity_wins,
        "strictly_ordered_triplets": full_order,
        "challenge_triplets": len(cases),
    }
    worst_pairs = sorted(pairs, key=lambda pair: scores[pair[1]] - scores[pair[0]["text"]])
    report = {
        "metrics": metrics,
        "severity_cases": cases,
        "largest_pair_inversions": [
            {
                "text": row["text"],
                "corrected_text": clean,
                "error": row["error"],
                "scores": [scores[row["text"]], scores[clean]],
            }
            for row, clean in worst_pairs[:10]
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
