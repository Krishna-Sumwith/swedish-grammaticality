# Swedish grammaticality scoring

Fine-tuned AI Sweden ModernBERT-base with one output logit. The prediction CLI applies a sigmoid and returns one score per JSONL row. Higher scores indicate more grammatically correct Swedish.

## Setup

Use Python 3.12. The training runs used Windows and PyTorch 2.6.0 with CUDA 11.8. In a clean environment, install the CUDA build first if reproducing the GPU run.

```console
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

For CPU inference, use the CPU index (`https://download.pytorch.org/whl/cpu`) for the first command. The script can also run on a CPU for training, with a longer runtime.

## Reproduce training

```console
python prepare_data.py
python train.py --target binary --output runs/binary
python train.py --target graded --output runs/graded
python evaluate_local.py --model runs/binary --output runs/binary-dev.json
python evaluate_local.py --model runs/graded --output runs/graded-dev.json
```

The preparation script downloads and verifies Språkbanken's DaLAJ-GED 2.0 archive. It preserves official split membership, drops exact duplicates under NFC and whitespace normalization, and removes overlaps between splits using both the normalized input and the reconstructed clean-sentence family where available. Test rows take priority over dev and training rows. To create harder examples, it combines two separated morphology or syntax edits that share a clean sentence attested in the source training split. The training sample is a fixed 10,000-row draw from the processed snapshot. Its row IDs are in `data/prepared/train_sample_ids.txt`.

Both runs use the same draw, order, pretrained revision, and binary cross-entropy loss. Only the targets change. Graded targets are 0.95 for clean text, 0.65 for errors annotated as orthographic, 0.45 for other single spans, and 0.20 for combined edits. These are heuristic severity anchors. The training script saves its arguments, the input checksum, the pretrained commit, and the parameter count. Python, NumPy, and PyTorch seeds are fixed, and PyTorch deterministic algorithms are enabled. Exact numerical agreement can vary across hardware and software stacks.

Prefer the graded run if it strictly orders more of the 12 development triplets and reduces DaLAJ dev ROC-AUC by at most 0.01. Otherwise prefer the binary run. Use the organizer's 120-row test only after selecting the checkpoint.

The binary run was selected. Both runs ordered 12 of 12 triplets correctly. On the organizer's public test, the final predictor scored **0.723 Spearman** and **0.889 ROC-AUC** at **251 samples/min**, compared with **255 samples/min** under the previous 256-token default. The [short paper](output/pdf/swedish-grammaticality-scoring.pdf) covers the comparison and error analysis.

## Predict

Place the selected checkpoint at `runs/submission`, or set `MODEL_ID` and `REVISION` in `predict.py` to the published Hugging Face model ID and full commit SHA. The required invocation then works from the repository root.

```console
python predict.py --input test.jsonl --output scores.jsonl
```

For an explicit local path or a Hub ID use `--model`. For a pinned Hub checkpoint also supply `--revision`. The default device is CUDA when available and CPU otherwise. On CPU, the predictor groups similar-length texts within a bounded window and restores the input order. Each output row contains the original `id` and a numeric `score`. The inference limit defaults to 512 tokens. Use `--max-length 256` to reproduce the previous inference limit. The training recipe still defaults to 256 tokens.

Use `data/smoke.jsonl` as a quick input check. It exercises Swedish characters, mixed ID types, a late error in a passage, and an empty text.

## Reproduce the public test

Check out the organizer's starter repository at commit `a3f4f81b16694473f528975f20939e4ca586c88a`, then point its evaluator at this repository. This command assumes the starter repository is at `.cache/organizer`.

```console
python .cache/organizer/evaluate.py --repo . --input .cache/organizer/data/test.jsonl --labels .cache/organizer/data/test_labels.jsonl --output scores.jsonl
```

The evaluator runs a separate prediction process and includes startup, model loading, scoring, and JSONL writing. The final cap audit alternated three fresh launches per cap on four CPU threads with local weights. Both caps gave the same ranking metrics on the 120 public inputs.

On DaLAJ dev, sorting reduced padded tokens by 27%. The longest row was 115 tokens, and the late-error example was 30. Increasing the cap to 512 restored ordering on a synthetic 310-token probe. Dev-only temperature fitting found a value of 1.024 with a negligible change in log loss and identical ranking metrics. The shipped scorer uses the original logits and sigmoid.

Reproduce the fixed sentence-aggregation comparison without training or consulting the public test labels.

```console
python evaluate_aggregation.py --output runs/inference-aggregation.json
```

Full-passage scoring retained the best development ROC-AUC (0.90320), correctly ordered all 12 triplets, and had the largest clean-versus-single-error gap on the late-passage probe (0.09454). Sentence minimum, the 50:50 minimum/full blend, and the 70:30 minimum/mean blend all fell below that gap and lowered dev ROC-AUC. They were screened out before the public test.

## Publish the artifacts

Run the [PowerShell release script](release.ps1) to check the local artifacts, then follow the [release guide](PUBLISH.md) to publish with `-Publish`, pin the model revision, and verify the public checkpoint from a fresh clone.

The `.cache`, `runs`, and `data/prepared` directories are excluded from Git. Publish the checkpoint and prepared data on Hugging Face.

## Sources

- Volodina et al. (2023), [DaLAJ-GED](https://aclanthology.org/2023.nlp4call-1.11/), with the [CC BY 4.0 data release](https://sprakbanken.se/resurser/dalaj-ged-superlim).
- AI Sweden, [ModernBERT-base](https://huggingface.co/AI-Sweden-Models/ModernBERT-base), Apache 2.0.
- [Organizer's assignment, baseline and evaluator](https://github.com/nicher92/swedish_correctness_classifier).
