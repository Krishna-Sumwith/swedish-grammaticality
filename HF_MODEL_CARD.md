---
license: apache-2.0
language:
- sv
library_name: transformers
pipeline_tag: text-classification
base_model: AI-Sweden-Models/ModernBERT-base
datasets:
- Sumwith/swedish-grammaticality-data
---

# Swedish grammaticality scorer

Scores Swedish text from 0 to 1, with higher scores indicating more grammatical text. The model is a 149,605,633-parameter ModernBERT-base sequence classifier with one logit. Apply sigmoid once.

## Training

I fine-tuned [AI Sweden ModernBERT-base](https://huggingface.co/AI-Sweden-Models/ModernBERT-base) at revision `0bf738233da3c1bd32bc88cdbeb2c2c01dbac0eb` on a fixed draw of 10,000 prepared DaLAJ-GED 2.0 rows, including 289 combined learner-error variants. Training used binary cross-entropy with logits, seed 42, one epoch, batch size 16, and learning rate 0.00002. The predefined development rule selected the binary checkpoint after both fine-tunes tied at 12/12 severity triplets. [Training dataset](https://huggingface.co/datasets/Sumwith/swedish-grammaticality-data) · [Code and paper](https://github.com/Krishna-Sumwith/swedish-grammaticality)

## Public starter test

| Predictor | Spearman | ROC-AUC | Samples/min |
|---|---:|---:|---:|
| Organizer baseline, previous rerun | 0.528 | 0.783 | 124 |
| Fine-tuned ModernBERT-base, 512-token cap | 0.723 | 0.889 | 251 |

The scores use the organizer's 120 public examples. Throughput includes process startup, model loading, inference, and JSONL writing. Each number is a three-run median using four threads on an Intel Core i5-13420H with local weights. The baseline timing came from the earlier benchmark session.

## Inference

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification; import torch
model_id = "Sumwith/swedish-grammaticality"
tokenizer, model = AutoTokenizer.from_pretrained(model_id), AutoModelForSequenceClassification.from_pretrained(model_id).eval()
tokens = tokenizer("Bussen går om fem minuter.", return_tensors="pt", truncation=True, max_length=512)
with torch.inference_mode(): score = model(**tokens).logits[0, 0].sigmoid().item()
```

## Limitations

The model can miss isolated definiteness errors and underweight errors in later sentences. Three fixed sentence-level aggregation rules reduced development ROC-AUC and narrowed the clean-versus-error gap on the late-passage probe, so the final CLI scores full passages. The training data mainly cover learner and instructional sentences. Inputs over 512 tokens are truncated. Scores are intended for ranking, with limited evidence for the numerical distance between scores.
