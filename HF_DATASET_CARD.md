---
license: cc-by-4.0
language:
- sv
task_categories:
- text-classification
configs:
- config_name: default
  data_files:
  - split: train
    path: train.jsonl
  - split: validation
    path: dev.jsonl
  - split: test
    path: test.jsonl
---

# Swedish grammaticality data

This CC BY 4.0 dataset adapts DaLAJ-GED-SuperLim 2.0, a collection of Swedish learner errors, corrected Swedish, and grammatical coursebook sentences. Credit for the source release goes to Elena Volodina, Yousuf Ali Mohammed, and Språkbanken Text. [Source documentation and license](https://sprakbanken.se/resurser/dalaj-ged-superlim) · [Source data DOI](https://doi.org/10.23695/kxvz-tx42) · [DaLAJ-GED paper](https://aclanthology.org/2023.nlp4call-1.11/)

| Split | Rows |
|---|---:|
| Train | 36,426 |
| Validation | 4,690 |
| Test | 4,363 |

The preparation starts from the source splits. It drops exact duplicates under Unicode NFC and whitespace normalization, and removes overlap by normalized text and reconstructed sentence family. The train split adds 998 variants by combining two separated morphology or syntax edits to a clean sentence already attested in training. `train_sample_ids.txt` records the exact 10,000-row draw used by the submitted model, including 289 combined variants.

Rows carry the Swedish text, binary label, weak severity target, family hash, source, error tag, and a mechanically reconstructed correction when the annotated span matches the input. Binary labels use 1 for correct and 0 for incorrect. Weak targets are 0.95 for clean text, 0.65 for orthographic errors, 0.45 for other observed single spans, and 0.20 for combined edits. Coursebook style can correlate with the clean label, and most rows are single sentences.
