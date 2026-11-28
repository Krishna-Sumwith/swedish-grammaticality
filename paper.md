# Evaluating Graded Supervision for Swedish Grammaticality

Technical report for the Swedish Grammaticality Scoring assignment

## Approach

I fine-tuned AI Sweden's Scandinavian ModernBERT-base as a sequence scorer. The model returns a single logit, transformed by a sigmoid into a score between zero and one. The fine-tuned checkpoint has 149.6 million parameters. A single forward pass per ordinary input keeps the prediction procedure simple, and fine-tuning allows the encoder to adapt to grammatical changes that a frozen average of its embeddings may obscure.

## Data

DaLAJ-GED 2.0 supplied Swedish sentences with correction annotations derived from adult learner writing, along with grammatical examples that include coursebook text. I kept the official split assignments and removed duplicates and overlaps identified by normalized text or the reconstructed corrected-sentence family. A seeded draw of 10,000 of the 36,426 prepared training rows supplied both runs, including 289 variants that combine two separated learner edits to the same sentence.

An initial augmentation pass combined lexical edits and sometimes produced grammatical variants such as *Jag vill berätta om ett riktigt café på skolan.* The final augmentation uses morphology and syntax edits and requires the clean base to appear in the source training split.

Binary training used the corpus labels and treated combined edits as incorrect. Graded training used targets of 0.95 for clean text, 0.65 for orthographic errors, 0.45 for other observed single-span errors, and 0.20 for combined errors. These values encode an approximate severity order. The corpus does not provide human ratings on that numerical scale.

## Experiments

Both runs started from the same pretrained revision and used the same seeded data order, one epoch, batch size 16, a learning rate of 0.00002, and binary cross-entropy with logits. I measured ROC-AUC on the 4,690-row DaLAJ development split and checked score ordering for 1,323 pairs whose corrected form was attested in the development data. Twelve original development triplets tested the ordering of clean, single-error, and multiple-error versions.

I predefined the selection rule on development data. It favored graded supervision only if it strictly ordered more triplets and reduced DaLAJ development AUC by no more than 0.01. I selected the checkpoint before running the organizer's 120-example public test. The organizer's frozen ModernBERT-large and SVR served as the reference.

With the checkpoint fixed, I compared full-passage scoring with three sentence aggregations on development data. The adoption rule required no loss in development metrics or triplet ordering, a larger clean-versus-error gap on the late-passage probe, and CPU throughput above 180 samples/min.

<!-- pagebreak -->

## Results

Binary and graded training reached dev ROC-AUC of 0.903 and 0.904. Both ordered all 12 triplets, so I selected binary supervision under the predefined rule. In the inference ablation, all three sentence aggregations lowered dev AUC and narrowed the late-passage gap. Full-passage scoring gave a gap of 0.095. The 50:50 minimum/full blend gave 0.047, the 70:30 minimum/mean blend gave 0.033, and the minimum alone tied the clean and single-error versions.

The pooled DaLAJ dev ROC-AUC of 0.903 can benefit from source cues because 1,747 of 2,422 positives come from COCTAILL coursebooks and all 2,268 negatives come from SweLL learner essays. On the 2,943 SweLL-only rows, ROC-AUC was 0.769 and Spearman was 0.301 against heuristic severity targets, while corrected forms ranked above their counterparts in 1,143 of 1,323 matched pairs.

| Public test model | Spearman | ROC-AUC | Time (s) | Samples/min |
| --- | --- | --- | --- | --- |
| Starter baseline, earlier rerun | 0.528 | 0.783 | 57.9 | 124 |
| Fine-tuned, 256-token cap | 0.723 | 0.889 | 28.2 | 255 |
| Fine-tuned, 512-token cap | 0.723 | 0.889 | 28.7 | 251 |

Timings are three-run medians on Windows with four CPU threads on an Intel Core i5-13420H and local weights. They include process startup, loading, inference, and I/O. I alternated the two caps across fresh processes. Both fine-tunes ran on an NVIDIA GeForce RTX 3050 6 GB Laptop GPU.

## Limitations

The sigmoid output is useful for ranking, with no calibration to human severity ratings. Even empty input scores 0.823.

**Missing definiteness.** *Den gamla kyrka byggdes på 1200-talet* scored 0.96 against the organizer's 0.40. The fluent surrounding context may outweigh the missing ending in *kyrkan*, so I would test targeted pairs that differ only in definiteness.

**Late-passage error.** Replacing *den lilla träbron* with *det lilla träbron* in the second sentence dropped the score from 0.93 to 0.84, against an illustrative single-error target of 0.45. The passage is 30 tokens, and the sequence score may underweight the local error. The simple aggregation rules also performed worse on this contrast.

The 512-token default restored ordering on a synthetic 310-token probe. On 120 short development texts, warm median inference took 10.94 s at 256 tokens and 10.81 s at 512. Only 54 of 4,690 development rows were split into multiple sentences, limiting evidence about longer passages. Inputs beyond 512 tokens are truncated.

## References

Volodina, E., Mohammad, Y. A., Berdicevskis, A., Bouma, G., & Öhman, J. (2023). [DaLAJ-GED - a dataset for Grammatical Error Detection tasks on Swedish](https://aclanthology.org/2023.nlp4call-1.11/). Proceedings of the 12th Workshop on NLP for Computer Assisted Language Learning, pp. 94-101. [DaLAJ-GED-SuperLim 2.0 data release](https://doi.org/10.23695/kxvz-tx42).

AI Sweden. [ModernBERT-base model card](https://huggingface.co/AI-Sweden-Models/ModernBERT-base).

Hertzberg, N. [Swedish grammaticality scoring assignment and starter repository](https://github.com/nicher92/swedish_correctness_classifier).
