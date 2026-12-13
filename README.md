# Context-Augmented Meme Safety Evaluation

I studied how generated descriptions affect harmful-meme classification in my MSc dissertation at the University of Surrey. This repository contains evaluation code, caption-selection utilities and **78 archived result records**.

**How much work would a fixed threshold create?** If each positive prediction required one review, a threshold of 0.5 would exceed a hypothetical budget of 20% of the batch in **76 of 78 records**. A separate example shows how repeated reports can fill a queue while other incidents go unseen.

[Reproduce the workload calculation](#review-load-at-a-fixed-threshold) · [Try the six-report example](#review-capacity-and-duplicate-reports) · [Run the tests](#run-lightweight-checks)

The archived summaries support the checks below. Reproducing historical training would also require the training driver, per-run configurations, checkpoints and example-level predictions.

## Research lineage and contribution

The dissertation, *Multimodal Hate and Harmful Meme Detection via Context Construction*, used the supervisors' CAMU preprint, later published as [TRACE](https://arxiv.org/abs/2504.17902), as its main methodological reference. TRACE's authors are Girish A. Koushik, Helen Treharne, Aditya Joshi and Diptesh Kanojia.

The evidence-construction design and caption-selection framework derive from that work. This repository packages the dissertation experiments, caption failure checks, evaluation utilities and cross-run analysis. It is not the paper authors' official implementation and does not claim authorship of TRACE. The [official repository](https://github.com/surrey-nlp/TRACE) and this experimental companion have different provenance and scope. Follow-up reproduction studies, functional audits and training-data-selection work require separate reviewed packages; they are not silently included in these 78 runs.

## What is inspectable here

| Component | Available evidence | Boundary |
| --- | --- | --- |
| RAM++ / GroundingDINO wrappers | `src/evidence/` and configuration | External packages, weights and permitted input data required |
| Caption selection | `src/captioning/caption_selection.py` | Selection helpers; no complete trained scorer/checkpoint |
| Caption failure checks | `src/captioning/guardrails.py` | Heuristics, not evidence that a repaired caption is factually correct |
| Binary and slice evaluation | `src/evaluation/`, `scripts/evaluate_predictions.py` | Executable on supplied score files; common fixed/calibrated threshold |
| Archived experiment summaries | `results/trained/` and `results/zero_shot/` | Stored results; no fresh training claim |
| Configurations | `configs/` | Historical design records; not a complete executable training recipe |

![Conceptual evidence-construction pipeline](assets/pipeline-overview.png)

The image illustrates the study design. A diagram node is not proof that its full execution path is bundled here.

## Archived trained results

The following rows are selected by AUROC from the public summary table. F1 is **positive-class F1 at the pre-specified 0.5 threshold**; it is not macro-F1 or test-optimized F1.

| Dataset | Test examples | AUROC | F1 at 0.5 | Backbone | Caption mode |
| --- | ---: | ---: | ---: | --- | --- |
| HarMeme | 354 | 0.9288 | 0.7885 | CLIP ViT-L/14 | Gemini |
| PrideMM | 507 | 0.8746 | 0.8023 | CLIP ViT-L/14 | Gemini |

These are best archived runs across a sweep. Selecting the best run by test AUROC introduces selection optimism; the numbers do not establish an independently confirmed improvement. Fixed decision thresholds do not remove that model-selection issue. The summary audit checks table consistency and cannot recompute AUROC without the original score rows.

- [Per-experiment trained metrics](results/trained/per_experiment_metrics.csv)
- [Best archived AUROC rows](results/trained/best_per_dataset.csv)
- [Grouped model/caption summaries](results/trained/aggregate_by_model_caption.csv)
- [Caption-mode figure source](results/trained/caption_mode_backbone_means.csv)
- [Zero-shot JSON artefacts](results/zero_shot/)

Zero-shot judgments and trained classifiers are different experimental settings. Global caption-mode averages mix datasets, backbones and run configurations; they are descriptive aggregates, not controlled evidence that one caption mode causes better performance. Historical `best_f1` / `best_thr` columns are oracle-style diagnostic summaries unless a separate calibration source is documented. Do not report them as held-out fixed-protocol scores.

## Run lightweight checks

Python 3.12 is used by CI. No model downloads, GPU or cloud calls are needed:

```bash
python -m pip install -r requirements-eval.txt
python -m unittest discover -s tests -v
python scripts/audit_summary_tables.py
```

The audit validates identities, metric ranges and the best-table selection against 78 stored rows. It does not rerun or authenticate the underlying experiments.

## Evaluate your own score export

Provide CSV columns `id,label,score`, with a unique sample ID, binary label and finite positive-class probability. The test file and optional calibration file must have disjoint IDs.

```bash
python scripts/evaluate_predictions.py test.csv --threshold 0.5 --output runs/fixed/metrics.json
python scripts/evaluate_predictions.py test.csv --calibration-csv validation.csv --output runs/calibrated/metrics.json
```

The default is 0.5. Calibration maximizes positive-class F1 **only on the calibration file**, then freezes that threshold for the test file. Outputs include input hashes, sample counts and protocol metadata. Existing destinations and the reference `results/` tree are protected. Different runs need different output paths.

Slice analysis uses the same supplied threshold for every slice. Single-class AUROC is undefined and represented as JSON `null`, not a fictitious zero. Input validation rejects mismatched labels/scores, NaNs, non-binary labels and probabilities outside [0,1]. See [protocol and recovery requirements](docs/evaluation_protocol.md).

## Review load at a fixed threshold

Run `python scripts/audit_review_load.py` with Python 3.12. The script checks the
[archived summary](results/trained/per_experiment_metrics.csv) against its checksum
at `9ce2a33`. The budget is one slot for every five items, rounded down. A record
exceeds capacity when the number of positive decisions is strictly above that budget.

| Target and batch size | Records over capacity | Slots | Positive decisions |
| --- | ---: | ---: | ---: |
| HarMeme, 354 | 43 / 44 | 70 | 34–279 |
| PrideMM, 507 | 30 / 30 | 101 | 112–372 |
| HarMeme, 3,544 (cross-dataset) | 2 / 2 | 708 | 1,688–2,120 |
| PrideMM, 5,063 (cross-dataset) | 1 / 2 | 1,012 | 463–1,430 |

In the two highest-AUROC rows featured above, 188 and 264 items would be flagged.
For unweighted binary metrics, prevalence gives the positive count. Recall gives
true positives, and accuracy gives the sum of true positives and true negatives.
The script checks integer counts, precision and F1 before reporting review loads.

Excluding the four cross-dataset records leaves 73 of 74 over budget.
These records share data, so the counts describe the archive. They cannot estimate the probability of overload in a new setting.
Summary metrics cannot tell us which examples would enter a shorter queue or the
recall at its cutoff. That requires example-level predictions and a tie policy.

## Review capacity and duplicate reports

How many different incidents reach a reviewer in four slots? Run the offline example:

```bash
python scripts/review_queue_demo.py
python -m unittest discover -s tests -p 'test_review_queue.py'
```

Six synthetic reports represent three incidents and one irrelevant alert. Reports
A, B and C concern the same incident, D and F each concern another incident, and E
is irrelevant. The budget covers the first four reports.

| Ordering | First four | Relevant reports | Distinct incidents | Irrelevant reports |
| --- | --- | ---: | ---: | ---: |
| Score alone | A B C D | 4 | 2 | 0 |
| Defer repeated groups | A D E F | 3 | 3 | 1 |
| Merge unrelated reports by mistake, then defer repeats | A E B C | 3 | 1 | 1 |

Deferring repeats admits an irrelevant report but brings F forward. Grouping D and F
with A by mistake postpones both beyond the budget. The same number of relevant
reports can therefore cover either one incident or three.

Only evaluation uses verified incident labels. The ranking uses scores and predicted
groups. Deferred reports stay in the queue. The example measures review order.
Estimating time to warning or the value of corroborating evidence would require
additional data.

## Reproducibility boundaries

Greedy decoding or temperature zero alone does not guarantee identical captions across model revisions, hardware or service updates. The legacy filename-stem cache key is deterministic but **not content-addressed** and may collide across datasets; use separate cache directories and a complete run manifest. The current JSON writer prevents partial files and supports concurrent last-writer-wins replacement, but it does not deduplicate expensive inference calls or enforce cache validity.

Dataset fingerprints now use explicit field boundaries and a schema version. New fingerprints cannot be compared directly to the historical unversioned hash. No reference results were regenerated during this migration.

## Data, safety and licensing

The repository does not distribute dataset images, raw prediction text or model weights. Obtain [HarMeme](https://github.com/di-dimitrov/MOMENTA), [PrideMM](https://github.com/AidaRamezani/PrideMM) and [Hateful Memes](https://ai.meta.com/tools/hatefulmemes/) through their source projects and observe their terms. Dataset totals alone do not define the particular manifest used in a run.

Safety-blocked, empty, repetitive or OCR-copied captions must be counted explicitly. Skipping them can change the evaluated population. Label-correlated safety vocabulary also deserves a controlled ablation before interpreting a score increase. Heuristic guardrails do not establish truthfulness or deployment safety.

No repository-wide code license is presently established. See [attribution and licensing status](ATTRIBUTION_AND_LICENSE.md). A placeholder MIT reference in an earlier README was incorrect.
