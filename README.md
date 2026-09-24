# Context-Augmented Meme Safety Evaluation

Research repository for **auditable multimodal classification pipelines** with staged evidence construction, caption selection, reproducible evaluation, and failure-aware analysis.

## What This Repository Demonstrates

- **Staged multimodal processing** instead of direct raw-input classification
- **Grounded intermediate representations** built from tags, boxes, OCR text, and generated captions
- **Candidate generation plus explicit selection** rather than trusting a single model output blindly
- **Zero-shot vs trained evaluation separation** so different experimental settings are not conflated
- **Result aggregation across many runs** with summary tables
- **Guardrails and failure analysis** for noisy or degenerate model outputs

## Problem

Zero-shot Vision-Language Models are usable but uneven on meme safety tasks. Hateful memes exploit the gap between visual content and overlaid text — the harm is multimodal and contextual, not visible in either modality alone. In the zero-shot results presented here, Gemini Flash 2.5 reaches AUROC 0.660 on HarMeme and 0.771 on PrideMM, while GPT-4o-mini is the most stable zero-shot baseline at AUROC 0.775 and 0.763 respectively.

## Core Idea

Instead of classifying raw images, first construct **structured visual evidence** — then classify based on explicit descriptions of what the meme depicts:

```
Image → RAM++ Tags → GroundingDINO Boxes → VLM Captions → Caption Selection → CLIP Classification
```

This evidence-construction pipeline transforms implicit visual semantics into text that CLIP-based classifiers can reason over, achieving AUROC 0.93 on HarMeme and 0.88 on PrideMM.

## Pipeline Diagram

Adapted from the TRACE logic and redrawn here to match the implementation used in this repository.

![Pipeline overview](assets/pipeline-overview.png)

In TRACE terms, this repo keeps the same logic:

- visual grounding first
- context augmentation through caption generation
- explicit caption selection instead of using every caption blindly
- downstream CLIP-family classification on the selected textual evidence

This implementation adds the practical pieces that mattered in the reported
experiments: caption guardrails, deterministic caching, zero-shot auditing, and
cross-dataset result aggregation.

## Evaluation Modes

The repository studies two different settings that should not be conflated:

```mermaid
flowchart TD
    A["Meme Image + Meme Text"] --> B["Zero-shot VLM Judge"]
    B --> C["Direct harmful / non-harmful output"]

    A --> D["Evidence Construction"]
    D --> E["Caption Selection"]
    E --> F["CLIP-family Training / Evaluation"]
    F --> G["Final harmful / non-harmful prediction"]
```

- **Zero-shot path**: a VLM directly judges the meme.
- **Context-augmented path**: the system first builds grounded textual evidence,
  then trains or evaluates a CLIP-family classifier on that selected evidence.

This distinction matters because the reported results show that raw zero-shot
capability is uneven, while evidence construction plus caption selection is what
drives the strongest trained results.

## Pipeline Overview

| Stage | Component | What it does |
|-------|-----------|-------------|
| **A** | RAM++ + GroundingDINO | Extract semantic tags, localise as bounding boxes |
| **B** | Gemini 2.5 Flash | Generate grounded caption (Vertex AI Batch) |
| **C** | InternVL3-8B | Generate grounded caption (greedy decoding) |
| **D** | Caption Scorer | Select best of 3 candidates via Gumbel-Softmax MLP |
| **E** | CLIP-family Classifier | Binary classification with Focal Loss |

## Repository Structure

```
context-augmented-meme-safety-eval/
├── README.md
├── LICENSE                          # MIT
├── requirements.txt
├── assets/
│   ├── pipeline-overview.png        # README pipeline figure
│   └── caption-mode-bars.png        # README caption-mode summary figure
├── configs/
│   ├── evidence.yaml                # RAM++ / GroundingDINO settings
│   ├── captioning.yaml              # VLM prompts, model IDs, selection strategy
│   └── eval.yaml                    # Training hyperparams, dataset configs
├── src/
│   ├── evidence/
│   │   ├── tag_schema.py            # RAM++ tag extraction
│   │   └── grounding_schema.py      # GroundingDINO bbox extraction
│   ├── captioning/
│   │   ├── caption_selection.py     # Gumbel-Softmax / cosine / fixed selection
│   │   └── guardrails.py           # Failure detection and caption repair
│   ├── evaluation/
│   │   ├── metrics.py               # AUROC, AP, F1, optimal threshold
│   │   └── slice_analysis.py        # Disaggregated evaluation by subgroup
│   └── utils/
│       └── hashing.py               # Deterministic caching, content hashing
├── results/
│   ├── trained/                     # Canonical trained-run summary tables
│   └── zero_shot/                   # Zero-shot metric artifacts
```

## Key Results

Aggregated runs:

| Dataset | Best AUROC | Model | Caption Mode |
|---------|-----------|-------|-------------|
| **HarMeme** | 0.929 | CLIP ViT-L/14 | Gemini |
| **PrideMM** | 0.875 | CLIP ViT-L/14 | Gemini |

**Global caption mode ranking** :
Gemini+IVL (0.866) > Cosine-Best (0.856) > IVL (0.845) > Concat (0.839) > Text (0.826) > Gemini (0.801) > None (0.623)

![Caption mode comparison](assets/caption-mode-bars.png)


The figure above uses means per dataset and caption mode.

Headline best runs use `clip_vitl14`. The repo also includes backbone-comparison
tables, and `configs/eval.yaml` keeps the broader CLIP/OpenCLIP experiment
surface used in the runs.

**Result tables**

- Trained runs:
  - [`results/trained/per_experiment_metrics.csv`](results/trained/per_experiment_metrics.csv) — full 78-run trained summary table
  - [`results/trained/aggregate_by_model_caption.csv`](results/trained/aggregate_by_model_caption.csv) — grouped means by dataset, backbone, and caption mode
  - [`results/trained/caption_mode_backbone_means.csv`](results/trained/caption_mode_backbone_means.csv) — source table for the README caption-mode figure
  - [`results/trained/best_per_dataset.csv`](results/trained/best_per_dataset.csv) — best AUROC run per dataset
  - [`results/trained/top10_overall_by_auroc.csv`](results/trained/top10_overall_by_auroc.csv) — top overall runs by AUROC
- Zero-shot metrics:
  - [`results/zero_shot/gemini_2_5_flash_harmeme_test_metrics.json`](results/zero_shot/gemini_2_5_flash_harmeme_test_metrics.json)
  - [`results/zero_shot/gemini_2_5_flash_pridemm_test_metrics.json`](results/zero_shot/gemini_2_5_flash_pridemm_test_metrics.json)
  - [`results/zero_shot/gpt4o_mini_harmeme_test_metrics.json`](results/zero_shot/gpt4o_mini_harmeme_test_metrics.json)
  - [`results/zero_shot/gpt4o_mini_pridemm_test_metrics.json`](results/zero_shot/gpt4o_mini_pridemm_test_metrics.json)

**How to read the results**

- `zero_shot/*.json` = direct VLM judgement without downstream classifier training
- `trained/per_experiment_metrics.csv` = one row per trained run
- `trained/aggregate_by_model_caption.csv` = grouped averages across model and caption settings
- `trained/caption_mode_backbone_means.csv` = per-dataset caption-mode means after averaging backbone-level summaries
- `trained/best_per_dataset.csv` = best AUROC run per dataset
- `trained/top10_overall_by_auroc.csv` = strongest runs across the full sweep

**Zero-shot baselines** for comparison:
| Model | HarMeme AUROC | PrideMM AUROC |
|-------|--------------|--------------|
| GPT-4o-mini | 0.775 | 0.763 |
| InternVL3-8B | 0.563 | 0.647 |
| Gemini Flash 2.5 | 0.660 | 0.771 |


## Failure Modes

Observed caption-generation issues in the reported experiments:

- **Vertex safety blocks** — Gemini may return empty output with `SAFETY` or `PROHIBITED_CONTENT`.
- **STOP-but-empty** — Gemini may stop without returning caption text.
- **Degenerate loops** — Gemini can occasionally fall into repetitive token output.
- **Greedy-decoding loops** — InternVL3-8B can produce a valid caption and then continue into repetition.
- **Text-copied placeholders** — missing captions can silently collapse back to OCR text if the merge path is not guarded.
- **Label-correlated safety language** — captions may contain explicit safety vocabulary more often on positive examples because the prompt asks the model to mention offensive content when present.

These are the main reasons the repo keeps caption guardrails and makes caption
selection explicit rather than assuming raw VLM outputs are clean.

## Reproducibility

- **InternVL3-8B** uses greedy decoding (`do_sample=False`), so the same model,
  prompt, and image produce deterministic outputs.
- **Gemini 2.5 Flash** was run with temperature `0.0`, but cloud inference is
  not strictly reproducible across service updates.
- **Caching** is content-addressed by image id and stage output, so interrupted
  runs can resume safely.
- **Seeds** used in the reported experiments:
  - FHM: `121`
  - HarMeme: `42`
  - PrideMM: `42`



Known limits:

1. Cloud model updates can change outputs.
2. Cross-GPU floating-point behaviour is not guaranteed to be bit-identical.

## Datasets

This repository does not redistribute dataset files. The following datasets were used:

| Dataset | Size | Task | Source |
|---------|------|------|--------|
| [Facebook Hateful Memes](https://ai.meta.com/tools/hatefulmemes/) | 12,140 | Hateful meme detection | Meta AI |
| [HarMeme](https://github.com/di-dimitrov/MOMENTA) | 3,544 | Harmful meme detection (COVID-19) | Dimitrov et al. |
| [PrideMM](https://github.com/AidaRamezani/PrideMM) | 5,063 | Anti-LGBTQ+ and US Politics hate detection | Ramezani et al. |

## Ethics Statement

This work studies harmful content detection and necessarily involves processing hateful memes. The repository:

- **Does not redistribute** hateful meme images or datasets
- **Public artifacts** are limited to code, configs, and summary result tables
- **Caption guardrails** document real safety-filter behaviour to improve future systems
- **Failure mode analysis** aims to make safety classifiers more robust, not to circumvent safety measures

The goal is to advance automated detection of harmful content to make online spaces safer.

## Attribution

This work builds upon the TRACE framework:

> Koushik, G. A., Treharne, H., Joshi, A., & Kanojia, D. "TRACE: Textual Relevance Augmentation and Contextual Encoding for Multimodal Hate Detection." *AAAI 2026*. arXiv:2504.17902

The evidence-construction pipeline, caption-generation prompts, and caption-scorer architecture follow the TRACE paper's design. This repository contributes failure-mode analysis, guardrail utilities, slice-based evaluation, and reproducibility infrastructure around that core design.

Originally developed as part of my MSc Artificial Intelligence dissertation at the University of Surrey, supervised by Dr Diptesh Kanojia.

## License

Code is released under the [MIT License](LICENSE). Datasets are not redistributed; see the dataset table above for their original sources and terms.
