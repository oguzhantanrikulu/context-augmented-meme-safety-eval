# Context-Augmented Meme Safety Evaluation

Research companion repository for studying **VLM failure modes in multimodal meme safety classification**, derived from a Master's dissertation on context-augmented hateful meme detection.

## Problem

Zero-shot Vision-Language Models perform poorly on meme safety tasks. Hateful memes exploit the gap between visual content and overlaid text — the harm is multimodal and contextual, not visible in either modality alone. In zero-shot evaluation Gemini Flash 2.5 collapses to always predicting "harmful" (AUROC 0.50, recall 1.0) on both HarMeme and PrideMM; even GPT-4o-mini, the strongest zero-shot baseline, only reaches AUROC 0.74.

## Core Idea

Instead of classifying raw images, first construct **structured visual evidence** — then classify based on explicit descriptions of what the meme depicts:

```
Image → RAM++ Tags → GroundingDINO Boxes → VLM Captions → Caption Selection → CLIP Classification
```

This evidence-construction pipeline transforms implicit visual semantics into text that CLIP-based classifiers can reason over, achieving AUROC 0.93 on HarMeme and 0.88 on PrideMM.

## Pipeline Overview

| Stage | Component | What it does |
|-------|-----------|-------------|
| **A** | RAM++ + GroundingDINO | Extract semantic tags, localise as bounding boxes |
| **B** | Gemini 2.5 Flash | Generate grounded caption (Vertex AI Batch) |
| **C** | InternVL-2.5-8B | Generate grounded caption (greedy decoding) |
| **D** | Caption Scorer | Select best of 3 candidates via Gumbel-Softmax MLP |
| **E** | OpenCLIP Classifier | Binary classification with Focal Loss |

## VLM Failure Modes

Real-world caption generation encounters systematic failures documented in [`docs/failure_modes.md`](docs/failure_modes.md):

- **Vertex safety blocks** — Gemini refuses to caption certain images; `BLOCK_NONE` does not override `PROHIBITED_CONTENT` on Vertex AI
- **Greedy-decoding loops** — InternVL enters token repetition after writing a valid caption
- **Label-correlated language** — Safety terms appear disproportionately in captions for hateful memes (intended by the prompt, not leakage)
- **Text-copied placeholders** — Missing captions filled with OCR text, silently breaking evaluation
- **Template shortcuts** — Classifier may learn caption style rather than content

## Repository Structure

```
context-augmented-meme-safety-eval/
├── README.md
├── LICENSE                          # MIT
├── requirements.txt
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
├── examples/
│   ├── sanitized_examples.jsonl     # Sample entries (benign only, no images)
│   └── sample_predictions.csv       # Aggregated experiment results
├── docs/
│   ├── method_summary.md            # Pipeline description
│   ├── failure_modes.md             # Documented VLM failure catalogue
│   └── reproducibility.md           # Seeds, caching, determinism
└── notebooks/
    └── demo_caption_selection.ipynb  # Interactive caption selection demo
```

## Key Results

Aggregated across dissertation experiments (40+ runs):

| Dataset | Best AUROC | Model | Caption Mode |
|---------|-----------|-------|-------------|
| **HarMeme** | 0.929 | CLIP ViT-L/14 | Gemini |
| **PrideMM** | 0.875 | CLIP ViT-L/14 | Gemini |

**Caption mode ranking** (mean AUROC across all runs):
Gemini+IVL (0.866) > Cosine-Best (0.856) > IVL (0.845) > Concat (0.839) > Text (0.826) > Gemini (0.801) > None (0.623)

Note: single best run uses Gemini captions (HarMeme 0.929), but Gemini has the highest
run-to-run variance (std 0.136) — multi-source selection (Gemini+IVL) is the most reliable on average.

**Zero-shot baselines** for comparison:
| Model | HarMeme AUROC | PrideMM AUROC |
|-------|--------------|--------------|
| GPT-4o-mini | 0.735 | 0.746 |
| InternVL3-8B | 0.563 | 0.647 |
| Gemini Flash 2.5 | 0.500 | 0.500 |

## Datasets

This repository does not redistribute dataset files. The following datasets were used:

| Dataset | Size | Task | Source |
|---------|------|------|--------|
| [Facebook Hateful Memes](https://ai.meta.com/tools/hatefulmemes/) | 12,140 imgs / 12,540 entries | Hateful meme detection | Meta AI |
| [HarMeme](https://github.com/di-dimitrov/MOMENTA) | 3,544 | Harmful meme detection (COVID-19) | Dimitrov et al. |
| [PrideMM](https://github.com/AidaRamezani/PrideMM) | 5,063 | Anti-LGBTQ+ hate detection | Ramezani et al. |

## Ethics Statement

This work studies harmful content detection and necessarily involves processing hateful memes. The repository:

- **Does not redistribute** hateful meme images or datasets
- **Sanitized examples** contain only benign content or minimal text excerpts
- **Caption guardrails** document real safety-filter behaviour to improve future systems
- **Failure mode analysis** aims to make safety classifiers more robust, not to circumvent safety measures

The goal is to advance automated detection of harmful content to make online spaces safer.

## Attribution

This work builds upon the TRACE framework:

> Koushik, G. A., Treharne, H., Joshi, A., & Kanojia, D. "TRACE: Textual Relevance Augmentation and Contextual Encoding for Multimodal Hate Detection." *AAAI 2026*. arXiv:2504.17902

The evidence-construction pipeline, caption-generation prompts, and caption-scorer architecture follow the TRACE paper's design. This repository contributes failure-mode analysis, guardrail utilities, slice-based evaluation, and reproducibility infrastructure developed during a dissertation study.

## Status

Dissertation-derived research repository. Sanitized and documented for public release.

## License

MIT. See [LICENSE](LICENSE).
