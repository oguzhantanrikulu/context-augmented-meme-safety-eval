# Method Summary

## Problem

Vision-Language Models (VLMs) struggle with multimodal meme safety classification. Zero-shot VLMs achieve near-random performance on challenging benchmarks (e.g. Gemini Flash 2.5 scores AUROC 0.50 on HarMeme). The core difficulty is that hateful memes exploit the *gap* between visual content and overlaid text — the harm emerges from their combination, not from either modality alone.

## Core Idea: Evidence Construction Before Classification

Rather than feeding raw images to a classifier, we first build a structured **evidence layer** that makes implicit visual content explicit:

```
Image → Tags → Grounding → Captions → Caption Selection → Classification
```

This transforms the classification problem from "is this meme hateful?" into "given this detailed, grounded description of what the meme shows, is it hateful?" — a much easier problem for CLIP-based classifiers.

## Pipeline

### Stage A — Visual Grounding

1. **RAM++** (Recognize Anything Plus) extracts semantic tags from the image:
   `"person | protest sign | crowd | text overlay"`

2. **GroundingDINO** localises each tag as bounding boxes with confidence scores:
   `person: [120, 50, 340, 480] conf=0.87`

### Stage B — Gemini Captioning

The grounding evidence is formatted into a structured prompt (see `configs/captioning.yaml`) and sent to **Gemini 2.5 Flash** via Vertex AI Batch Prediction. The prompt instructs the model to describe visual content, spatial relationships, text overlays, tone, and any potentially offensive elements.

### Stage C — InternVL Captioning

The same prompt is sent to **InternVL-2.5-8B** with greedy decoding (`do_sample=False`), producing a deterministic alternative caption.

### Stage D — Caption Selection

Each meme now has three text candidates:
- `[0]` Original OCR / meme text
- `[1]` InternVL caption
- `[2]` Gemini caption

A **caption scorer** (5-layer MLP with Gumbel-Softmax) learns to select the most informative candidate during training. The scorer is trained jointly with the classifier using a relevance loss.

### Classification

The selected caption is encoded alongside the image using **OpenCLIP (XLM-RoBERTa-Large-ViT-H/14)** with cross-attention fusion. Training uses Focal Loss with label smoothing.

## Key Results (Dissertation)

| Dataset | Best AUROC | Model | Caption Mode |
|---------|-----------|-------|-------------|
| HarMeme | 0.929 | CLIP ViT-L/14 | Gemini |
| PrideMM | 0.875 | CLIP ViT-L/14 | Gemini |

Caption mode ranking (mean AUROC across all runs): **Gemini+IVL (0.866) > Cosine-Best (0.856) > IVL (0.845) > Concat (0.839) > Text (0.826) > Gemini (0.801) > None (0.623)**. Note: Gemini alone has the single best run (HarMeme 0.929) but the highest variance; multi-source selection is most reliable on average.

## What This Repo Provides

This is a **research companion repository**, not a full training framework. It provides:

- Modular implementations of each pipeline stage
- Caption guardrail detection and repair utilities
- Evaluation metrics with disaggregated slice analysis
- Documented failure modes from real-world deployment
- Reproducibility infrastructure (deterministic caching, content hashing)
