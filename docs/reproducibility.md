# Reproducibility

This document describes the measures taken to ensure reproducible results across the evidence-construction and evaluation pipeline.

## Deterministic Caption Generation

### InternVL-2.5-8B

- **Greedy decoding** (`do_sample=False`): Given the same model weights, prompt, and input image, InternVL produces byte-identical output.
- **Verification:** We confirmed this by re-running Stage C on a subset and comparing SHA-256 hashes of the output captions. 3/4 of the TRACE paper's published appendix captions match our pipeline output exactly (the fourth differs due to a model version update).

### Gemini 2.5 Flash

- **Temperature 0.0** via Vertex AI Batch Prediction.
- **Not strictly deterministic:** Cloud API inference may vary across hardware or software updates. Our captions were generated in a single batch job; re-running may produce slightly different wording.
- **Batch job ID** is recorded for provenance.

## Cache Architecture

Every pipeline stage writes per-image results to a JSON cache:

```
cache/
  grounding/{img_id}.json    # Stage A: tags + bounding boxes
  gemini/{img_id}.json       # Stage B: Gemini caption
  ivl/{img_id}.json          # Stage C: InternVL caption
```

**Properties:**
- **Resumable:** Each stage skips images whose cache file already exists.
- **Atomic writes:** Files are written to `{path}.tmp` then renamed, preventing partial-file corruption from interrupted runs.
- **Deterministic keys:** Cache key = image filename stem (e.g. `08291` for `img/08291.png`).

## Canonical Dataset Fingerprints

Use `src/utils/hashing.dataset_fingerprint()` to verify dataset integrity:

```python
from src.utils.hashing import dataset_fingerprint
import json

with open("canonical_captions/fhm_captions_canonical.json") as f:
    entries = json.load(f)

print(dataset_fingerprint(entries))
# Deterministic 32-char hex digest over (img, gemini_caption, ivl_8b_new_caption)
```

## Random Seeds

| Dataset | Default Seed | Source |
|---------|-------------|--------|
| FHM | 121 | TRACE paper convention |
| HarMeme | 42 | Dissertation convention |
| PrideMM | 42 | Dissertation convention |

Seeds control: PyTorch, NumPy, Python `random`, CUDA deterministic mode.

## Hardware

Dissertation experiments were run on:
- **Caption generation:** Google Colab Pro (T4 / A100 GPU)
- **Training:** NVIDIA A100-SXM4-80GB
- **Batch prediction:** Vertex AI (Gemini 2.5 Flash)

## Known Sources of Non-Reproducibility

1. **Gemini API updates:** Cloud model weights may change between runs.
2. **Floating-point non-determinism:** Cross-GPU reproducibility is not guaranteed even with fixed seeds (cuDNN autotuning, different GPU architectures).
3. **InternVL token loop:** Greedy decoding is deterministic *per model version*. A model update could change which images trigger loops.
