"""
Caption selection — choosing the best caption candidate for classification.

TRACE generates multiple caption candidates per meme image:
  [0] OCR / meme text  (always available)
  [1] InternVL-2.5-8B  caption
  [2] Gemini 2.5 Flash  caption

At inference time one candidate must be selected.  Three strategies are
implemented here, ordered by the paper's reported effectiveness:

1. **Gumbel-Softmax caption scorer** (``select_by_scorer``)
   A 5-layer MLP trained with a relevance loss to predict which caption
   is most informative for the downstream classifier.  Uses Gumbel-Softmax
   for differentiable discrete selection during training.

2. **Cosine similarity** (``select_by_cosine``)
   Picks the caption whose CLIP text embedding is closest to the image
   embedding.  No extra parameters — fully unsupervised.

3. **Argmax / fixed index** (``select_fixed``)
   Always picks a predetermined caption slot (e.g. always Gemini).
   Baseline for ablation.

Reference
---------
- TRACE paper, Section 3.2 — Caption-aware Text Encoder Fine-tuning (caption scorer component)
- ``utils/caption_selection.py`` in the original TRACE repo
"""

from __future__ import annotations

from enum import Enum
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class SelectionStrategy(str, Enum):
    SCORER = "scorer"
    COSINE = "cosine"
    FIXED = "fixed"


# ---------------------------------------------------------------------------
# Strategy 1 — Learned caption scorer (Gumbel-Softmax MLP)
# ---------------------------------------------------------------------------

def select_by_scorer(
    text_features: torch.Tensor,
    caption_scorer: nn.Module,
) -> torch.Tensor:
    """Score each candidate via the learned caption-scorer MLP.

    Parameters
    ----------
    text_features : Tensor  [batch, num_candidates, dim]
        CLIP text embeddings for each caption candidate.
    caption_scorer : nn.Module
        The 5-layer MLP that outputs a scalar relevance score per candidate.

    Returns
    -------
    best_indices : Tensor [batch]
        Index of the selected candidate per sample.
    """
    B, C, D = text_features.shape
    flat = text_features.view(B * C, D)
    scores = torch.sigmoid(caption_scorer(flat).squeeze(-1))  # [B*C]
    scores = scores.view(B, C)
    return scores.argmax(dim=1)


# ---------------------------------------------------------------------------
# Strategy 2 — Cosine similarity (unsupervised)
# ---------------------------------------------------------------------------

def select_by_cosine(
    image_features: torch.Tensor,
    text_features: torch.Tensor,
) -> torch.Tensor:
    """Pick the caption closest to the image in CLIP embedding space.

    Parameters
    ----------
    image_features : Tensor [batch, dim]
    text_features  : Tensor [batch, num_candidates, dim]

    Returns
    -------
    best_indices : Tensor [batch]
    """
    image_norm = F.normalize(image_features, p=2, dim=-1)          # [B, D]
    text_norm = F.normalize(text_features, p=2, dim=-1)            # [B, C, D]
    sims = torch.bmm(
        image_norm.unsqueeze(1),        # [B, 1, D]
        text_norm.transpose(1, 2),      # [B, D, C]
    ).squeeze(1)                        # [B, C]
    return sims.argmax(dim=1)


# ---------------------------------------------------------------------------
# Strategy 3 — Fixed index (ablation baseline)
# ---------------------------------------------------------------------------

def select_fixed(
    num_samples: int,
    index: int = 2,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Always return the same caption index (default: Gemini = index 2)."""
    return torch.full((num_samples,), index, dtype=torch.long, device=device)


# ---------------------------------------------------------------------------
# Gumbel-Softmax utilities (training-time differentiable selection)
# ---------------------------------------------------------------------------

def gumbel_softmax_select(
    logits: torch.Tensor,
    temperature: float = 0.1,
    hard: bool = True,
) -> torch.Tensor:
    """Apply Gumbel-Softmax to caption-scorer logits.

    During training, ``hard=True`` gives a straight-through estimator:
    forward pass is one-hot, backward pass uses the soft distribution.

    Parameters
    ----------
    logits : Tensor [batch, num_candidates]
        Raw scores from the caption scorer.
    temperature : float
        Gumbel temperature (lower = sharper).
    hard : bool
        If True, return one-hot in forward, soft gradient in backward.

    Returns
    -------
    selection : Tensor [batch, num_candidates]
        Soft or hard selection mask.
    """
    return F.gumbel_softmax(logits, tau=temperature, hard=hard, dim=-1)


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

def select_best_caption(
    strategy: SelectionStrategy | str,
    text_features: torch.Tensor,
    image_features: Optional[torch.Tensor] = None,
    caption_scorer: Optional[nn.Module] = None,
    fixed_index: int = 2,
) -> torch.Tensor:
    """Unified dispatcher for caption selection.

    Returns indices into the candidate axis (dim=1 of ``text_features``).
    """
    strategy = SelectionStrategy(strategy)
    B = text_features.size(0)

    if strategy == SelectionStrategy.SCORER:
        assert caption_scorer is not None, "scorer strategy requires caption_scorer"
        return select_by_scorer(text_features, caption_scorer)

    if strategy == SelectionStrategy.COSINE:
        assert image_features is not None, "cosine strategy requires image_features"
        return select_by_cosine(image_features, text_features)

    # FIXED
    return select_fixed(B, index=fixed_index, device=text_features.device)
