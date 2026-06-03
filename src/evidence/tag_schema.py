"""
Evidence layer — RAM++ tag recognition.

Extracts semantic tags from meme images using RAM++ (Recognize Anything Plus).
Tags feed into the grounding stage, which localises each tag as a bounding box.

Reference
---------
- RAM++: https://github.com/xinyu1205/recognize-anything
- TRACE paper, Section 3.1 — Visually Grounded Context Augmentation
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import torch
from PIL import Image


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

@dataclass
class TagResult:
    """Output of the tag-recognition step for a single image."""

    image_id: str
    raw_tags: str                       # "tag1 | tag2 | tag3"
    tags: List[str] = field(default_factory=list)

    def __post_init__(self):
        if not self.tags and self.raw_tags:
            self.tags = [t.strip() for t in self.raw_tags.split("|") if t.strip()]

    @property
    def grounding_query(self) -> str:
        """Format tags as a GroundingDINO text query."""
        return ". ".join(t.lower() for t in self.tags) + "." if self.tags else "no tags."


# ---------------------------------------------------------------------------
# Recognition
# ---------------------------------------------------------------------------

def recognize_tags(
    image_path: str,
    ram_model,
    ram_transform,
    device: torch.device | str = "cuda",
) -> TagResult:
    """Run RAM++ inference on a single image.

    Parameters
    ----------
    image_path : str
        Path to the input image.
    ram_model : ram_plus
        Loaded RAM++ model (``ram_plus(pretrained=..., image_size=384, vit='swin_l')``).
    ram_transform : callable
        Pre-processing transform returned by ``ram.get_transform(image_size=384)``.
    device : str or torch.device

    Returns
    -------
    TagResult
        Recognised tags.
    """
    from ram import inference_ram as inference          # lazy import — heavy dependency

    image_id = image_path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    tensor = ram_transform(Image.open(image_path).convert("RGB")).unsqueeze(0).to(device)

    with torch.no_grad():
        tags = inference(tensor, ram_model)

    return TagResult(image_id=image_id, raw_tags=tags[0])


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def load_ram(
    checkpoint: str,
    device: torch.device | str = "cuda",
    image_size: int = 384,
    vit: str = "swin_l",
):
    """Load RAM++ model and transform.

    Returns ``(model, transform)`` ready for :func:`recognize_tags`.
    """
    from ram.models import ram_plus
    from ram import get_transform

    model = ram_plus(pretrained=checkpoint, image_size=image_size, vit=vit)
    model = model.eval().to(device)
    transform = get_transform(image_size=image_size)
    return model, transform
