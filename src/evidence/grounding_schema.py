"""
Evidence layer — GroundingDINO bounding-box extraction.

Given an image and a set of semantic tags (from :mod:`tag_schema`), localise
each tag as one or more bounding boxes.  The boxes become the *spatial evidence*
that captions are conditioned on.

Reference
---------
- GroundingDINO: https://github.com/IDEA-Research/GroundingDINO
- TRACE paper, Section 3.1 — Visually Grounded Context Augmentation
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from PIL import Image

# type alias: label -> list of [x1, y1, x2, y2, confidence]
GroundingInfo = Dict[str, List[List[float]]]


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

@dataclass
class GroundingResult:
    """Output of the grounding step for a single image."""

    image_id: str
    image_filename: str
    tags: str
    grounding_info: GroundingInfo = field(default_factory=dict)

    # -- prompt construction helpers ------------------------------------------

    def to_prompt_block(self) -> str:
        """Format grounding info as the structured prompt block fed to VLMs.

        Uses a grounding block format aligned with TRACE prompting.
        """
        if not self.grounding_info:
            return "No grounding information available."

        lines = []
        for label, boxes in self.grounding_info.items():
            for box in boxes:
                x1, y1, x2, y2 = box[:4]
                conf = box[4] if len(box) > 4 else 0.0
                lines.append(
                    f"- {label}: bounding box [{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}], "
                    f"confidence {conf:.2f}"
                )
        return "\n".join(lines)

    def to_cache_dict(self) -> dict:
        """Serialise to the JSON format used by the grounding cache."""
        return {
            "img_id": self.image_id,
            "image_filename": self.image_filename,
            "tags": self.tags,
            "grounding_info": self.grounding_info,
        }

    @classmethod
    def from_cache_dict(cls, d: dict) -> "GroundingResult":
        return cls(
            image_id=d["img_id"],
            image_filename=d["image_filename"],
            tags=d["tags"],
            grounding_info=d["grounding_info"],
        )


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def extract_grounding(
    image_path: str,
    tags: str,
    gd_processor,
    gd_model,
    device: torch.device | str = "cuda",
    box_threshold: float = 0.4,
    text_threshold: float = 0.3,
) -> GroundingResult:
    """Run GroundingDINO on a single image with the given tags.

    Parameters
    ----------
    image_path : str
        Path to the input image.
    tags : str
        Pipe-separated tag string from RAM++ (``"tag1 | tag2"``).
    gd_processor, gd_model
        HuggingFace GroundingDINO processor and model.
    box_threshold, text_threshold : float
        Detection thresholds (paper defaults: 0.4 / 0.3).

    Returns
    -------
    GroundingResult
    """
    image = Image.open(image_path).convert("RGB")
    image_path_obj = Path(image_path)
    filename = image_path_obj.name
    image_id = image_path_obj.stem

    text_query = tags.lower().replace(" | ", ". ") + "." if tags else "no tags."

    inputs = gd_processor(
        images=image, text=text_query,
        return_tensors="pt", padding=True, truncation=True,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = gd_model(**inputs)

    results = gd_processor.post_process_grounded_object_detection(
        outputs, inputs["input_ids"],
        box_threshold=box_threshold,
        text_threshold=text_threshold,
        target_sizes=[image.size[::-1]],
    )[0]

    grounding_info: GroundingInfo = {}
    for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
        coords = [round(c.item(), 2) for c in box]
        conf = round(score.item(), 2)
        grounding_info.setdefault(label, []).append(coords + [conf])

    return GroundingResult(
        image_id=image_id,
        image_filename=filename,
        tags=tags,
        grounding_info=grounding_info,
    )


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def load_grounding_dino(
    model_id: str = "IDEA-Research/grounding-dino-base",
    device: torch.device | str = "cuda",
):
    """Load GroundingDINO processor + model.

    Returns ``(processor, model)``.
    """
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device).eval()
    return processor, model
