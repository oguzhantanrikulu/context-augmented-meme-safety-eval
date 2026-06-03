"""
Caption guardrails — detecting and repairing degenerate VLM outputs.

Real-world caption generation pipelines encounter several failure modes.
This module catalogues them and provides repair utilities.

Failure Modes Observed
----------------------

**Gemini (via Vertex AI Batch Prediction)**

1. ``PROHIBITED_CONTENT`` — Vertex safety filter blocks generation entirely.
   Unlike AI Studio, ``BLOCK_NONE`` does not override this on Vertex.
   Manifests as empty output or ``finishReason: SAFETY``.
   - FHM: 9 / 12,540 entries blocked (~0.07%)

2. ``STOP``-but-empty — Model returns ``finishReason: STOP`` with no text.
   Soft safety block; the model chose not to produce output.
   - FHM: 4 / 12,540

3. Degenerate loop — Model enters a repetition loop (e.g. ``,1,1,1,...``).
   - FHM: 1 / 12,540 (img/76034.png)

**InternVL-2.5-8B (greedy decoding)**

4. Token loop — With ``do_sample=False`` and ``max_new_tokens=4096``,
   the model sometimes loops after completing a coherent response.
   Greedy decoding is deterministic, so same input always triggers it.
   - FHM: 10 / 12,540 captions exceed 2,000 chars (7/10 on label=0 benign)
   - Impact limited: CLIP tokenizer truncates at 77 tokens.

**Cross-dataset**

5. Text-copied captions — When caption generation was not run for certain
   splits, OCR text was copied to both caption fields as a placeholder.
   - HarMeme val+test: 531 / 3,544 entries (repaired from backup source)

Repair Strategy
---------------
- ``PROHIBITED_CONTENT`` / empty Gemini → fall back to IVL caption
- Degenerate Gemini loop → truncate at last sentence boundary, or IVL fallback
- IVL loops → kept as-is (CLIP 77-token truncation limits impact)
- Text-copied → must be regenerated or sourced from backup
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Optional


class CaptionIssue(str, Enum):
    OK = "ok"
    EMPTY = "empty"
    NO_CAPTION = "no_caption"           # literal "No caption" placeholder
    DEGENERATE_LOOP = "degenerate_loop"
    TEXT_COPIED = "text_copied"         # caption == OCR text
    TOKEN_LOOP = "token_loop"           # InternVL greedy-decoding loop


@dataclass
class CaptionDiagnosis:
    gemini_issue: CaptionIssue = CaptionIssue.OK
    ivl_issue: CaptionIssue = CaptionIssue.OK


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------

_LOOP_PATTERN = re.compile(r"(.{3,30}?)\1{5,}")  # same 3-30 char chunk repeated 5+ times


def diagnose_caption(caption: str, ocr_text: str = "") -> CaptionIssue:
    """Classify a single caption string."""
    if not caption or not caption.strip():
        return CaptionIssue.EMPTY

    if caption.strip() == "No caption":
        return CaptionIssue.NO_CAPTION

    if ocr_text and caption.strip() == ocr_text.strip():
        return CaptionIssue.TEXT_COPIED

    if len(caption) > 2000 and _LOOP_PATTERN.search(caption):
        return CaptionIssue.DEGENERATE_LOOP

    if len(caption) > 2000:
        # Long but not pattern-looping — likely InternVL token loop
        return CaptionIssue.TOKEN_LOOP

    return CaptionIssue.OK


def diagnose_entry(
    gemini_caption: str,
    ivl_caption: str,
    ocr_text: str = "",
) -> CaptionDiagnosis:
    """Diagnose both captions for a single meme entry."""
    return CaptionDiagnosis(
        gemini_issue=diagnose_caption(gemini_caption, ocr_text),
        ivl_issue=diagnose_caption(ivl_caption, ocr_text),
    )


# ---------------------------------------------------------------------------
# Repair
# ---------------------------------------------------------------------------

def repair_gemini(
    gemini_caption: str,
    ivl_caption: str,
    max_length: int = 500,
) -> str:
    """Repair a degenerate Gemini caption.

    Strategy:
    - Empty / "No caption" → IVL fallback
    - Degenerate loop → truncate at last sentence boundary, or IVL fallback
    - Otherwise → return as-is
    """
    issue = diagnose_caption(gemini_caption)

    if issue in (CaptionIssue.EMPTY, CaptionIssue.NO_CAPTION, CaptionIssue.TEXT_COPIED):
        return ivl_caption

    if issue == CaptionIssue.DEGENERATE_LOOP:
        truncated = gemini_caption[:max_length]
        last_period = truncated.rfind(".")
        if last_period > 80:
            return gemini_caption[: last_period + 1]
        return ivl_caption

    return gemini_caption


def repair_dataset(entries: list[dict]) -> tuple[list[dict], dict]:
    """Repair all entries in a caption dataset.

    Parameters
    ----------
    entries : list of dict
        Each dict must have ``text``, ``gemini_caption``, ``ivl_8b_new_caption``.

    Returns
    -------
    repaired : list of dict
        Entries with repaired ``gemini_caption``.
    stats : dict
        Counts of each issue type encountered.
    """
    stats = {issue.value: 0 for issue in CaptionIssue}
    repaired = []

    for entry in entries:
        e = dict(entry)
        diag = diagnose_entry(
            e.get("gemini_caption", ""),
            e.get("ivl_8b_new_caption", ""),
            e.get("text", ""),
        )

        stats[diag.gemini_issue.value] += 1

        if diag.gemini_issue != CaptionIssue.OK:
            e["gemini_caption"] = repair_gemini(
                e.get("gemini_caption", ""),
                e.get("ivl_8b_new_caption", ""),
            )

        repaired.append(e)

    return repaired, stats
