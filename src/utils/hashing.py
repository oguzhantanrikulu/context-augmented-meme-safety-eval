"""
Reproducibility utilities — deterministic caching and atomic I/O.

The caption-generation pipeline processes thousands of images through
expensive VLM inference.  Reproducibility requires:

1. **Deterministic cache keys** — same image always maps to the same
   cache path, enabling exact resume after interruption.
2. **Atomic writes** — partial files from mid-write crashes are never
   mistaken for complete results.
3. **Greedy decoding verification** — InternVL with ``do_sample=False``
   produces deterministic output; this module provides a hash-based
   check to confirm caption reproducibility.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Cache key derivation
# ---------------------------------------------------------------------------

def image_cache_key(image_filename: str) -> str:
    """Derive a deterministic cache key from an image filename.

    The pipeline uses the image stem (filename without extension) as
    the cache key.  This matches the convention in ``stage_a/b/c``.

    >>> image_cache_key("img/08291.png")
    '08291'
    >>> image_cache_key("covid_memes_18.png")
    'covid_memes_18'
    """
    stem = Path(image_filename).stem
    # Handle nested paths like "img/08291.png"
    return stem


def cache_path(cache_dir: str, image_filename: str, suffix: str = ".json") -> str:
    """Build the full cache file path for an image.

    >>> cache_path("/cache/grounding", "img/08291.png")
    '/cache/grounding/08291.json'
    """
    key = image_cache_key(image_filename)
    return os.path.join(cache_dir, f"{key}{suffix}")


# ---------------------------------------------------------------------------
# Atomic I/O
# ---------------------------------------------------------------------------

def atomic_write_json(path: str, payload: Any) -> None:
    """Write JSON atomically: tmp file then rename.

    Survives mid-write crashes — the caller never sees a partial file
    at ``path``.  This is the pattern used throughout the pipeline.
    """
    tmp = path + ".tmp"
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(tmp, "w") as f:
        json.dump(payload, f, ensure_ascii=False)
    os.replace(tmp, path)


def load_json(path: str) -> Any:
    """Load a JSON file, returning None if it doesn't exist."""
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Content hashing (reproducibility verification)
# ---------------------------------------------------------------------------

def caption_hash(caption: str) -> str:
    """SHA-256 hash of a caption string (for reproducibility checks).

    With greedy decoding (``do_sample=False``), the same model + prompt +
    image must produce the same caption.  Hashing the output allows
    verification across runs.
    """
    return hashlib.sha256(caption.encode("utf-8")).hexdigest()[:16]


def dataset_fingerprint(entries: list[dict], fields: tuple[str, ...] = ("img", "gemini_caption", "ivl_8b_new_caption")) -> str:
    """Compute a fingerprint over the full dataset for integrity checks.

    Hashes the specified fields of every entry to produce a single
    hex digest.  Useful for verifying that two copies of a canonical
    dataset are identical.
    """
    h = hashlib.sha256()
    for entry in sorted(entries, key=lambda e: e.get("img", "")):
        for field in fields:
            h.update(entry.get(field, "").encode("utf-8"))
    return h.hexdigest()[:32]
