"""Cache naming, versioned fingerprints and atomic JSON I/O.

Filename-stem keys are compatibility identifiers, not content hashes. Namespace
caches by dataset/run and validate model/prompt/input provenance before reuse.
Greedy decoding alone does not guarantee identical output across environments.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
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
    stem = Path(image_filename.replace("\\", "/")).stem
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

def _replace_json(temporary: str, path: str) -> None:
    """Retry short Windows sharing conflicts without removing the old file."""
    for delay in (0.005, 0.010, 0.020, 0.040, 0.080):
        try:
            os.replace(temporary, path)
            return
        except PermissionError as error:
            # Windows can report either access denied or a sharing violation
            # while another writer is finishing a replace on the same path.
            if getattr(error, "winerror", None) not in (5, 32):
                raise
            time.sleep(delay)
    os.replace(temporary, path)


def atomic_write_json(path: str, payload: Any) -> None:
    """Write JSON atomically: tmp file then rename.

    Survives mid-write crashes — the caller never sees a partial file
    at ``path``.  This is the pattern used throughout the pipeline.
    """
    path = os.fspath(path)
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory,
                                         prefix=".json-", suffix=".tmp", delete=False) as handle:
            temporary = handle.name
            json.dump(payload, handle, ensure_ascii=False, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        _replace_json(temporary, path)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)


def load_json(path: str) -> Any:
    """Load a JSON file, returning None if it doesn't exist."""
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Content hashing (reproducibility verification)
# ---------------------------------------------------------------------------

def caption_hash(caption: str) -> str:
    """SHA-256 hash of a caption string (for reproducibility checks).

    Hashing verifies output equality; greedy decoding alone does not guarantee
    identical results across precision, kernels, devices or model revisions.
    """
    return hashlib.sha256(caption.encode("utf-8")).hexdigest()[:16]


def dataset_fingerprint(entries: list[dict], fields: tuple[str, ...] = ("img", "gemini_caption", "ivl_8b_new_caption")) -> str:
    """Compute a fingerprint over the full dataset for integrity checks.

    Hashes the specified fields of every entry to produce a single
    hex digest.  Useful for verifying that two copies of a canonical
    dataset are identical.
    """
    # Encode field and record boundaries: ["ab", "c"] must differ from ["a", "bc"].
    # Sorting serialised rows also makes duplicate-image records order independent.
    rows = sorted(json.dumps([entry.get(field, "") for field in fields],
                             ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                  for entry in entries)
    payload = json.dumps({"schema": 2, "fields": fields, "rows": rows},
                         ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]
