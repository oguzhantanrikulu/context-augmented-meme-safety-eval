# VLM Failure Modes in Meme Caption Generation

This document catalogues failure modes observed during caption generation across three meme-safety datasets (FHM, HarMeme, PrideMM): 20,747 unique images / 21,147 split entries.

## 1. Gemini Safety Filter Blocks (Vertex AI)

**Symptom:** Empty output with `finishReason: SAFETY` or `PROHIBITED_CONTENT`.

**Root cause:** Vertex AI enforces a hard safety layer that `BLOCK_NONE` in the API request cannot override. This is distinct from Google AI Studio, where `BLOCK_NONE` fully disables filtering.

**Frequency:** 9 / 12,540 FHM entries (0.07%)

**Characteristics:**
- All 9 blocked images contain sensitive visual content (children in ambiguous contexts)
- 8/9 are label=1 (hateful) — the safety filter correlates with content the classifier needs most
- Deterministic: same images always blocked

**Mitigation:** IVL fallback — substitute the InternVL caption, which has no safety filter.

## 2. Gemini STOP-but-Empty

**Symptom:** `finishReason: STOP` but response text is empty.

**Root cause:** Soft safety decision — the model chose not to produce output despite no explicit block.

**Frequency:** 4 / 12,540 FHM entries

**Mitigation:** Same IVL fallback.

## 3. Gemini Degenerate Loop

**Symptom:** Output degenerates into repetitive tokens (e.g. `,1,1,1,1,...`).

**Frequency:** 1 / 12,540 FHM entries (img/76034.png)

**Mitigation:** Truncate at last sentence boundary; fall back to IVL if no clean truncation point.

## 4. InternVL Greedy-Decoding Loop

**Symptom:** With `do_sample=False` and `max_new_tokens=4096`, the model writes a coherent caption then enters a token-repetition loop, producing captions >2,000 characters.

**Frequency:** 10 / 12,540 FHM entries with captions exceeding 2,000 characters in the final dataset

**Characteristics:**
- 7/10 are label=0 (benign) — loop correlates with "uninteresting" images
- Deterministic: same model + prompt + image = same loop
- Loop starts after a complete, valid response
- Note: cache-level inspection flagged more candidate loops at looser length thresholds; the count above reflects captions that survive in the shipped canonical dataset (>2,000 chars).

**Impact:** Limited. CLIP tokenizers truncate at 77 tokens (~50 words), so the looped suffix is never seen by the classifier.

**Mitigation:** Kept as-is due to CLIP truncation. For non-CLIP downstream use, truncate at the first repeated sentence.

## 5. Text-Copied Captions (Data Pipeline Gap)

**Symptom:** Both `gemini_caption` and `ivl_8b_new_caption` are identical to the `text` (OCR) field.

**Root cause:** Caption generation was not run for certain data splits. The merge script copied OCR text to both caption fields as a placeholder.

**Frequency:** 531 / 3,544 HarMeme entries (15%) — exclusively in val/test splits.

**Impact:** Severe for evaluation. With text-copied captions, all caption modes (Gemini, IVL, text-only) are functionally identical at test time. Reported caption-mode comparisons are meaningless on affected splits.

**Mitigation:** Sourced real captions from a backup generation run (`harmeme_fixed_splits_ivl8b_cleaned.csv`). All 531 entries now have genuine dual captions.

## 6. Label-Correlated Caption Language

**Observation (not a bug):** Safety-relevant terms ("offensive", "stereotype", "mocking") appear more frequently in captions for hateful memes.

**Analysis:** This is **intended behaviour**, not leakage. The prompt explicitly instructs the captioner to "note any cultural references, stereotypes, or potentially offensive content." The TRACE paper's own appendix examples contain these terms.

**Frequency:** "offensive" appears in 1,546 / 12,540 FHM IVL captions. Among those, 66.3% are label=1, versus 33.5% among captions *without* the term (37.5% overall base positive rate).

**Implication:** The classifier may partly learn to detect these terms rather than visual-textual incongruity. This is a feature of the pipeline design, not a confound — but it should be reported in ablation studies.

## Summary Table

| Failure Mode | Source | Count | Rate | Repair |
|---|---|---|---|---|
| PROHIBITED_CONTENT | Gemini / Vertex | 9 | 0.07% | IVL fallback |
| STOP-but-empty | Gemini | 4 | 0.03% | IVL fallback |
| Degenerate loop | Gemini | 1 | <0.01% | Truncate / IVL |
| Greedy loop | InternVL | 10 | 0.08% | Kept (CLIP truncates) |
| Text-copied | Pipeline gap | 531 | 15% (HarMeme) | Backup source |
