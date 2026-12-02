# Evaluation protocol and reproducibility package

## Decision rule

The scoring API defaults to threshold 0.5. Calling `compute_binary_metrics(..., threshold=None)` is rejected; implicit optimization on evaluation labels is no longer supported. To calibrate, call `find_best_threshold` on a separate validation/calibration set, then pass its returned threshold explicitly to test and slice scoring. All slices use one frozen threshold unless a separately justified policy explicitly specifies otherwise.

The precision-recall threshold-index alignment bug was already repaired in historical commit `a7bd8529971d84fea878604f2373191106e6be52`; this change adds a regression test and does not claim to have discovered it again. The remaining defect was implicit test-label threshold selection, including a separately optimized threshold within every slice.

F1 is binary positive-class F1. `avg_precision` is sklearn average precision. AUROC requires both classes; single-class AUROC is `null`. All-positive average precision is 1; no-positive average precision is represented as 0, with the class composition retained. Report positive rate and subgroup sample size alongside metrics. Small slices do not support reliable comparative claims.

## Independence and provenance

The CLI checks unique sample IDs and disjoint calibration/test IDs. This is necessary but insufficient: near-duplicates, shared image templates, source documents or meme families can still cross splits. Recover explicit dataset/split manifests, image-family identities, model revision, scorer state, caption prompt/version, blocked-output policy, label mapping and score semantics for each historical run. File hashes identify the supplied score file; they do not prove its origin.

Trained-run table `best_f1` / `best_thr` values are retained unchanged as historical evidence. Their title is not evidence of validation-only selection. The archived headline rows were selected from test results across a sweep. Treat those results as exploratory until choices are frozen on training/validation and tested independently. Report cross-dataset transfer experiments separately from within-dataset tests.

## Missing executable research components

The current repo includes component utilities, not the full 78-run workflow. Recover the original training entry point, manifest loader, CLIP fusion/classifier, caption scorer construction/training, checkpoint metadata and evaluation exporters before claiming end-to-end reproduction. The YAML files alone do not instantiate or train those models.

Create a private recovery package first. For every run, include code commit, resolved configuration, dependency lock, dataset revision and split hashes, checkpoint hash, random seed, selected epoch, selection split, label mapping, prediction schema and output checksums. Link captions to their sources without redistributing restricted images or private data. Public disclosure must respect collaborators' unpublished work and dataset/model terms.

Acceptance for a public reproduction release:

1. A new environment can run a small permitted synthetic or public-data fixture without cloud credentials.
2. Validation chooses all thresholds and checkpoints; test metrics are computed without adjustment.
3. Example counts and score-file hashes match the declared manifest.
4. Published aggregate tables are regenerated from score rows and numerical differences explained.
5. A seed or bootstrap analysis quantifies uncertainty; paired comparisons use identical held-out examples.
6. Failures, blocked outputs and negative results remain in the denominator or have an explicit exclusion rule.

## Cache and fingerprint changes

`image_cache_key` is a compatibility helper based on filename stem. It handles Windows separators on any platform but is not safe as a cross-dataset global cache key. Use a dataset/run namespace; a future cache must incorporate image content, prompt, model revision and generation configuration before claiming safe automatic reuse.

`dataset_fingerprint` now uses canonical JSON records and schema version 2. Field boundaries and duplicate-image row ordering are unambiguous. Old hashes are not silently upgraded. Atomic JSON writes use unique sibling temporary files and atomic replacement; concurrent writers leave one complete valid payload. This guarantees file integrity, not which writer wins or whether repeated inference was avoided.
