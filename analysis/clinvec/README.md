# ClinVec ICD-10-CM disease features vs. current ICD representation

Question: does replacing the disease block (ICD multi-hot + hierarchy tokens -> SVD-50) with pretrained
ClinVec ICD-10-CM embeddings (mean-pooled -> PCA-50) improve approval prediction? Nothing outside this
directory is modified; ClinVec is not retrained. Results: `SUMMARY.md`.

Run order (`cache/` is gitignored):
1. `uv run python analysis/clinvec/fetch.py` - ClinVec_icd10cm.csv + ClinGraph_nodes.csv from Harvard Dataverse (md5-checked)
2. `uv run python analysis/clinvec/map_codes.py` - exact-match coverage -> `coverage.json`, `unmatched_codes.csv`
3. `uv run python analysis/clinvec/run.py --seeds 0 1 2 3 4 --check-baseline` - fits models -> `predictions/`, `pca_info.json`
3b. `uv run python analysis/clinvec/run.py --seeds 0 1 2 3 4 --disease-only` (molecule block dropped; writes `clinvec_do_*` and `icd_do`)
4. `uv run python analysis/clinvec/evaluate.py <seed> baseline_replica` (per seed) -> `results_baseline_replica_s*.csv`;
   `results_all_seeds.csv` is their concatenation. `... 0 abl_md` compares to the stored baseline predictions.

Design notes
- Mapping: codes uppercased, dots/whitespace stripped on both sides; exact full-code match only (no parent/sibling fallback).
- Disease vector = mean of matched ClinVec vectors over a row's ICD codes (unmatched codes of a partly covered row are ignored).
- PCA-50 is fit on covered inner-train rows (same 10% stratified inner-val split / seed as `fit_encoders_clf`), applied to val/test.
- Molecule block, XGBoost defaults (`dsm.model`), labels, split, and eval code are the baseline's. `run.py` mirrors
  `fit_encoders_clf` rather than editing it.
- Missing-feature strategy (full cohort): disease block = 0 (PCA-space train mean) plus a `clinvec_missing` flag.
- Calibration is skipped; stored `abl_md` predictions are raw scores, so raw is like-for-like.
- Baseline: the stored `runs/abl_md` predictions do not reproduce bit-for-bit when refit here (ROC 0.7506 stored vs 0.7651 refit,
  seed 0; corr 0.93), so the headline comparison uses `baseline_replica` (the same recipe refit in the same run, 5 seeds). Single-seed
  comparisons against the stored file are in `results_abl_md_s0.csv`.
