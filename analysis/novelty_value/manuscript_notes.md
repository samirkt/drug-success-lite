# Biological features vs. structural novelty (final models: `runs_repro/`)

Run: `DSM_RUNS=runs_repro uv run python analysis/novelty_value/run.py` -> `results_{auc,delta}_runs_repro.csv`. (`*_runs.csv` = superseded earlier `runs/` models; do not cite.) `runs_repro/` has no `abl_target_genes`, so that row is omitted. Existing predictions/models untouched.

**Design.** Post-hoc over saved test predictions (2,637 rows, 1,137 drugs; unseen-only 367 rows / 291 drugs / 103 positives). Novelty = max ECFP4 Tanimoto to any other train+valid drug. Drug-level tertiles (all: cutoffs 0.42/0.755; unseen: 0.34/0.755) and fixed bins (<0.4, 0.4-0.6, >=0.6). Drug-cluster bootstrap (1000), paired across models. Single temporal split replaces per-CV-fold similarity.

**Results.** Overall AUC: mol .721, dis .656, tgt .626, pwy .593, admet .714, md .773, md+t .769, md+p .769, md+a .765, md+tp .768, full .771.
- Molecule-only AUC declines with novelty only weakly: all-drugs low-high -0.046 [-0.12,+0.03]; unseen -0.027 [-0.20,+0.13].
- Biology adds nothing over molecule+disease: full-md = -0.002 [-0.02,+0.01] (all), +0.003 [-0.05,+0.06] (unseen); each of t/p/a/tp likewise within +-0.02.
- Novelty dependence: full-md low-high -0.001 [-0.04,+0.04] (all), -0.038 [-0.18,+0.12] (unseen). The earlier md+target "novel-drug" hint (tertile +0.063 [-0.04,+0.16]; fixed bins +0.110 [+0.02,+0.20]) is a single exploratory contrast, not corrected for multiplicity, and does not hold in the all-drug view.
- Standalone: target/pathway are significantly worse than molecule-only (-0.10/-0.13 all; -0.13/-0.11 unseen); ADMET ~ molecule (-0.007). Disease-only does relatively better for novel drugs (all-drug low-high +0.090 [+0.00,+0.18]).

**Verdict.** Not supported. Molecules degrade slightly with novelty (not significantly); target/pathway/ADMET do not compensate and do not improve on molecule+disease at any novelty level. Caveats: ~100 unseen drugs per tertile (CIs +-0.1-0.2); seen drugs are memorized in the all-drug view; positive rate varies by stratum; many contrasts, so isolated CIs excluding 0 are exploratory.
