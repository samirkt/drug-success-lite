# E4: Generalization (seen vs unseen drugs, initial trial phase)

**Protocol:** `validation/PROTOCOL.md` §2 (E4). **Sub-plan:** `validation/plans/E4_generalization.md`.

**Primary model:** full (MD reported alongside). **No training:** frozen test scores from E2.

**Question:** does the advantage over historical rates hold for drugs never seen in training, and across the phase at which programs entered the clinic?

## What was done (`run.py`)
- **Subgroups** of the 2,637 test programs (starts 2020+):
  - **Molecule (primary):** seen vs unseen, i.e. whether the molecule fingerprint appears in any training program.
  - **Drug ID:** seen vs unseen by drug ID, for continuity.
  - **Initial phase:** phase of the earliest-starting linked trial (ties go to the lowest phase; Other = N/A or unknown). No level needed merging.
- **Each subgroup is re-ranked on its own.** All methods are evaluated; drug-cluster paired bootstrap, B = 2,000.
- **Holm family:** full − combined rate, top 10%, across the 9 prespecified subgroups.
- **Composition** of the global top 10% (264 programs).
- **Exploratory:**
  - difference-in-differences, unseen vs seen;
  - **added after seeing the results:** programs with a new drug ID but a molecule already in training (122 programs, 83 drugs). Not in the Holm family.

## Results

**Top-10% approval rate (within subgroup), with ROC-AUC in brackets:**

| Subgroup | Programs (drugs), approval rate | Full | MD | Combined rate | Full − combined, top 10% | Holm p |
|---|---|---|---|---|---|---|
| **Seen molecule** | 2,367 (922), 23.9% | 67.6% [0.778] | 68.3% [0.780] | 60.4% [0.759] | +7.2 [1.4, 16.0], p = 0.025 | 0.20 |
| **Unseen molecule** | 270 (215), 21.5% | 44.4% [0.708] | 25.9% [0.703] | 38.9% [0.678] | +5.6 [−14.8, 32.4], p = 0.49 | 1.00 |
| Seen drug ID | 2,270 (846), 23.0% | 66.1% [0.781] | 66.1% [0.782] | 61.2% [0.769] | +4.8 [−1.9, 12.4], p = 0.15 | 0.77 |
| Unseen drug ID | 367 (291), 28.1% | 70.0% [0.714] | 64.6% [0.711] | 44.6% [0.625] | +25.5 [5.3, 48.3], p = 0.017 | 0.15 |
| Phase 1 | 376 (292), 14.4% | 50.5% [0.755] | 49.5% [0.775] | 37.2% [0.727] | +13.3 [0.0, 32.1], p = 0.075 | 0.45 |
| Phase 2 | 614 (469), 21.7% | 54.4% [0.722] | 50.5% [0.713] | 57.0% [0.735] | −2.6 [−13.7, 12.6], p = 0.96 | 1.00 |
| Phase 3 | 406 (304), 34.0% | 82.8% [0.779] | 90.1% [0.804] | 82.8% [0.743] | 0.0 [−12.3, 19.4], p = 0.68 | 1.00 |
| Phase 4 | 629 (359), 25.8% | 77.9% [0.817] | 74.7% [0.802] | 63.5% [0.783] | +14.4 [1.6, 28.3], p = 0.032 | 0.22 |
| Other (N/A or unknown) | 612 (375), 22.4% | 57.2% [0.769] | 55.6% [0.777] | 50.6% [0.778] | +6.5 [−10.5, 19.9], p = 0.52 | 1.00 |
| *Exploratory: new drug ID, known molecule* | 122 (83), 38.5% | 83.6% [0.755] | 83.6% [0.742] | 50.8% [0.578] | +32.8 [0.0, 72.1], p = 0.052 | — |

**Difference-in-differences** ((full − combined | unseen) − (full − combined | seen)), top 10%:
- **by molecule:** −1.6 pp [−24.4, 25.3], p = 0.98. ROC-AUC: +0.012 [−0.073, 0.096].
- **by drug ID:** +20.6 pp [0.8, 43.5], p = 0.042. ROC-AUC: +0.078 [0.003, 0.155].

**Composition of the global top 10%** (whole test set → full / MD / combined):
- **Unseen molecules:** 10.2% → 3.0% / 3.8% / 1.5%.
- **Unseen drug IDs:** 13.9% → 12.1% / 12.9% / 1.5%.
- **Initial phase 1 / 2 / 3 / 4 / Other:**
  - whole test set: 14 / 23 / 15 / 24 / 23%;
  - full model's top 10%: 12 / 25 / 19 / 25 / 20%.

**Figures:**
- `figures/e4_subgroups`: levels by subgroup;
- `figures/e4_differences`: full − combined and MD − combined by subgroup;
- `figures/e4_composition`: what the top 10% is made of.

## Interpretation
1. **Truly new molecules: the model ranks them, but an advantage over historical rates isn't shown.**
   - On the 270 programs whose molecule is absent from training, the full model's top 10% is 44% approved against 21.5% at random, and its ROC-AUC is 0.71 (vs 0.78 for seen molecules).
   - Against the combined rate (which for new drugs is essentially the disease rate) the difference is +5.6 pp with a CI from −15 to +32. The MD model's top 10% is near random (25.9%).
   - With 27 programs in each subgroup's top 10%, this subgroup can't establish an advantage, nor rule one out. The difference-in-differences (−1.6 pp [−24, 25]) gives no evidence that the advantage differs from seen molecules either.
2. **"Unseen drug" by drug ID overstates generalization.**
   - The large unseen-drug-ID advantage (+25.5 pp; ROC-AUC +0.09) comes mostly from 122 programs whose drug ID is new but whose **molecule is already in training** (duplicate entries under another ID).
   - There the model recognizes the molecule. The drug-rate baseline, keyed on drug ID, sees a new drug and falls back to the prior: combined ROC-AUC 0.58 vs 0.76 for the full model.
   - This reflects how drugs are identified, not generalization. Any unseen-drug claim should use molecule identity, and a drug-rate baseline keyed on molecule would be the fairer comparator.
3. **The advantage is not uniform across phases.**
   - Present for programs entering at phase 1 (+13 pp) and phase 4 (+14 pp, p = 0.03).
   - Absent at phase 2 (−3) and phase 3 (0; though MD's ROC-AUC advantage there is +0.06, p = 0.002).
   - No subgroup survives Holm correction.
   - The model's top picks are not simply "late-phase programs": the phase mix of its top 10% is close to the test set's.
4. **Phase 4 entry means an already-marketed drug** (D4). The phase 4 result says the model separates repurposing programs well; it is not a substitute for the dropped prior-approval strata.

## Readout for each manuscript claim (PROTOCOL §1.7)
| Claim | Verdict | Reason |
|---|---|---|
| The approach can score previously unseen drugs (Discussion, vs TxGNN) | **Qualify** | Unseen molecules are ranked well above random (top 10%: 44% vs 21.5%; ROC-AUC 0.71), but the advantage over historical rates has the same sign with a CI including 0, and discrimination is lower than for seen molecules (0.71 vs 0.78). |
| Advantage over historical rates (overall) | **Qualify** (consistent with E2) | Concentrated in seen molecules and in phase 1 and 4 entries; none of the 9 subgroups is Holm-significant. |
| Any seen/unseen analysis keyed on drug ID | **Qualify** | 122 test programs (83 drugs) have new IDs but known molecules; they inflate unseen-drug performance and handicap the drug-rate baseline. |

**Suggested text:** "Among test programs whose molecule did not appear in training (n = 270), the model's top-ranked 10% had an approval rate of 44% (cohort rate 21%; ROC-AUC 0.71), although the difference from historical approval rates was not statistically significant in this small subgroup."

## Limitations
- **Unseen-molecule subgroup is small:** 270 programs, 27 per subgroup top 10%.
- **Initial phase depends on registry phase fields as of 2026** (D9). 11% of programs have more than one trial.
- **The exploratory duplicate-molecule row was chosen after seeing the results.** It is reported as an explanation, not as a test.

## Files
- `run.py` writes `results/`:
  - `subgroups.csv`: n, drugs, approvals per subgroup;
  - `levels.csv`, `differences.csv`: with `holm_family` and `p_holm`;
  - `did.csv`;
  - `composition.csv`;
  - `program_strata.csv`: seen flags and initial phase per program.
- `plot.py` makes `figures/`.
- **Rerun:** `PYTHONDONTWRITEBYTECODE=1 uv run python validation/e4/run.py && … plot.py`. Takes about 15 seconds.
