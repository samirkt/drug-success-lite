# Do four forecasters pick the same ongoing programs?

## What was compared

- 1,696 ongoing drug-disease programs (843 distinct drugs): outcome not yet known, a known molecular structure and at least one ICD-10 disease code, earliest trial started after 2019 (the rule that defines our test set), and at least one trial currently recruiting or active. Programs whose drug already has a current US (FDA) label for the program's disease were excluded (73 programs; excluded_approved.csv), so the remaining programs are still ongoing as far as we can tell.
- Four forecasters scored every program: Drug-Disease Model (an XGBoost model of the molecule and the disease, giving a calibrated approval probability), ChemAP (a published model that looks only at the molecule, used as released), and two LLMs (Opus 5.5 and Sol 5.6) given only the drug name and the disease. A third LLM (Gemini) was also run and was excluded from this analysis.
- Each forecaster's scores were turned into a ranking, with tied scores sharing an average rank. We did not choose a cutoff for 'success'. Instead, for each pair we count the programs on both of their top-100 lists (100 is about 6% of the programs, a follow-up budget), and compare with what two random lists would share. Where a list must be cut inside a tie, ties are broken at random (results averaged over 200 repeats).
- This is descriptive. These programs have no outcome yet, so it says nothing about who is right.

## Result 1: overlap of top-100 lists

Two random lists of 100 would share about 5.9 programs (90% of random pairs fall between 2 and 10).

| pair | programs on both lists | times chance | compared with random lists |
|---|---|---|---|
| Drug-Disease Model vs Opus 5.5 | 12.0 | 2.0x | above |
| Drug-Disease Model vs Sol 5.6 | 7.2 | 1.2x | within |
| Drug-Disease Model vs ChemAP | 1.0 | 0.2x | below |
| Sol 5.6 vs ChemAP | 7.3 | 1.2x | within |
| Opus 5.5 vs Sol 5.6 | 1.9 | 0.3x | below |
| Opus 5.5 vs ChemAP | 1.0 | 0.2x | below |

The same comparison at other list sizes (programs on both lists, and times chance):

| pair | top 50 | top 100 | top 200 |
|---|---|---|---|
| Drug-Disease Model vs Opus 5.5 | 4.3 (2.9x) | 12.0 (2.0x) | 41.5 (1.8x) |
| Drug-Disease Model vs Sol 5.6 | 4.0 (2.7x) | 7.2 (1.2x) | 25.6 (1.1x) |
| Drug-Disease Model vs ChemAP | 0.0 (0.0x) | 1.0 (0.2x) | 12.0 (0.5x) |
| Opus 5.5 vs Sol 5.6 | 0.0 (0.0x) | 1.9 (0.3x) | 27.0 (1.1x) |
| Opus 5.5 vs ChemAP | 1.0 (0.7x) | 1.0 (0.2x) | 5.0 (0.2x) |
| Sol 5.6 vs ChemAP | 0.9 (0.6x) | 7.3 (1.2x) | 23.7 (1.0x) |

## Result 2: programs the Drug-Disease Model and both LLMs rank highly

- In the top 100 of the Drug-Disease Model, Opus 5.5 and Sol 5.6: **0** programs (three random lists would share about 0.3; 95% of random draws give 1 or fewer).
- In the top 200 of all three: **5** programs (random: about 2.8; 95th percentile 6).
- Requiring a fourth forecaster, ChemAP, to agree as well leaves no more than chance: 0 programs where the Drug-Disease Model and at least two of the other three share a top-100 place (random: about 1.0), and 6 at top 200 (random: about 7.7).
- These programs, with trial (NCT) IDs, are in picks.csv.

## Result 3: programs only the Drug-Disease Model ranks highly

**65** of the Drug-Disease Model's top 100 programs are not in the top 200 of Opus 5.5, Sol 5.6 or ChemAP (picks.csv, with the LLMs' stated reasons).

## What this does and does not show

- At top 100, the Drug-Disease Model's list shares 12.0 (2.0x) programs with Opus 5.5's (more than random lists) and 7.2 (1.2x) with Sol 5.6's (within the random range); with ChemAP's it shares 1.0 (0.2x) (less than random lists). Opus 5.5 and Sol 5.6 share 1.9 (0.3x) with each other (less than random lists). (The numbers in brackets are programs on both lists and times what random lists would share.)
- At top 200: ours with Opus 5.5 41.5 (1.8x), ours with Sol 5.6 25.6 (1.1x), ours with ChemAP 12.0 (0.5x).
- The listed programs are worth a closer look, not predictions that a drug will be approved. Agreement does not make a program more likely to succeed; none of these forecasters was validated on these programs.
- The exclusion of already-approved programs compared each drug's FDA label text (openFDA, checked 2 October 2026) with the program's disease, then read the candidate matches by hand. It is approximate: drugs whose names did not match a label (for example misspellings or trial-arm names) may have been missed, so a few already-approved programs may remain.
- Programs that share a drug are not independent, so the random ranges are approximate.
- The LLM outputs are single chat runs with coarse, often tied scores, and will differ between runs and model versions.
