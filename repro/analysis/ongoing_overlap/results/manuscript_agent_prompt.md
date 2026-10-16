Please write supplementary text for my manuscript using ONLY the three attached files (results_summary.md, overlap_figure.png, picks.csv). Do not invent numbers, and tell me if something I ask for is not supported by them.

Context: our paper presents a model that forecasts whether a drug will be approved for a disease, using only the drug's molecular structure and the disease. This supplement applies it to the ongoing drug-disease programs with no outcome yet and asks one question: do independent forecasters pick the same programs? It is a descriptive comparison, not an accuracy evaluation.

The four forecasters: the Drug-Disease Model (an XGBoost model of the molecule and the disease, giving a calibrated approval probability); ChemAP (a published molecule-only model, used as released); Opus 5.5 [CONFIRM VENDOR, PRODUCT OR API, EXACT VERSION, DATE RUN]; Sol 5.6 [CONFIRM VENDOR, PRODUCT OR API, EXACT VERSION, DATE RUN]. The LLMs saw only the drug name and disease, in a single chat session [CONFIRM OR DELETE: web search and memory off]. [A third LLM, Gemini [VERSION], was also run and excluded: REASON.] We used no success cutoff; for each pair we count programs on both top-100 lists and compare with what random lists would share.

Write:
1. A Methods paragraph (about 120 words).
2. A Results paragraph (about 120 words) and a caption for overlap_figure.png.
3. Two or three sentences for the main text pointing to the supplement.
4. A caption for picks.csv as a supplementary table (groups: "shared" = ranked highly by our model and both LLMs; "distinctive" = only Drug-Disease Model).

Write for an educated reader who is not a statistician: plain words, no jargon (kappa, Spearman, AUC), and explain "times chance" in one clause.

Do not: say any forecaster is more accurate or that agreement makes approval more likely; call the overlap strong or describe it as agreement (report exactly which overlaps results_summary.md says are above, within or below the random range); call the listed programs predictions (say "programs worth a closer look"). Do say that programs whose drug already has a US label for the disease were excluded, and that this check is approximate (see results_summary.md). Do say that ChemAP overlaps with Drug-Disease Model well below chance, and that LLM results are single runs that may vary.
