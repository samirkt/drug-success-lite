You are a drug-development analyst. The attached CSV (llm_input.csv) lists drug-indication programs
that are still in clinical development, so their outcome is not yet known. For every row, estimate
the probability (0 to 1) that the drug is eventually approved by the FDA for that indication.

Use your own knowledge of the drug, the disease and the development landscape. Do not assume any
model scores exist. Do not look up current trial results; use what you know.

Output: write a downloadable CSV file named predictions.csv with exactly one row per input row and
the header
candidate_id,prob,rationale
Copy candidate_id exactly as given. Keep each rationale under 15 words. Include ALL rows; do not
stop early or sample. If you cannot create a file, reply with the CSV in blocks of 200 rows and wait
for me to say "continue" between blocks. When you finish, state how many rows you wrote.
