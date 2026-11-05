# TxGNN: local CPU inference (macOS arm64)

Runs the official [TxGNN](https://github.com/mims-harvard/TxGNN) pretrained checkpoint on CPU and exposes a
one-page UI: enter a drug and a disease, click **Predict**, get the TxGNN score and rank.
Inference only; nothing is trained or fine-tuned. This directory is self-contained and does not import
anything from the parent `drug-success-lite` repo.

## Setup (once)

```bash
cd txgnn
./setup.sh        # needs uv, git, curl, unzip; ~3 GB download; 20-40 min depending on Dataverse speed
```

`setup.sh` is idempotent. It creates `.venv` (Python 3.8), installs `requirements.txt`, clones TxGNN into
`vendor/TxGNN` pinned to commit `0e0203c`, downloads the checkpoint, downloads the knowledge graph, and builds
the cached graph (`data/full_graph_1`).

## Launch

```bash
cd txgnn && .venv/bin/python app.py      # then open http://127.0.0.1:8765
```

Startup takes about 30 s (graph load + disease-similarity precompute). Command-line equivalent:

```bash
.venv/bin/python txgnn_infer.py --drug Metformin --disease "type 2 diabetes mellitus"
```

## What the numbers mean

* **Score**: the raw indication-relation output of the fine-tuned model (unbounded logit; the sigmoid is shown
  beside it). It is a **model score, not a probability of approval or clinical efficacy.** Raw scores are what
  the repo's own evaluation ranks on; the sigmoid saturates near 1.0 for top candidates.
* **Rank**: position of the drug among all 7,957 drug nodes scored against that disease (1 = highest).
* If the pair is already an indication edge in the knowledge graph, the UI says so. The model was fit on
  those edges, so such pairs are not novel predictions.

## Input mapping

Inputs map to graph nodes only by **exact node ID or exact (case-insensitive) node name**. Drugs use DrugBank
ids (`DB00331`); diseases use TxGNN's disease ids (`5148.0`) or names (`type 2 diabetes mellitus`).
Unmatched input is reported as *not found* with up to 5 closest names as suggestions (never auto-substituted);
names shared by several nodes are reported as *ambiguous*. The node index to ID mapping is checked against the
`name_mapping.pkl` shipped with the checkpoint on every startup (`node_mapping_check: ok`).

## DGL on Apple Silicon (the requested check)

TxGNN specifies **DGL 0.5.2**. It cannot be installed natively on macOS ARM:

```
$ uv pip install dgl==0.5.2     # arm64 CPython 3.8
No solution found ... dgl==0.5.2 has no wheels with a matching platform tag
Wheels are available for dgl (v0.5.2) on: manylinux1_x86_64, macosx_10_9_x86_64, win_amd64
```

The first release with macOS arm64 wheels is DGL 0.9.0, so this setup uses **DGL 0.9.1 + torch 1.12.1**
(the newest torch era TxGNN's code was written for). **No TxGNN source changes were needed**: the unmodified
official code loads the checkpoint and runs on CPU under DGL 0.9.1 (`device='cpu'`; the repo already uses
`map_location='cpu'`). `pandas==1.5.3` is pinned because TxGNN uses `DataFrame.append`, removed in pandas 2.

Not done: running DGL 0.5.2 under Rosetta to compare outputs side by side.

## Checkpoint and graph choices

* Checkpoint: the "TxGNN Explorer" bundle linked from the TxGNN README (Google Drive
  `1fxTFkjo2jvmz9k6vesDbCeucQjGRojLj`). Only `model.pt`, `config.pkl`, `name_mapping.pkl` are kept.
  Its config is 512-d (not the 100-d from the README's training example), so it was **not** produced by the
  README's example. It pairs with the `full_graph` split (all drug-disease edges, no held-out diseases), which is
  what the Explorer used; the graph is built with `prepare_split(split='full_graph', seed=1)`.
* Data: `kg.csv`, `node.csv`, `edges.csv` from Harvard Dataverse. `setup.sh` downloads them with `curl` to
  `*.part` files and renames on completion, because TxGNN's own downloader treats a truncated file as valid.

## Limitations

* The input node embeddings and the model's random initialisation are not stored in `model.pt`; TxGNN
  regenerates them from `torch.manual_seed(0)` at import. This setup was checked against the authors' own
  saved embeddings (see "Fidelity check").
* Public issues on the TxGNN repo (#25, #29) report the released checkpoints scoring well below the paper's
  metrics. Treat scores as exploratory.
* The checkpoint was trained on a 2023-era knowledge graph; newer drugs and diseases are absent.

## Fidelity check

The checkpoint bundle also contains the authors' saved output embeddings (`node_emb.pkl`). Recomputing all node
embeddings with this CPU/DGL 0.9.1 setup and comparing: drug (7,957), disease (17,080) and gene/protein (27,610)
nodes agree to float precision (max abs diff 1.4e-5, mean 1.6e-7). So the regenerated random input embeddings
match the ones the model was trained with, and the DGL 0.5.2 -> 0.9.1 swap does not change the embeddings.
This verifies the embedding stage; it does not independently verify the final drug-disease score head, and a
side-by-side run on DGL 0.5.2 under Rosetta was not done.

## Files

| File | Purpose |
|---|---|
| `setup.sh`, `requirements.txt` | repeatable environment/data setup |
| `txgnn_infer.py` | load model, map names to nodes, score and rank (also a CLI) |
| `app.py` | stdlib `http.server` UI on 127.0.0.1:8765 |
| `.venv/`, `vendor/`, `data/`, `model_ckpt/` | generated, git-ignored |
