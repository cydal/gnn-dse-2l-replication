# GNN-DSE-2L replication on HLSyn

A from-scratch reimplementation of **GNN-DSE-2L** (Sohrabizadeh, Bai, Sun,
Cong — DAC 2022 / NeurIPS 2023 Datasets & Benchmarks track), replicating
the paper's SDX (V1) results on the [HLSyn benchmark](https://github.com/UCLA-DM/HLSyn)
for predicting HLS design quality (latency + resource utilization) from
pragma-augmented program graphs.

This is Phase 1 of a larger research project on intervention correctness
and structural generalization in GNN-based HLS design-space exploration.
The goal of this phase was narrow: replicate the published baseline
closely enough to trust the pipeline before building on it.

Status: **in progress.**

## Repository layout

- `code/gnn_dse/` — the implementation:
  - `graphs.py` — loads HLSyn's pragma-augmented ProGraML graphs (`.gexf`)
    and locates pragma nodes.
  - `features.py` — node/edge feature encoding.
  - `dataset.py` — design-point filtering, target normalization, and the
    official `kernels_inductive` train/val/Trans-test/Ind-test split.
  - `model.py` — the GNN-DSE-2L architecture (2-layer TransformerConv +
    JumpingKnowledge + attention pooling + per-target MLPs).
  - `train.py` — training/evaluation/checkpointing.

## Data

Not included in this repo. Download `data/HLSyn_data.tar.gz` from
[UCLA-DM/HLSyn](https://github.com/UCLA-DM/HLSyn) and extract it under
`data/` at the repo root (`data/data/designs/v18`, `data/data/graphs`).

## Running

```
pip install -r code/requirements.txt
cd code/gnn_dse
python train.py --task regression --epochs 1000 --batch_size 64 --patience 80
python train.py --task classification --epochs 200 --batch_size 64 --patience 30
```
