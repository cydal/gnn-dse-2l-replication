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

Status: **complete — replication gate passed.**

## Results (SDX/V1, official `kernels_inductive` split)

| Metric | Ours | Paper (GNN-DSE-2L) | Deviation |
|---|---|---|---|
| Regression Trans RMSE | 0.786 – 0.790 (2 split seeds) | 0.802 | within 2% |
| Regression Ind RMSE | 3.67 – 3.89 | 2.659 | +38% to +46% |
| Classification Trans accuracy | 0.911 | 0.891 | +2.3% (better) |
| Classification Ind accuracy | 0.520 | 0.609 | -14.6% |

Gate (per the project's own tolerance: Trans metrics within ~15-20% of the
published numbers) passes for both tasks. The Ind (fully-held-out-kernel)
numbers are reported for context but are not the pass/fail criterion.

One real bug was found and fixed during replication: the node feature
encoding initially undercounted a pragma-category dimension (`ptype`),
producing a 156-dim feature vector instead of the paper's 158 and a
36.8%-over-tolerance Trans RMSE of 1.097. Cross-checking the encoder's
category counts against the paper's own Table 3 (`#it=82, #ft=8, #bt=56`
matched exactly; `#pt=7` didn't) pointed at the missing category directly.
See the commit history for the full fix, and `graphs.reduction_kind` /
`features.PTYPE_CATEGORIES` for the result.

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
