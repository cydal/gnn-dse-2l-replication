# Block-MoE Implementation Spec

*Minimal, targeted adoption of HierarchicalMoE's "block granularity" mechanism (arXiv:2410.19225) onto our existing HARP implementation — not a full replication of their 3-expert hierarchical architecture. See `phase1.5-findings-catalog.md` #3 for why this is targeted at fdtd-2d specifically, and the HMoE source investigation (2026-12-12) for the mechanism this is based on.*

## 1. What this is testing

**Hypothesis**: fdtd-2d's difficulty is structural (the only kernel with a genuinely non-parallelizable, loop-carried-recurrent outer dimension — see findings catalog #3), and HMoE's own published results show block-granularity routing fixes exactly this kind of difficulty on a related kernel (`fdtd-2d-large`, HARP 1.03x → HMoE 3.85x) while leaving gemm-family kernels untouched (consistent with gemm's difficulty being label-surface-driven, not structural). If that's right, adding a block-level MoE mechanism to our HARP implementation should measurably help fdtd-2d specifically, without needing to help gemm-ncubed.

**This is not** an attempt to replicate HMoE's reported aggregate numbers, and **not** the full 3-expert hierarchical architecture (3 complete parallel models + meta-gate + 2-stage training schedule) — that's a 3x compute/engineering lift the HMoE source investigation flagged as unnecessary for testing this specific hypothesis. This is the single-granularity "block MoE" piece only.

## 2. Mechanism (from the HMoE source investigation, confirmed against `model.py`)

A small sparse mixture-of-experts layer:
- `num_experts` (4, matching HMoE's default) deep copies of a single `nn.Linear(hidden, hidden)` layer.
- A learned gate: `nn.Linear(hidden, num_experts)`, producing per-node logits.
- Noisy top-k selection (k=4=all for the simplest "soft, always-combine-everything" variant — this is what HMoE calls the "weighted" variant, as opposed to "top" which hard-picks k=1).
- Output = softmax-weighted sum of all 4 experts' outputs for that node.
- A load-balancing auxiliary loss (`cv_squared` — squared coefficient of variation of expert usage counts across the batch), added to the training loss to discourage the gate collapsing onto one expert.

## 3. Where this plugs into our HARP implementation — confirmed against our actual `harp_model.py`/`harp_dataset.py`, not assumed

**Important correction to the naive mapping**: our `separate_T` pooling stream (`glob_T`) already exists, but it pools over **pragma nodes** (`data.pragma_mask`, `X_pragmanids`, type==3) — it is *not* a pseudo-block-node pooling stream, despite both sounding like "the T/block stream." HMoE's "block" granularity specifically needs the **pseudo-block node mask** (`X_pseudonids` in their code), which is a *different* node set from our `pragma_mask`.

Our dataset (`harp_dataset.py`) already computes the full pseudo-block node set via `compute_pseudo_block_nodes(G)` (used today only to build `scope_mask`, which further filters to pseudo-block nodes adjacent to a pragma, for NPT's pragma-injection step — a *subset*, not the full set). **We do not currently expose a mask for the full pseudo-block node set.** This needs to be added before the block-MoE wrapper can be applied — it's a small addition (one more boolean array alongside `context_mask`/`pragma_mask`), not a new graph-construction step.

Concrete plan:

1. **`harp_dataset.py`**: add `block_mask` (float tensor, 1.0 for every node in `compute_pseudo_block_nodes(G)`, unfiltered — no pragma-adjacency requirement), built the same way `context_mask`/`pragma_mask` already are (around `harp_dataset.py` lines 85-115). Attach to `Data` alongside the existing masks.
2. **`harp_model.py`, new module**: a small `BlockMoE` class — 4x `nn.Linear(hidden, hidden)` experts, gate `nn.Linear(hidden, 4)`, forward returns `(transformed_h, balance_loss)`.
3. **`harp_model.py`, `HARPNet.__init__`**: add `self.block_moe = BlockMoE(hidden)` and a third pooling stream `self.glob_block = GlobalAttentionWithMask(gate_nn_block)` (same pattern as `glob_P`/`glob_T`). `combined_dim` grows by `hidden` when block-MoE is enabled.
4. **`HARPNet.forward`**: after the JKN step produces `h` (per-node hidden states, same `h` that currently feeds `glob_P`/`glob_T`), apply the MoE transform *only* at the pseudo-block node positions: `h_block = h.clone(); h_block[block_mask_bool] = self.block_moe(h[block_mask_bool])[0]`, store the balance loss (`self.last_moe_balance_loss`), then `out_block = self.glob_block(h_block, batch, mask=block_mask)`, concatenated into `g` alongside `out_P`/`out_T`.
5. **`harp_train.py` training loop**: add `self.last_moe_balance_loss` to the total loss, same pattern as how `gae_T`'s auxiliary loss is already added (`loss = loss + torch.abs(model.last_gae_loss)`). Add a `--block_moe` flag (default off, so this is opt-in and doesn't change the already-confirmed baseline HARP behavior) and a `--block_moe_balance_weight` (start at a small value, e.g. 0.01 — this is an auxiliary regularizer, not the main objective).

## 4. Checkpointing / resume — non-negotiable, bake in from the start

Per the 2026-12-10 standing rule: this is a new training configuration, but it runs through the *same* `harp_train.py` training loop and checkpoint path already fixed (`checkpoint_utils.atomic_save()`, unconditional resume-if-valid-else-fresh, no flag). **No new checkpoint logic should be written for this** — the existing mechanism in `harp_train.py` already covers it as long as this is implemented as new model config/forward-pass logic, not a separate training script. If a separate script is used instead, it must import and reuse `checkpoint_utils.atomic_save` and the same unconditional-resume pattern (see `train.py`/`codet5_baseline.py`/`harp_train.py` for the exact pattern) — do not write a third bespoke checkpoint scheme.

Every SkyPilot YAML for this run must be registered in `skypilot/SPOT_INSTANCES.md` with its exact launch command before (or immediately after) first launch.

## 5. Experiment design

- **Multi-seed from the start** (3 seeds minimum, per the standing rule established after HARP's first single-seed near-miss) — do not report a single-seed number as a finding.
- **Report per-kernel after-adaptation RMSE**, not just the macro average — the whole point is to check whether fdtd-2d specifically improves without needing gemm-ncubed to improve. A macro-average-only comparison would hide exactly the signal this experiment is designed to detect.
- **Primary comparison**: fdtd-2d's after-adaptation RMSE, block-MoE-enabled vs. the already-confirmed HARP baseline (seed789's per-kernel number: fdtd-2d = 3.29). A meaningful, multi-seed-confirmed improvement here (outside the established noise floor) is the success condition.
- **Secondary check**: gemm-ncubed's after-adaptation RMSE should *not* be expected to improve (baseline ~2.87-2.97 range across seeds) — if it does improve by a similar margin to fdtd-2d, that would actually undermine the two-different-causes hypothesis from findings catalog #3, which is itself worth knowing.
- **Tertiary check**: does this hurt Trans/other-kernel accuracy the way `gae_T` did? Report full Trans + all per-kernel numbers, not just the two kernels of interest.

## 6. What "done" looks like

A results JSON (same format as the existing HARP results files) per seed, plus a short summary comparing: baseline HARP (no block-MoE) vs. HARP+block-MoE, on Trans, after-adapt Ind macro, and the fdtd-2d/gemm-ncubed per-kernel breakdown specifically, across 3 seeds with spread reported. Log the finding in `phase1.5-findings-catalog.md` once in, regardless of outcome (positive or negative is equally reportable, per the earlier discussion).
