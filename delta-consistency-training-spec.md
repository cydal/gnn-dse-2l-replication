# Delta-consistency training objective — scoping spec (not yet implemented)

## Motivation

Finding #9 (`phase1.5-findings-catalog.md`), corrected 2026-12-14: none of
the 8 evaluated checkpoints (baseline x2 seeds, HARP x3, block-MoE x3) beat
a trivial context-free constant-sign baseline (0.678) on Ind-kernel
intervention-direction sign-match. Architecture search has now failed
twice to move this number (HARP, then block-MoE both make it worse and
less stable). Every one of those checkpoints was trained with a pure
absolute-accuracy objective (MSE on perf/util); intervention-direction
correctness was never part of the loss. This spec proposes directly
training for it instead of hoping it falls out incidentally.

## Core idea

Add a pairwise consistency term to the existing regression loss: for a
batch of known same-kernel, single-pragma-edit pairs (from, to, true sign),
penalize the model when `sign(pred(to) - pred(from)) != sign(true_delta)`.
Candidate loss (margin-based, differentiable):

```
delta_loss = relu(margin - true_sign * (pred_to - pred_from))
```

where `true_sign = +1 if true_delta >= 0 else -1`. This is a standard
pairwise ranking/margin loss (RankNet-/triplet-loss family), not a novel
loss form — the novelty is applying it to HLS QoR surrogate training
specifically, and testing whether it transfers direction-correctness to
*unseen kernel structure*, which absolute-accuracy training has now been
shown (twice, across 8 runs) not to do.

## Minimal experiment design

1. **Reuse `mine_pragma_pairs.py`'s output restricted to Trans-only kernels**
   (never show Ind pairs during training — Ind must stay a true
   generalization test, same discipline as everything else in this
   project).
2. Add a `--delta_loss_weight` flag to `train.py` (plain baseline first,
   not HARP — the baseline already wins on this metric, so it's the right
   architecture to test the objective on before combining with anything
   architectural). Each training step: sample a batch of real records AND
   a batch of mined Trans-kernel pairs; total loss = existing MSE loss +
   `delta_loss_weight * delta_loss`.
3. Multi-seed (>=3, per the project's standing rule) training with the new
   objective, same split/eval protocol as every other run.
4. Evaluate with the existing `eval_delta_accuracy.py` (no changes needed)
   on Ind pairs. **Success criterion, stated in advance**: Ind sign-match
   beats the 0.678 trivial-baseline floor, not just 0.5 chance — anything
   short of that is not a result worth publishing as "beats the field" (it
   would just repeat the pattern every architecture-only change has shown).
5. Also report whether absolute Ind RMSE regresses (plausible tradeoff —
   optimizing for direction could cost calibration) — report both numbers
   regardless of which way it goes.

## What this is NOT

- Not a return to the shelved architecture-combination direction
  (HARP+II-estimate, block-MoE+struct). This changes the *loss*, not the
  model. Can be layered onto an architecture change later if useful, but
  should be tested in isolation on the baseline first — confounding two
  untested changes at once would make a negative result uninterpretable.
- Not guaranteed to work. If it doesn't beat the trivial baseline either,
  that is still a clean, citable, and genuinely surprising negative result
  (explicit training signal for the exact capability still doesn't
  generalize to unseen structure) — worth reporting either way.

## Prerequisites before launching

- `--dump_raw`-enabled magnitude-stratified analysis (in progress as of
  2026-12-14) should finish first — if sign-match turns out to be flat
  across magnitude (i.e. this whole signal is noise-dominated near
  true_delta=0), the margin-loss formulation above may need a
  magnitude-weighted or magnitude-thresholded variant instead of treating
  all pairs equally. Check this before writing the training code, not
  after.
