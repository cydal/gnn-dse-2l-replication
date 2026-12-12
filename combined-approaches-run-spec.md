# Combined-Approaches Run Spec

*Before closing out Phase 1.5: stack the individually-insufficient-but-promising pieces together to see if they compound, rather than closing each thread out as a standalone negative result. See `phase1.5-findings-catalog.md` for what each piece individually showed.*

## What goes in, and why

| Piece | Individual result | Include? |
|---|---|---|
| HARP architecture (`gae_T=True, separate_T=True`) | Confirmed tied-to-worse vs. baseline on 3 seeds (findings catalog #4) | **Yes — base architecture.** Everything else layers on top of this, since it's already our best-understood decoupled architecture and the one Phase 2 is built around regardless of this run's outcome. |
| Decoupled-projection II-estimate injection | Single-seed win (Trans 0.789, Ind 1.640) did not survive 3-seed + trend check (2/3 seeds showed overfitting signature) | **Yes, as a component.** It failed as a standalone bid to beat baseline, but "clearly better than raw concatenation on every axis" per the settled findings — worth testing whether it contributes positively inside a larger stack even though it wasn't sufficient alone. |
| Other Track B structural features (typed dependency/alias edges, weighted critical-path) | Failed under raw concatenation (confirmed, all structural features); decoupled-projection specifically confirmed working only for II-estimate | **Check first, don't assume.** Before including these in the combined run, confirm whether they were ever retried via decoupled-projection specifically (the method that worked for II-estimate), or only ever tested via the raw-concatenation method that's already confirmed to fail for all structural features. If only raw-concatenation was tried, retrying via decoupled-projection is a prerequisite, not optional — including them via a method already known to fail would make the combined run's result uninterpretable. |
| Block-MoE | Not yet built (see `block-moe-implementation-spec.md`) | **Yes, once its own standalone result is in.** Sequence this run after block-MoE's standalone test, not before — if block-MoE doesn't help standalone, still worth including in the stack (combination effects can differ from standalone effects), but we need its own number first to interpret the stack's result correctly. |
| CodeT5 (text modality) | Confirmed competitive/tied (findings catalog #6) — but via a **separate pathway** (text), not a graph-side addition | **Open decision — default recommendation: exclude.** Combining this requires actual fusion, and we've directly established fusion is risky here: HLSyn's own naive code+graph concatenation was found weak, and ProgSG's fine-grained fusion mechanism is confirmed infeasible (missing line/col metadata, findings from the ProgSG investigation). Including CodeT5 in this combined run would mean either (a) naive concatenation, which is already known to underperform, muddying interpretation of the whole stack's result, or (b) a real fusion-architecture build, which is a separate, larger engineering effort that hasn't been scoped. **Recommend running the graph-side combination first without CodeT5, and treating text fusion as a separate, later decision** — flag if you want it included anyway as a known-weak baseline data point. |

## Architecture

Base: `HARPNet` (as specced in `block-moe-implementation-spec.md` §3, with `block_moe` enabled) + decoupled-projection injection of II-estimate (and any other Track B features confirmed compatible with decoupled-projection per the check above) into the node embeddings, using the same injection method already confirmed to work mechanically for II-estimate (route through its own small learned projection, add to node embedding post-projection, GPS/Graphormer-style — per the settled findings' description).

## Experiment design

- **Multi-seed from the start** (3 seeds), same standing rule as everything else in this project now.
- **Report against the same two reference points every other Phase 1.5 result is reported against**: baseline GNN-DSE-2L (0.786 / 1.743) and plain HARP gae_T+separate_T (1.1391 mean / 1.7764 mean, 3-seed). A result that beats *both* references, outside the ±0.22 noise floor, is the only outcome that counts as a real win — matching baseline or matching plain-HARP is not sufi cient given how many individual pieces already tied.
- **Report per-kernel breakdown**, especially fdtd-2d and gemm-ncubed specifically (consistent with every other result in this project since the root-cause finding) — a combined run that helps evenly across all kernels is a different (and arguably less interesting) result than one that specifically closes the fdtd-2d gap via block-MoE while leaving gemm-ncubed's known-different problem untouched.
- **Ablate if the combined result is positive**: if the stack beats both references, don't just report the stack number — report which piece(s) are actually load-bearing (e.g., block-MoE alone vs. block-MoE + II-estimate vs. full stack) before concluding the combination is what matters, rather than assuming every included piece contributed.

## Checkpointing / resume / infra

Same requirements as `block-moe-implementation-spec.md` §4 — reuse `checkpoint_utils.atomic_save()` and the unconditional auto-resume pattern already in `train.py`/`harp_train.py`/`codet5_baseline.py`, no new checkpoint logic. Register every SkyPilot job for this run in `skypilot/SPOT_INSTANCES.md` with its exact launch command at launch time, not after the fact.

## Sequencing relative to the rest of Phase 1.5/2 work

This run should start **after** block-MoE's own standalone result is in (so the combined result is interpretable against a known block-MoE-alone baseline), but can be prepared/scoped in parallel. It does not block Phase 2's pragma-pair mining work, which is independent.
