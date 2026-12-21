# Spot Instance Registry

*Living document — update this every time a SkyPilot cluster/job is launched, not after the fact. Goal: you should be able to resume or inspect any job from this file alone, via the `.orchestration-venv/bin/sky` CLI, without needing an assistant session.*

## How to use this file

- Before launching anything new, add a row below with the cluster name, YAML path, and exact launch command.
- All commands assume `cd phase1 && source .orchestration-venv/bin/activate` first.
- **Resuming is automatic as of commit `08faad2`** (train.py/codet5_baseline.py/harp_train.py) — just re-run the same launch command. No `--resume` flag, no manual checkpoint surgery. If a checkpoint exists at the expected S3/local path and loads cleanly, it resumes; if not, it starts fresh. This applies to any job using those three training scripts.
- If `sky launch` fails on spot capacity (common for `g4dn.xlarge` — seen repeatedly across many regions in early Dec 2026), just retry the same command. If the cluster is already `UP` but the job died/was preempted, prefer `sky exec <cluster> <yaml>` over a raw SSH command — it runs the YAML's full `run:` block (including the periodic S3 sync loop), not just the bare training command.
- **Standing rule for every job launched from here on**: checkpoints must use `checkpoint_utils.atomic_save()` (not raw `torch.save`), and the training script's resume logic must be unconditional (no flag) with a try/except fallback to a fresh start on load failure. If you're asked to add a new training script, this is non-negotiable — see `train.py`/`harp_train.py`/`codet5_baseline.py` for the pattern.

## Useful commands (reference)

```bash
cd /Users/sijpapi/codebase/Research/beyond-temporal-wm/phase1
source .orchestration-venv/bin/activate

sky status <cluster>              # is it up, which region/zone
sky queue <cluster>                # job status, duration, which git commit it's running
sky logs <cluster> <job_id> --no-follow   # full job log
sky launch -c <cluster> skypilot/<file>.yaml -y -d   # launch/relaunch (auto-resumes if checkpoint exists)
sky exec <cluster> skypilot/<file>.yaml    # run the YAML's run: block on an already-UP cluster
sky down -y <cluster>              # tear down (only do this deliberately -- loses the instance, not S3 state)
ssh <cluster>                      # direct shell, e.g. to check `ps aux`, tail logs by hand
```

S3 bucket: `s3://chip-design-phase1-699027953666/` — `cache/` (checkpoints + dataset caches), `notes/` (results JSONs, logs), `data/` (HLSyn/HARP processed data).

---

## Active / registered jobs

### harp-seed789-resume

- **YAML**: `skypilot/harp_seed789_resume.yaml`
- **Launch/resume command**: `sky launch -c harp-seed789-resume skypilot/harp_seed789_resume.yaml -y -d`
- **Purpose**: HARP (gae_T + separate_T, hidden=256) seed789, the 3rd seed of the multi-seed HARP confirmation.
- **Status as of 2026-12-12**: **SUCCEEDED** (job 1, epoch 456, early-stopped). Results at `s3://.../notes/results_harp_seed789_gaeT_hidden256.json`. Final checkpoint at `s3://.../cache/ckpt_harp_seed789_harp_gaeT_hidden256.pt`.
- **History**: preempted twice during training (2026-12-09 corruption incident, 2026-12-10 lost-progress incident — see commit messages `1fb5cd5`, `c94cce2`, `08faad2` for root causes and fixes). Both root causes are now fixed at the source (atomic checkpointing, unconditional auto-resume) — any future relaunch of this exact command is safe to retry blind.
- **Cluster currently**: torn down (confirmed gone as of 2026-12-12, `sky down` returned "Cluster(s) not found" — already terminated, likely auto-cleanup after job success). All results already pulled to S3, nothing lost.

---

### block-moe-smoke

- **YAML**: `skypilot/block_moe_smoke_test.yaml`
- **Launch command**: `sky launch -c block-moe-smoke skypilot/block_moe_smoke_test.yaml -y -d`
- **Purpose**: cheap (20-epoch, single-seed) smoke test of the block-MoE implementation (commit `7792c37`) before committing to a full multi-seed run. Not runtime-tested locally (no torch in the local env) — this is the first real execution of the new code path. No periodic S3 sync loop included deliberately (short run, low preemption-window risk, throwaway if it fails).
- **Status as of 2026-12-12**: SUCCEEDED (job 1, 20 epochs, no crashes, sane training curve). Confirmed the new code path works end-to-end before committing to the full run below. Numbers not meaningful (too few epochs) -- don't cite this run's Trans/Ind values as results.

### block-moe-seed123 / block-moe-seed456 / block-moe-seed789

- **YAMLs**: `skypilot/block_moe_seed123.yaml`, `block_moe_seed456.yaml`, `block_moe_seed789.yaml` (identical except seed/checkpoint-name substitution)
- **Launch commands**:
  - `sky launch -c block-moe-seed123 skypilot/block_moe_seed123.yaml -y -d`
  - `sky launch -c block-moe-seed456 skypilot/block_moe_seed456.yaml -y -d`
  - `sky launch -c block-moe-seed789 skypilot/block_moe_seed789.yaml -y -d`
- **Purpose**: the real block-MoE experiment per `block-moe-implementation-spec.md` §5 — 3 seeds, full 1000-epoch budget, `--eval_adaptation`, periodic S3 sync included (unlike the smoke test — these are long runs). Primary question: does fdtd-2d's after-adaptation RMSE improve beyond the noise floor vs. plain HARP (seed789's per-kernel number: 3.29), without gemm-ncubed improving by a similar margin.
- **Status as of 2026-12-13**: seed789 **already completed successfully** before a later recheck mistakenly saw its torn-down cluster as "preempted" and relaunched it as a duplicate -- caught and torn down once results were confirmed already on S3 (don't restart seed789 again; results are at `notes/results_block_moe_seed789_hidden256.json`, epoch 225). **Lesson: check for existing results on S3 before assuming "cluster not found" means preempted** -- SkyPilot appears to auto-clean-up clusters after job success, same as it did for the original harp-seed789-resume job. seed123/seed456 status not yet re-verified against this same check.
- **seed789 result (single seed, not yet confirmatory per standing rule)**: after-adapt Ind macro 1.768 (vs. plain HARP's 1.800, baseline's 1.743 -- still a tie, inside noise floor). Per-kernel: fdtd-2d ~3.40 (vs. plain HARP's 3.29 -- unchanged/slightly worse, contrary to hypothesis), gemm-ncubed ~2.52 (vs. plain HARP's 2.87 -- improved, also contrary to hypothesis direction). Wait for seeds 123/456 before drawing any conclusion.
- **Checkpoint names on S3**: `cache/ckpt_harp_seed{123,456,789}_block_moe_hidden256.pt`. Results: `notes/results_block_moe_seed{123,456,789}_hidden256.json`.

### delta-accuracy-smoke

- **YAML**: `skypilot/delta_accuracy_smoke_test.yaml`
- **Launch command**: `sky launch -c delta-accuracy-smoke skypilot/delta_accuracy_smoke_test.yaml -y -d`
- **Purpose**: first runtime test of `eval_delta_accuracy.py` (commit `de52c5a`) — the actual Phase 2 delta-accuracy evaluation, against the existing baseline checkpoint (`cache/ckpt_regression_seed123.pt`) and the already-mined pairs (`notes/pragma_pairs_v18.json`). Not runtime-tested locally (no torch). A quick single pass, not a long-running job.
- **Status as of 2026-12-13**: launching.

### harp-ii-estimate-smoke

- **YAML**: `skypilot/harp_ii_estimate_smoke_test.yaml`
- **Launch command**: `sky launch -c harp-ii-estimate-smoke skypilot/harp_ii_estimate_smoke_test.yaml -y -d`
- **Purpose**: smoke test for the HARP+II-estimate decoupled-projection port (commit `91b51fd`) — prerequisite for the combined-approaches run. 20 epochs, single seed, not runtime-tested locally.
- **Status as of 2026-12-13**: launching.

### delta-accuracy-baseline-validated

- **YAML**: `skypilot/delta_accuracy_baseline_validated.yaml`
- **Launch command**: `sky launch -c delta-accuracy-baseline-validated skypilot/delta_accuracy_baseline_validated.yaml -y -d`
- **Purpose**: corrected delta-accuracy run against the CONFIRMED true Phase 1 baseline (`notes/best_model_regression_seed123.pt`), not the wrong checkpoint (`cache/ckpt_regression_seed123.pt`) used in the first pilot. Runs `--validate` first (cross-checks this script's feature construction against the trusted pipeline) before the real pairs evaluation — **check `notes/delta_accuracy_validate_seed123.log` for the VALIDATION line before trusting the eval output.**
- **Status as of 2026-12-13**: launching.

### Full delta-accuracy multi-seed, multi-architecture sweep (2026-12-13)

All share the same purpose: the actual paper-bound result — does intervention-direction accuracy hold up across seeds and architectures, especially on unseen (Ind) kernels. Each runs `--validate` before the real pairs evaluation.

| cluster | YAML | checkpoint | status |
|---|---|---|---|
| `delta-accuracy-baseline-validated` | `delta_accuracy_baseline_validated.yaml` | `notes/best_model_regression_seed123.pt` | validated OK (0.315613 exact match), pairs eval running |
| `delta-eval-baseline-seed456` | `delta_eval_baseline_seed456.yaml` | `notes/best_model_regression_seed456.pt` | launched |
| `delta-eval-harp-seed123` | `delta_eval_harp_seed123.yaml` | `cache/ckpt_harp_seed123_harp_gaeT_hidden256.pt` | relaunched with fix (commit `d996250`) |
| `delta-eval-harp-seed456` | `delta_eval_harp_seed456.yaml` | `cache/ckpt_harp_seed456_harp_gaeT_hidden256.pt` | relaunched with fix |
| `delta-eval-harp-seed789` | `delta_eval_harp_seed789.yaml` | `cache/ckpt_harp_seed789_harp_gaeT_hidden256.pt` | relaunched with fix |
| `delta-eval-blockmoe-seed123` | `delta_eval_blockmoe_seed123.yaml` | `cache/ckpt_harp_seed123_block_moe_hidden256.pt` | relaunched with fix |
| `delta-eval-blockmoe-seed456` | `delta_eval_blockmoe_seed456.yaml` | `cache/ckpt_harp_seed456_block_moe_hidden256.pt` | relaunched with fix |
| `delta-eval-blockmoe-seed789` | `delta_eval_blockmoe_seed789.yaml` | `cache/ckpt_harp_seed789_block_moe_hidden256.pt` | relaunched with fix |

**Root cause of the first-round failures (`harp-seed123`, `blockmoe-seed789`, both FAILED in ~12s with a tensor-size mismatch; the other 4 HARP-family jobs were torn down before diagnosis, presumably the same bug)**: `harp_train.py`'s periodic checkpoint save never included `"args": vars(args)` at all — unlike `train.py`/`codet5_baseline.py`, which both do. Every HARP checkpoint ever trained has no stored config to self-detect from, so `eval_delta_accuracy_harp.py`'s self-configuration silently defaulted to `hidden=64` (real value: 256) and `block_moe=False` (real value: True for the block-MoE checkpoints). Fixed two ways: `harp_train.py` now saves `args` going forward (closes this for any future HARP training), and `eval_delta_accuracy_harp.py` now accepts explicit `--hidden`/`--block_moe`/`--split_seed` overrides and refuses to guess if neither stored args nor an override exists — the 6 YAMLs above all pass the real config explicitly now, since every existing checkpoint predates the fix.

Launch command pattern: `sky launch -c <cluster> skypilot/<yaml> -y -d`. All are quick inference-only jobs (no training) — expect these to finish in minutes, not hours, unlike the training jobs above.

**Not yet covered by this sweep**: HARP+II-estimate (only a 20-epoch smoke-test checkpoint exists, `ckpt_harp_seed123_harp_ii_estimate_smoke.pt` — not a real trained model, don't evaluate delta-accuracy on it yet; would need a full multi-seed training run first, same as block-MoE got).

*(Add new entries below this line as new jobs are launched. Each entry should have: YAML path, launch command, purpose, and current status. **Before assuming a cluster-not-found means preempted, check whether its results file already exists on S3** — see the seed789 correction above. **Before trusting any checkpoint found by filename alone, confirm it with --validate or its own sidecar files** — see the seed123 checkpoint-identity correction above.)*

---

### Delta-accuracy sweep relaunch with `--dump_raw` (2026-12-14)

**Trivial-baseline control already run (no relaunch needed, pure stdlib, local)**: `code/gnn_dse/phase2/analyze_delta_results.py --trivial_baseline --pairs notes/pragma_pairs_v18.json` — result: a context-free constant-sign guess scores 0.595 (Trans) / 0.678 (Ind) from base-rate imbalance alone. Every evaluated model clears this on Trans but NOT on Ind (see finding #9 in `../phase1.5-findings-catalog.md`, corrected 2026-12-14). This is the real headline now, not the raw vs-0.5-chance numbers.

Same 8 clusters/YAMLs as the sweep above, relaunched with the same command (all idempotent) after adding `--dump_raw` to `eval_delta_accuracy.py`/`eval_delta_accuracy_harp.py` (writes per-pair raw results, not just aggregated summaries) and patching all 8 YAMLs to pass it and sync the raw file to S3. Needed for the magnitude-stratified sign-match analysis (does accuracy rise for large/consequential pragma edits vs. stay flat because it's dominated by near-zero-true-delta pairs) — `analyze_delta_results.py --magnitude_stratify --raw_results <files>` once downloaded.

| cluster | raw output (S3 `notes/`) |
|---|---|
| `delta-accuracy-baseline-validated` | `delta_accuracy_raw_baseline_seed123_CORRECTED.json` |
| `delta-eval-baseline-seed456` | `delta_accuracy_raw_baseline_seed456.json` |
| `delta-eval-harp-seed123` | `delta_accuracy_raw_harp_seed123.json` |
| `delta-eval-harp-seed456` | `delta_accuracy_raw_harp_seed456.json` |
| `delta-eval-harp-seed789` | `delta_accuracy_raw_harp_seed789.json` |
| `delta-eval-blockmoe-seed123` | `delta_accuracy_raw_blockmoe_seed123.json` |
| `delta-eval-blockmoe-seed456` | `delta_accuracy_raw_blockmoe_seed456.json` |
| `delta-eval-blockmoe-seed789` | `delta_accuracy_raw_blockmoe_seed789.json` |

Launch command pattern (unchanged): `sky launch -c <cluster> skypilot/<yaml>.yaml -y -d`. Quick inference-only jobs, minutes not hours.

**Status 2026-12-14: all 8 SUCCEEDED, raw files downloaded, magnitude-stratification run.** Result (pooled across all 8, quartiles by |true_delta|): Trans sign-match rises sharply with magnitude (0.51 → 0.91 top quartile) — real, strong, structure-dependent capability on seen kernels. Ind sign-match stays flat and low across all quartiles (0.53 → 0.66 top quartile), **never clearing the 0.678 trivial-baseline floor even for the largest/most consequential edits**. See finding #9 in `../phase1.5-findings-catalog.md` for the full writeup. All 8 clusters can be torn down now (`sky down -y <cluster>` for each) — nothing further needed from them.

---

### Few-shot-adapted delta-accuracy check (2026-12-14)

Closes a real protocol gap: the project's absolute-accuracy Ind numbers are reported AFTER a per-kernel few-shot adaptation step (finding #1), but every delta-accuracy number so far (finding #9) was strictly zero-shot (raw `best_state`, no adaptation). This reuses `eval_utils.fine_tune` (same 20-point/10-mini-epoch/5-repeat budget) to check whether a little real adaptation data from an unseen kernel also unlocks pragma-edit-direction prediction for it -- new `--adapt` mode on both eval scripts (`adapt_and_evaluate_delta_accuracy`), reusing all 8 already-trained checkpoints, no new training needed.

| cluster | YAML | checkpoint (already exists, no training) |
|---|---|---|
| `delta-adapt-baseline-seed123` | `delta_adapt_baseline_seed123.yaml` | `notes/best_model_regression_seed123.pt` |
| `delta-adapt-baseline-seed456` | `delta_adapt_baseline_seed456.yaml` | `notes/best_model_regression_seed456.pt` |
| `delta-adapt-harp-seed123` | `delta_adapt_harp_seed123.yaml` | `cache/ckpt_harp_seed123_harp_gaeT_hidden256.pt` |
| `delta-adapt-harp-seed456` | `delta_adapt_harp_seed456.yaml` | `cache/ckpt_harp_seed456_harp_gaeT_hidden256.pt` |
| `delta-adapt-harp-seed789` | `delta_adapt_harp_seed789.yaml` | `cache/ckpt_harp_seed789_harp_gaeT_hidden256.pt` |
| `delta-adapt-blockmoe-seed123` | `delta_adapt_blockmoe_seed123.yaml` | `cache/ckpt_harp_seed123_block_moe_hidden256.pt` |
| `delta-adapt-blockmoe-seed456` | `delta_adapt_blockmoe_seed456.yaml` | `cache/ckpt_harp_seed456_block_moe_hidden256.pt` |
| `delta-adapt-blockmoe-seed789` | `delta_adapt_blockmoe_seed789.yaml` | `cache/ckpt_harp_seed789_block_moe_hidden256.pt` |

Launch: `sky launch -c <cluster> skypilot/<yaml> -y -d`. Quick, inference+light-fine-tuning only (no full training) -- expect minutes, like the raw-dump sweep. Output: `notes/delta_accuracy_adapt_<name>.json` (per-kernel before/after-adaptation sign-match on the fixed 30% holdout) + matching `.log`.

**Status 2026-12-14: all 8 SUCCEEDED, all torn down.** Result: mean before-adaptation (zero-shot) sign-match 0.577, mean after-adaptation 0.557 -- few-shot adaptation does NOT close the Ind generalization gap (no consistent direction across runs, slightly negative on average). Rules out "it's just a zero-shot-protocol artifact" as an explanation for finding #9's Ind generalization failure. Full per-run table in finding #9, `../phase1.5-findings-catalog.md`.

### Delta-consistency training objective, baseline-only first stage (2026-12-14)

`delta-consistency-training-spec.md`'s core experiment: `train.py --delta_loss_weight 1.0 --delta_margin 0.1 --delta_batch_size 32 --run_tag delta_consistency` adds a pairwise margin loss over mined Trans-kernel, train-split-only pragma pairs (see `code/gnn_dse/phase2/delta_pairs_utils.py`) to the plain baseline's regression loss. **Isolated to the baseline architecture only** (train.py raises if combined with any other feature/architecture flag) -- confounding an untested training-objective change with an untested architecture change would make a negative result uninterpretable. `--run_tag delta_consistency` is mandatory, not cosmetic: it keeps this checkpoint from colliding with the existing untagged baseline checkpoints (the exact checkpoint-identity bug already found once -- see the seed123 correction above).

| cluster | YAML | checkpoint (new, from scratch) |
|---|---|---|
| `delta-consistency-baseline-seed123` | `delta_consistency_baseline_seed123.yaml` | `cache/ckpt_regression_seed123_delta_consistency.pt` |
| `delta-consistency-baseline-seed456` | `delta_consistency_baseline_seed456.yaml` | `cache/ckpt_regression_seed456_delta_consistency.pt` |
| `delta-consistency-baseline-seed789` | `delta_consistency_baseline_seed789.yaml` | `cache/ckpt_regression_seed789_delta_consistency.pt` |

**Status 2026-12-14 23:20 UTC: all 3 launched and UP (spot capacity was scarce -- lots of region retries across the batch; seed789 needed a manual relaunch after the first batch's backgrounded output didn't show it completing). Training in progress, 1000-epoch budget, expect hours.** Check with `sky queue <cluster>` for epoch progress (each prints `epoch N train_loss=... val_ALL_rmse=... ind_ALL_rmse=...` per line). Periodic S3 checkpoint sync is running (every 180s) so these are safe to let run unattended -- if a cluster goes missing, check S3 for `cache/ckpt_regression_seed{N}_delta_consistency.pt` before assuming preemption (standing rule), then just re-run the same launch command (auto-resumes).

**Status 2026-12-14 ~23:59 UTC: all 3 clusters vanished (`ClusterDoesNotExist`) within ~30-45 min of launch -- spot preemption, not a crash** (checkpoints exist on S3 for seed123/456 at 23:32/23:46, no results.json for any -- consistent with mid-training preemption, not an error; seed789 had no checkpoint yet, likely preempted before its first `checkpoint_every=5` epoch mark). All 3 relaunched with the identical command (auto-resumes from whatever checkpoint exists, starts fresh for seed789) -- this is routine spot churn, not a new bug, same pattern as every other long training job in this project.

Launch: `sky launch -c <cluster> skypilot/<yaml> -y -d`. Full training run (1000 epochs, same budget as every other baseline run), periodic S3 checkpoint sync included -- expect hours, not minutes. Success criterion stated in advance (not post-hoc): does Ind sign-match on `eval_delta_accuracy.py --checkpoint notes/best_model_regression_seed{N}_delta_consistency_selected_by_val.pt` beat the 0.678 trivial-baseline floor (finding #9), not just 0.5 chance -- and does absolute Ind RMSE regress as a tradeoff (report both regardless of outcome).

**Status 2026-12-15 ~02:40 UTC: seed123 and seed456 both SUCCEEDED (early-stopped epoch ~450-480).** Evaluated with new `delta_consistency_eval_seed{123,456}.yaml` (validated via `--validate`, exact RMSE match both). Result: Trans sign-match 0.826/0.849 (way above both the plain baseline's 0.69 and the 0.595 trivial floor), Ind sign-match 0.670/0.671 (substantially above the plain baseline's 0.610 mean, but just short of the 0.678 trivial floor). Absolute accuracy unaffected (after-adapt Ind macro 1.81/1.71 vs. canonical 1.743). Full writeup: finding #10, `../phase1.5-findings-catalog.md` -- **marked preliminary pending seed789**. seed789 preempted again (checkpoint on S3 as of 03:08, no results yet -- routine spot churn, relaunched with the same command).

**Status 2026-12-15 ~10:00 UTC: seed789 FINAL -- training SUCCEEDED** (after a `--checkpoint_every 2` fix and multiple preemption/relaunch cycles, including a ~1hr spot-capacity INIT stall; confirmed via `sky api status -v` as a single real `sky.launch` request retrying across regions, not a duplicate -- resolved by waiting, not relaunching). Resumed from epoch 574, early-stopped at epoch 597. `delta-consistency-eval-seed789` ran (one relaunch needed -- the first `sky launch` call exited 1 without ever creating the cluster, silently; second attempt succeeded cleanly). Validated via `--validate`, exact RMSE match. Result: Trans sign-match 0.849, Ind sign-match **0.629** -- below the plain baseline's own 0.610+ and well below the 0.678 trivial floor, breaking the pattern seed123/456 suggested.

**3-seed final: Trans mean 0.841 ± 0.011 (123/456/789: 0.826/0.849/0.849), Ind mean 0.657 ± 0.020 (0.670/0.671/0.629). Verdict: the delta-consistency training objective does NOT beat the 0.678 trivial-baseline floor on Ind delta-accuracy, on average across all 3 seeds** -- it improves on the plain baseline's 0.610 mean, and gets closer than architecture-only changes, but is not robust seed-to-seed (seed789 regresses) and the 3-seed mean sits ~2 points below the floor, not within noise of clearing it. Finding #10 in `../phase1.5-findings-catalog.md` updated to final (preliminary tag removed). All 6 delta-consistency clusters (3 training + 3 eval) torn down -- sweep complete.

*(Add new entries below this line as new jobs are launched.)*

---

## eda-gym (chip_design/eda-gym) — Track 1 FPGA world-model project

YAMLs live in `chip_design/eda-gym/skypilot/` (separate repo dir; same sky CLI/venv). S3 prefix: `s3://chip-design-phase1-699027953666/edagym/`. Tools: pinned OSS CAD Suite 2026-12-12 (image_tag `eda-gym:v0.1`), installed in `setup:`.

### edagym-spikes
- **YAML**: `chip_design/eda-gym/skypilot/spikes.yaml`
- **Launch**: `cd chip_design/eda-gym && sky launch -c edagym-spikes skypilot/spikes.yaml -y -d` (stateless; re-run is safe)
- **Purpose**: milestone-1 spikes S1 (AIG→synth), S2 (nextpnr hooks / resume), S3 (timing), S5 probe (is openXC7 in suite). Results: `edagym/spikes/`.
- **Status 2026-12-13**: SUCCEEDED, spikes done (see chip_design/eda-gym/SPIKES.md); cluster torn down.

### edagym-corpus
- **YAML**: `chip_design/eda-gym/skypilot/corpus.yaml`
- **Launch/resume (same command)**: `cd chip_design/eda-gym && sky launch -c edagym-corpus skypilot/corpus.yaml -y -d`
- **Purpose**: milestone-2 corpus build/validation (lint, sim, yosys synth stats on ice40+ecp5). Output chunks: `edagym/data/corpus/`; manifest: `edagym/data/manifest/corpus_manifest.json`.
- **Status 2026-12-13**: done except 1 chunk of two oversized generated designs (synth timeouts, would not fit anyway). Cluster torn down. A relaunch just retries that chunk.

### eda-gym milestone-3 data generation (2026-12-13)
- **Launch/resume (SAME command; running clusters are skipped, missing/reclaimed ones relaunched and continue from S3 chunk state)**:
  `cd chip_design/eda-gym && skypilot/launch.sh synth 2 && skypilot/launch.sh pnr 4 && skypilot/launch.sh gowin 1`
- Clusters: `edagym-synth-{0,1}`, `edagym-pnr-{0..3}`, `edagym-gowin-0` (16-vCPU m6i spot, auto-down after 10 min idle). YAML: `chip_design/eda-gym/skypilot/stage.yaml`.
- Output: `s3://chip-design-phase1-699027953666/edagym/data/{synth,pnr,gowin}/c1_*.jsonl.gz` (rows) + `synth_states/`, `pnr_states/` (state blobs). A stage is DONE when all chunks exist; a cluster that vanished while chunks are missing = preempted -> rerun the launch command. (Check S3 before assuming, per the seed789 lesson.)
- Status: launched.
- **eda-gym note (2026-12-14)**: AWS spot vCPU quota allows only ~6 concurrent 16-vCPU clusters (`MaxSpotInstanceCountExceeded` on the 7th). `launch.sh` now launches sequentially and reports quota failures; just rerun when another cluster has finished. Clusters in eu-west-3a were reclaimed several times; relaunch is always safe.

- **eda-gym status 2026-12-14**: all stages complete except synth chunk 29 (`gen_fifo_004`, huge AIG; still unfinished after hours). Its on-demand cluster `edagym-synth-1` was torn down; no eda-gym clusters are running. To retry that chunk: `sky launch -c edagym-synth-1 skypilot/stage_small_ondemand.yaml --env STAGE=synth --env WORKER=1 --env N_WORKERS=2 -y -d -i 10 --down` (from chip_design/eda-gym; consider giving huge designs a smaller plan first).

### eda-gym batch 2 (2026-12-14): high-util designs, tight-timing configs, 7-seed noise subset, extra Gowin
- **Launch/resume (same command)**: `cd chip_design/eda-gym && skypilot/launch.sh pnr2 4 && skypilot/launch.sh gowin2 1 && skypilot/launch.sh noise 1`
- Clusters `edagym-pnr2-{0..3}`, `edagym-gowin2-0`, `edagym-noise-0`; output `s3://.../edagym/data/{pnr2,gowin2,noise}/` + `{pnr2,gowin2,noise}_states/`. Task counts: pnr2=385, gowin2=74, noise=48 chunks. Corpus validation of new candidates is done (`corpus/` chunks 157..198).

### eda-gym milestones 4-5 (2026-12-15/16): baselines, GNN, world-model experiments
- **Launch/resume (SAME command; one result object per config in S3, finished configs are skipped, runs checkpoint to S3 every 500 steps)**:
  `cd chip_design/eda-gym && SPOTFLAG=--no-use-spot skypilot/launch_wm.sh <grid> <steps> <n_workers>` (e.g. `v1 2000 3`; omit SPOTFLAG for spot). GNN/baselines: `sky launch skypilot/gnn.yaml` / `baseline.yaml`.
- Clusters: `edagym-wm-<grid>-<i>` (g4dn.xlarge T4, 15-min idle auto-down). Outputs: `s3://chip-design-phase1-699027953666/edagym/data/wm/{results,ckpt,emb}/` and `baselines/`.
- Status 2026-12-16: grids pilot, pilot2 (spot, 3 of 4 runs reclaimed once and rerun) and v1 (on-demand) finished; all `edagym-*` clusters torn down by name. Use on-demand for runs over ~20 min. Never `sky down -a` (shared account).
- **eda-gym v2 grid (2026-12-16)**: `SPOTFLAG=--no-use-spot skypilot/launch_wm.sh v2 2000 4` (clusters `edagym-wm-v2-{0..3}`, on-demand T4, 12 configs, ~1.5 h). Results `.../wm/results/v2/`, final weights `wm/final/v2/`. Same command resumes.
- **eda-gym v3 grid (2026-12-16)**: `SPOTFLAG=--no-use-spot skypilot/launch_wm.sh v3 2000 3` (clusters `edagym-wm-v3-{0..2}`, on-demand T4, 9 configs, ~1.5 h). Results `.../wm/results/v3/`. Same command resumes. Tear down by name: `sky down edagym-wm-v3-0 edagym-wm-v3-1 edagym-wm-v3-2 -y`.
- **eda-gym recipe probe (2026-12-16)**: `sky launch -c edagym-diag-recipe skypilot/recipe_probe.yaml -y -d -i 15 --down` (on-demand 8+ vCPU, ~30-60 min). Output `s3://.../edagym/data/diag/recipe_probe.json`. Tear down by name: `sky down edagym-diag-recipe -y`.
- **eda-gym recipes (2026-12-17)**: `cd chip_design/eda-gym && skypilot/launch_recipes.sh 3` (spot, `edagym-recipes-{0..2}`, 8+ vCPU, one S3 chunk per design in `s3://.../edagym/data/recipes/`; same command resumes; add `SPOTFLAG=--no-use-spot` for on-demand). Tear down by name: `sky down edagym-recipes-0 edagym-recipes-1 edagym-recipes-2 -y`.
- **eda-gym recipes status 2026-12-17**: stopped by the user at about 40 of 76 design chunks because the interim result already decides the question (see MILESTONE5_PLAN.md progress report 7); `edagym-recipes-{0..2}` torn down by name. Same launch command resumes the remaining chunks if ever wanted.

### eda-gym paper experiment B graph arms (2026-12-17, Analyst; owner-approved synthesis-only graph + SIGReg arms)
- **Launch/resume (SAME command)**: `cd chip_design/paper/cloud/synthgraph && EDAGYM_STORE=s3://chip-design-phase1-699027953666/edagym/data ./launch.sh 0` (which runs `sky launch -c edagym-synthgraph-0 synthgraph.yaml --env EDAGYM_STORE=... --env RUN=run1 -y -d -i 15 --down`; on-demand T4 g4dn.xlarge; YAML copied from eda-gym skypilot/wm.yaml).
- Cluster: `edagym-synthgraph-0`. Output (new prefix only, never overwrites): `s3://chip-design-phase1-699027953666/edagym/data/paper_synth/run1/` (sel_*.json, final_*.json, log_*.txt); inputs `paper_synth/graphs0.npz`. Test smoke objects in `paper_synth/smoketest/`.
- Teardown by name: `sky down edagym-synthgraph-0 -y` (NEVER `sky down -a`). Estimated cost $1.6-3.2 (worst case $4.8).

### eda-gym paper LaTeX compile box (2026-12-17, orchestrator; owner asked for a cloud box instead of local TeX)
- Launch: `sky launch -c edagym-latex paper-pipeline/tools/latex_box/latex.yaml -y -d -i 30 --down` (spot, 2+ vCPU, 30-min idle autodown; installs texlive + TMLR style). Compile with `paper-pipeline/tools/latex_box/compile.sh edagym-latex <tex_dir> <main>`. No S3 output. Est. cost <$0.10/hour. Tear down by name: `sky down edagym-latex -y` (NEVER `sky down -a`).
- **eda-gym synthgraph status 2026-12-18**: run complete (`paper_synth/run1/`, 31 result JSONs + log); `edagym-synthgraph-0` torn down by name; about 8.3 h on-demand T4, about $4.4. No eda-gym clusters running.
- eda-gym LaTeX box relaunched 2026-12-18 for draft compile (same command as above; tear down by name `sky down edagym-latex -y`, autodown 30 min idle).
- LaTeX box relaunched on-demand 2026-12-18 after spot reclaim right after launch (rule: quick reclaim -> on-demand). Tear down by name: sky down edagym-latex -y
- eda-gym LaTeX box relaunched on-demand 2026-12-18 for arXiv-version compile test (arxiv/); tear down by name: sky down edagym-latex -y
- FlowTraj-FPGA rename pass: LaTeX box edagym-latex relaunched on-demand 2026-12-18 to recompile arxiv/ and tex/; torn down by name: sky down edagym-latex -y

### FlowTraj-FPGA dataset upload to Hugging Face (2026-12-18, orchestrator; owner-approved, PRIVATE repo)
- Launch (token from the launching shell only, never in a file): `cd chip_design/paper/release/hf && FLOWTRAJ_STORE=... FLOWTRAJ_SCRUB=... HF_TOKEN=... bash launch.sh` -> cluster `edagym-hfrelease` (spot, m6i.large, us-east-1, `-i 30 --down`; same command resumes; add `--no-use-spot` if reclaimed). Output: private HF dataset repo `FlowStateResearch/flowtraj-fpga`; S3 data untouched (read-only). Est. < $1. Tear down by name: `sky down edagym-hfrelease -y` (NEVER `sky down -a`).
- edagym-latex (on-demand, --no-use-spot, -i 30 --down; 2026-12-18, release engineer): LaTeX compile of paper tex/ and arxiv/; torn down by name after use.
- LaTeX box relaunched on-demand 2026-12-18 for arXiv author-block rebuild; torn down after.
- relaunch 2026-12-18 after fixes (huggingface_hub pin, 17 lsils designs' state artefacts withheld): same command as above; cluster edagym-hfrelease; private repo FlowStateResearch/flowtraj-fpga.
- 2026-12-18: first relaunch's spot instance reclaimed mid-fetch (nothing uploaded); relaunched ON-DEMAND (same command + --no-use-spot) per the quick-reclaim rule. Tear down by name: sky down edagym-hfrelease -y.
- 2026-12-19 LaTeX box (on-demand) for arXiv wording rebuild; torn down by name after.

## hls-intervention paper: LKO-CV + ADAPT-456/MAG-DC (2026-12-19; prereg paper/prereg/LKO-CV.md; owner-approved spend ~$2-4)
| cluster | yaml | purpose | S3 outputs |
|---|---|---|---|
| `lko-adapt456-magdc` | `lko_adapt456_magdc.yaml` | baseline seed456 after-adaptation (adapt_hlsyn_protocol.py) + raw delta dumps for 3 delta-consistency ckpts | `notes/adapt_protocol_baseline_seed456.json`, `notes/delta_accuracy_raw_delta_consistency_seed{123,456,789}.json` |
| `lko-cv-fold-b` | `lko_cv_fold_B.yaml` | plain baseline trained with kernels 2mm,aes,atax,gemver-medium,spmv-crs,symm held out (GNN_DSE_IND_KERNELS), then delta eval | `cache/ckpt_regression_seed123_lko_B.pt`, `notes/*lko_B*` |
| `lko-cv-fold-c` | `lko_cv_fold_C.yaml` | held out 3mm,adi,doitgen,gemver,spmv-ellpack,trmm | `notes/*lko_C*` |
| `lko-cv-fold-d` | `lko_cv_fold_D.yaml` | held out bicg-medium,correlation,gesummv,gesummv-medium,mvt-medium,syrk | `notes/*lko_D*` |
Same command starts and resumes (periodic S3 ckpt sync). Fold B canary confirmed override works (ind_test=1483 vs original 1479). All clusters `-i 15 --down`; tear down by name.

**LKO-CV status 2026-12-19 ~04:20 UTC: COMPLETE.** lko-adapt456-magdc (relaunched once; first launch died with the shell that started it), lko-cv-fold-b/c SUCCEEDED, lko-cv-fold-d preempted once and relaunched (resumed from S3 ckpt). All clusters down. Est. cost ~$1.5-2. Lesson: launch each `sky launch` from its own run_in_background call, not a shell `&` inside one call; `aws s3 cp --quiet` can hide a failed download (verify file sizes). Results: paper/lko_cv_analysis_output.txt.

## ROBUSTNESS-v2 (2026-12-20/21) — 12 jobs, all complete
YAMLs `rv2_*.yaml` (lko_{B,C,D}_s{456,789}, dcl_{B,C,D}, fam_G{1,2,3}); clusters named `rv2-<tag>`; all `-i 15 --down`, launched one per background call.
- 5 genuine spot preemptions (dcl_B/C/D, lko_D_s789, lko_C_s789); each resumed from the S3 ckpt after an identical relaunch. Spot capacity in us-west-2/eu-north-1 was fine for 6-8 concurrent T4s.
- **Don't assume preemption — read the log.** fam_G3 looked "preempted" three times but was actually crashing at the end of training: `--eval_adaptation` asserts >=20 adaptation points per Ind kernel and `md` has 7. Fix: drop `--eval_adaptation` for folds containing `md` (the estimands are zero-shot; deviation DEV-1 in paper/prereg/ROBUSTNESS-v2.md).
- **A crashed job can stay RUNNING forever**: the background S3-sync subshell loop (`( while true; ... ) &`) keeps the job alive after `set -e` aborts the main command, so the job shows RUNNING for hours, `-i 15 --down` never fires and a relaunched job on the same cluster stays PENDING. Check `sky queue <cluster>` and `sky logs --no-follow`; `sky cancel <cluster> <id>`. Better: `trap 'kill $SYNC_PID' EXIT` in the YAML.
- Raw-dump files ~13 MB each; verify sizes after `aws s3 cp` (no `--quiet`).
- Cost: ~20 cluster-runs (incl. relaunches) at ~$0.2/h spot T4 over ~10 h wall clock, roughly within the $6-8 estimate (not itemised from billing).
