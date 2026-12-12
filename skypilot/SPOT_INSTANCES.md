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
- **Status as of 2026-12-12**: launching.

*(Add new entries below this line as new jobs are launched — block-MoE full multi-seed run, combined run, etc. Each entry should have: YAML path, launch command, purpose, and current status.)*
