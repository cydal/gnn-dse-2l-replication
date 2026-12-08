"""Shared wandb logging helper for this project's training scripts
(train.py, harp/harp_train.py, codet5_baseline.py). User request
(2026-12-08): use wandb for logging/monitoring on subsequent runs,
instead of relying solely on log-file tailing. Enabled by default when
WANDB_API_KEY is available (env, or chip-design/.env); each script
still takes a --no_wandb escape hatch for local smoke tests.
"""
import os

ENV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".env")


def _load_api_key():
    if os.environ.get("WANDB_API_KEY"):
        return
    if not os.path.exists(ENV_PATH):
        return
    with open(ENV_PATH) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            if key.strip().lower() in ("wand_api_key", "wandb_api_key"):
                os.environ["WANDB_API_KEY"] = value.strip()
                return


def init_run(project, name, config, enabled=True):
    """Returns a wandb run, or None if disabled/unavailable (never raises --
    a wandb outage should not take down a training job)."""
    if not enabled:
        return None
    try:
        _load_api_key()
        if not os.environ.get("WANDB_API_KEY"):
            print("wandb: no WANDB_API_KEY found, skipping wandb logging")
            return None
        import wandb

        run = wandb.init(project=project, name=name, config=dict(config), reinit="finish_previous")
        print(f"wandb: logging to {run.url}")
        return run
    except Exception as e:  # noqa: BLE001
        print(f"wandb: init failed ({e!r}), continuing without wandb logging")
        return None


def log(run, metrics, step=None):
    if run is None:
        return
    try:
        run.log(metrics, step=step)
    except Exception as e:  # noqa: BLE001
        print(f"wandb: log failed ({e!r}), continuing")


def finish(run):
    if run is None:
        return
    try:
        run.finish()
    except Exception as e:  # noqa: BLE001
        print(f"wandb: finish failed ({e!r})")
