"""HARP implementation (GUIDANCE.md 2026-12-14 item 2), piece 4:
training script. Single seed per invocation (same convention as
train.py -- multi-seed achieved by launching this once per seed and
aggregating the results afterward), but GUIDANCE.md requires >=3 seeds
from the start for this specific model (chip-dse-research-plan.md
section 8's standing rule), so don't report a single-seed number as
final for this one.

Mandatory LR schedule (2026-12-09 standing rule) -- cosine with short
warmup, same convention as train.py. Reuses eval_utils.
run_adaptation_protocol via a dedicated forward_fn/make_loader (HARPNet's
forward signature needs context_mask/scope_mask/pragma_vec, which plain
GNN_DSE_2L doesn't have).

Usage:
  python harp_train.py --split_seed 123 --epochs 1000 --eval_adaptation \
    --out ../../../notes/results_harp_seed123.json
"""
import argparse
import functools
import json
import math
import os
import sys
import time

print = functools.partial(print, flush=True)

import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harp_dataset import build_harp_dataset
from harp_model import HARPNet

GNN_DSE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, GNN_DSE_DIR)
from dataset import REGRESSION_TARGETS  # noqa: E402
from eval_utils import run_adaptation_protocol  # noqa: E402
import wandb_utils  # noqa: E402
from checkpoint_utils import atomic_save  # noqa: E402


def get_device():
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def harp_forward_fn(model, batch, device):
    batch = batch.to(device)
    out = model(
        batch.x, batch.edge_index, batch.edge_attr, batch.batch, batch.context_mask, batch.scope_mask,
        batch.pragma_vec, pragma_mask=batch.pragma_mask, pragmas=batch.pragmas, block_mask=batch.block_mask,
        x_struct=getattr(batch, "x_struct", None),  # only present when --ii_estimate was used to build the dataset
    )
    return out, batch.y


def harp_make_loader(dataset_subset, batch_size, shuffle):
    return DataLoader(dataset_subset, batch_size=batch_size, shuffle=shuffle)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    sums = {t: 0.0 for t in REGRESSION_TARGETS}
    n = 0
    for batch in loader:
        out, y = harp_forward_fn(model, batch, device)
        bsz = y.size(0)
        n += bsz
        for i, t in enumerate(REGRESSION_TARGETS):
            sums[t] += F.mse_loss(out[t].float(), y[:, i], reduction="sum").item()
    rmse = {t: math.sqrt(sums[t] / n) for t in REGRESSION_TARGETS}
    rmse["ALL"] = sum(rmse.values())
    return rmse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument(
        "--lr_schedule", choices=["cosine", "plateau", "none"], default="cosine",
        help="notes/GUIDANCE.md 2026-12-09 standing rule: every run needs an LR schedule.",
    )
    ap.add_argument("--lr_warmup_frac", type=float, default=0.03)
    ap.add_argument("--lr_plateau_patience", type=int, default=12)
    ap.add_argument("--lr_plateau_factor", type=float, default=0.5)
    ap.add_argument("--split_seed", type=int, default=123)
    ap.add_argument(
        "--hidden", type=int, default=None,
        help="notes/GUIDANCE.md 2026-12-15 hyperparameter sweep: override harp_model.D "
             "(64, HARP's own paper default) -- e.g. 128/256/512 to test whether 64 "
             "underfits our dataset's scale relative to our 512-hidden baseline.",
    )
    ap.add_argument(
        "--no_separate_T", action="store_true",
        help="notes/GUIDANCE.md 2026-12-17: disable separate_T (and gae_T, which "
             "requires it) -- off reproduces the earlier incomplete-subset HARP "
             "replication; default (flag absent) matches HARP's own config.",
    )
    ap.add_argument(
        "--no_gae_T", action="store_true",
        help="disable just the gae_T auxiliary loss while keeping separate_T's "
             "dedicated T-pooling stream -- an ablation of the two 2026-12-17 "
             "additions independently.",
    )
    ap.add_argument(
        "--block_moe", action="store_true",
        help="block-moe-implementation-spec.md: enable the single-granularity "
             "block-level mixture-of-experts, testing whether HMoE's "
             "block-granularity mechanism specifically helps fdtd-2d-type "
             "structural difficulty. Off by default -- opt-in, doesn't change "
             "already-confirmed baseline HARP behavior.",
    )
    ap.add_argument("--block_moe_num_experts", type=int, default=4)
    ap.add_argument(
        "--block_moe_balance_weight", type=float, default=0.01,
        help="weight on the MoE load-balancing auxiliary loss (cv_squared of "
             "per-expert routed weight) -- small, this is a regularizer, not "
             "the main objective.",
    )
    ap.add_argument(
        "--ii_estimate", action="store_true",
        help="combined-approaches-run-spec.md: port of dataset.py's "
             "GNN_DSE_2L_DecoupledStruct's II-estimate decoupled-projection "
             "feature onto HARP. Off by default -- opt-in, doesn't change "
             "already-confirmed baseline HARP behavior.",
    )
    ap.add_argument("--run_tag", default=None)
    ap.add_argument("--no_wandb", action="store_true", help="disable wandb logging (2026-12-08: on by default)")
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--eval_adaptation", action="store_true")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--checkpoint_every", type=int, default=5)
    ap.add_argument("--resume", action="store_true", help="deprecated, no-op: resuming is now automatic whenever a checkpoint exists")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    torch.manual_seed(args.split_seed)
    device = get_device()
    use_amp = not args.no_amp and device.type == "cuda"
    print(f"device: {device}, amp: {use_amp}")

    encoders, graph_assets, splits = build_harp_dataset(split_seed=args.split_seed, ii_estimate=args.ii_estimate)
    in_dim = next(iter(graph_assets.values())).x.shape[1]
    print(f"train={len(splits['train'])} val={len(splits['val'])} trans_test={len(splits['trans_test'])} ind_test={len(splits['ind_test'])}")
    print(f"in_dim={in_dim} edge_dim={encoders.edge_dim}")

    hidden_kwargs = {"hidden": args.hidden} if args.hidden is not None else {}
    separate_T = not args.no_separate_T
    gae_T = separate_T and not args.no_gae_T
    model = HARPNet(
        in_dim=in_dim, edge_dim=encoders.edge_dim, targets=REGRESSION_TARGETS,
        separate_T=separate_T, gae_T=gae_T, block_moe=args.block_moe,
        block_moe_num_experts=args.block_moe_num_experts, ii_estimate=args.ii_estimate, **hidden_kwargs,
    ).to(device)
    print(f"separate_T={separate_T} gae_T={gae_T} block_moe={args.block_moe} ii_estimate={args.ii_estimate}")
    tag_suffix = f"_{args.run_tag}" if args.run_tag else ""
    wandb_run = wandb_utils.init_run(
        project="chip-design-phase1-harp",
        name=f"harp_seed{args.split_seed}{tag_suffix}",
        config=vars(args),
        enabled=not args.no_wandb,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    scheduler = None
    if args.lr_schedule == "cosine":
        from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR

        warmup_epochs = max(1, int(args.lr_warmup_frac * args.epochs))
        if warmup_epochs < args.epochs:
            scheduler = SequentialLR(
                opt,
                schedulers=[
                    LinearLR(opt, start_factor=0.1, total_iters=warmup_epochs),
                    CosineAnnealingLR(opt, T_max=args.epochs - warmup_epochs),
                ],
                milestones=[warmup_epochs],
            )
        else:
            scheduler = CosineAnnealingLR(opt, T_max=args.epochs)
        print(f"LR schedule: cosine, warmup_epochs={warmup_epochs}/{args.epochs}")
    elif args.lr_schedule == "plateau":
        from torch.optim.lr_scheduler import ReduceLROnPlateau

        scheduler = ReduceLROnPlateau(opt, mode="min", patience=args.lr_plateau_patience, factor=args.lr_plateau_factor)
        print(f"LR schedule: plateau, patience={args.lr_plateau_patience}, factor={args.lr_plateau_factor}")
    else:
        print("LR schedule: none")

    train_loader = harp_make_loader(splits["train"], args.batch_size, True)
    val_loader = harp_make_loader(splits["val"], args.batch_size, False)
    trans_test_loader = harp_make_loader(splits["trans_test"], args.batch_size, False)
    ind_test_loader = harp_make_loader(splits["ind_test"], args.batch_size, False)

    best_val, best_state, best_val_epoch, epochs_no_improve = float("inf"), None, None, 0
    best_ind, best_ind_state, best_ind_epoch = float("inf"), None, None
    start_epoch = 0

    ckpt_path = args.checkpoint or os.path.join(
        GNN_DSE_DIR, "..", "..", "cache", f"ckpt_harp_seed{args.split_seed}{tag_suffix}.pt",
    )
    # Auto-resume (2026-12-10 standing rule): no flag needed. Running the
    # exact same command always resumes from a valid checkpoint if one
    # exists at ckpt_path, and starts fresh if not -- the previous
    # opt-in --resume flag was the root cause of three separate incidents
    # where a manual restart silently discarded real progress because the
    # flag was left off. If the checkpoint exists but fails to load
    # (corrupt/partial), fall back to a fresh start rather than crashing
    # the job -- don't trust a checkpoint just because the file exists.
    if os.path.exists(ckpt_path):
        try:
            ckpt = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(ckpt["model_state"])
            opt.load_state_dict(ckpt["opt_state"])
            scaler.load_state_dict(ckpt["scaler_state"])
            if scheduler is not None and ckpt.get("scheduler_state") is not None:
                scheduler.load_state_dict(ckpt["scheduler_state"])
            best_val, best_state, best_val_epoch = ckpt["best_val"], ckpt["best_state"], ckpt["best_val_epoch"]
            best_ind = ckpt.get("best_ind", float("inf"))
            best_ind_state = ckpt.get("best_ind_state")
            best_ind_epoch = ckpt.get("best_ind_epoch")
            epochs_no_improve = ckpt["epochs_no_improve"]
            start_epoch = ckpt["epoch"] + 1
            torch.set_rng_state(ckpt["rng_state"].cpu())
            print(f"resumed from {ckpt_path} at epoch {start_epoch} (best_val={best_val:.4f})")
        except Exception as e:
            print(f"WARNING: checkpoint at {ckpt_path} exists but failed to load ({e!r}) -- starting fresh from epoch 0")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0 = time.time()
        total_loss, n_batches = 0.0, 0
        for batch in train_loader:
            opt.zero_grad()
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out, y = harp_forward_fn(model, batch, device)
                loss = sum(F.mse_loss(out[t], y[:, i]) for i, t in enumerate(REGRESSION_TARGETS))
                if model.last_gae_loss is not None:
                    # HARP's own model.py: total_loss += torch.abs(gae_loss) -- the gae
                    # reconstruction loss is added to the main QoR loss unscaled.
                    loss = loss + torch.abs(model.last_gae_loss)
                if model.last_moe_balance_loss is not None:
                    loss = loss + args.block_moe_balance_weight * model.last_moe_balance_loss
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total_loss += loss.item()
            n_batches += 1

        val_metrics = evaluate(model, val_loader, device)
        val_score = val_metrics["ALL"]
        ind_metrics_epoch = evaluate(model, ind_test_loader, device)
        ind_score = ind_metrics_epoch["ALL"]
        print(f"epoch {epoch} train_loss={total_loss / n_batches:.4f} val_ALL_rmse={val_score:.4f} "
              f"ind_ALL_rmse={ind_score:.4f} lr={opt.param_groups[0]['lr']:.2e} ({time.time() - t0:.1f}s)")
        wandb_utils.log(
            wandb_run,
            {
                "train_loss": total_loss / n_batches, "val_ALL_rmse": val_score,
                "ind_ALL_rmse": ind_score, "lr": opt.param_groups[0]["lr"],
            },
            step=epoch,
        )

        if scheduler is not None:
            if args.lr_schedule == "plateau":
                scheduler.step(val_score)
            else:
                scheduler.step()

        improved_ind = ind_score < best_ind
        if improved_ind:
            best_ind = ind_score
            best_ind_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_ind_epoch = epoch

        if val_score < best_val:
            best_val = val_score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_epoch = epoch
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"early stopping at epoch {epoch}")
                break

        if (epoch + 1) % args.checkpoint_every == 0 or epoch == args.epochs - 1:
            atomic_save(
                {
                    "epoch": epoch, "model_state": model.state_dict(), "opt_state": opt.state_dict(),
                    "scaler_state": scaler.state_dict(),
                    "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
                    "best_val": best_val, "best_state": best_state, "best_val_epoch": best_val_epoch,
                    "best_ind": best_ind, "best_ind_state": best_ind_state, "best_ind_epoch": best_ind_epoch,
                    "epochs_no_improve": epochs_no_improve, "rng_state": torch.get_rng_state(),
                    # 2026-12-13: was missing entirely (unlike train.py/codet5_baseline.py, which both
                    # save this) -- caused eval_delta_accuracy_harp.py to silently default to wrong
                    # model config (hidden=64 instead of the real 256, block_moe=False even when True)
                    # for every existing HARP checkpoint, all trained before this fix.
                    "args": vars(args),
                },
                ckpt_path,
            )
            print(f"checkpoint saved at epoch {epoch} -> {ckpt_path}")

    print(f"best_val={best_val:.4f} at epoch {best_val_epoch}")
    model.load_state_dict(best_state)

    trans_metrics = evaluate(model, trans_test_loader, device)
    ind_metrics = evaluate(model, ind_test_loader, device)
    print("=== Trans test ===")
    print(json.dumps(trans_metrics, indent=2))
    print("=== Ind test (zero-shot) ===")
    print(json.dumps(ind_metrics, indent=2))

    results = {"epoch": best_val_epoch, "trans_test": trans_metrics, "ind_test": ind_metrics}

    if args.eval_adaptation:
        def model_factory():
            return HARPNet(
                in_dim=in_dim, edge_dim=encoders.edge_dim, targets=REGRESSION_TARGETS,
                separate_T=separate_T, gae_T=gae_T, block_moe=args.block_moe,
                block_moe_num_experts=args.block_moe_num_experts, **hidden_kwargs,
            ).to(device)

        print("=== running HLSyn few-shot adaptation protocol ===")
        adapt_results = run_adaptation_protocol(
            model_factory, best_state, splits["ind_test"], device, verbose=False,
            make_loader=harp_make_loader, forward_fn=harp_forward_fn,
        )
        print(f"before_adaptation macro: {adapt_results['before_adaptation_macro']:.4f}")
        print(f"after_adaptation macro: {adapt_results['after_adaptation_macro']:.4f}")
        results["adaptation"] = adapt_results

    out_path = args.out or os.path.join(GNN_DSE_DIR, "..", "..", "notes", f"results_harp_seed{args.split_seed}{tag_suffix}.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"wrote {out_path}")

    wandb_utils.log(wandb_run, {
        "trans_test_ALL": trans_metrics["ALL"], "ind_test_ALL": ind_metrics["ALL"],
        **({"before_adaptation_macro": results["adaptation"]["before_adaptation_macro"],
            "after_adaptation_macro": results["adaptation"]["after_adaptation_macro"]} if args.eval_adaptation else {}),
    })
    wandb_utils.finish(wandb_run)


if __name__ == "__main__":
    main()
