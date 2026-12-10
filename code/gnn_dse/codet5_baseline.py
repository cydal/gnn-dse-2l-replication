"""Phase 1.5, Track A: **our own text-only CodeT5 variant** (NOT a
reproduction of HLSyn's reported "CodeT5" baseline number, 0.5515 Trans
-- relabeled per GUIDANCE.md 2026-12-16's decision after the 2026-12-06
audit found that number actually comes from a CodeT5-chunk-embeddings +
8-layer/512-dim TransformerConv+JKN GNN hybrid, not text-only CodeT5;
see notes/STATUS.md 2026-12-06 for the full audit writeup. Replicating
that hybrid was explicitly decided against -- GUIDANCE.md 2026-12-16:
"we're not chasing HLSyn's own 2023 hybrid number... don't revisit this
unless told otherwise.")

**Known limitations of this text-only variant** (stated plainly, not
implied to be comparable to the paper's number): fixed-window chunking
is not structure-aware (no AST/graph alignment of chunks to code
regions), and mean-pooling across chunks dilutes localized pragma
signal (a pragma substituted into one 64-token window is averaged in
with every other window's embedding equally, rather than the model
attending to it specifically).

**Chunking (GUIDANCE.md 2026-12-16 fix for the truncation bug)**: the
original version of this script truncated each kernel's pragma-
substituted source to a single `max_length=256` window -- confirmed
(2026-12-06 audit) that 36/37 kernels exceed this, and 23/37 have at
least one pragma-substitution site silently dropped by truncation
(`aes` loses ALL 5 of its pragma sites -- total information loss for
every one of its design points). Fixed by tokenizing the *whole*
substituted text into overlapping windows via HuggingFace's own
tokenizer `stride`/`return_overflowing_tokens` mechanism (the standard
sliding-window chunking API, used here as the concrete realization of
HLSyn's own `chunk_offset` convention -- reusing their exact window/
overlap sizes per GUIDANCE.md: `max_code_tokens_len=64`,
`chunk_offset=16`), encoding every chunk with CodeT5, then mean-pooling
within each chunk (over valid tokens) and across chunks (per sample) to
get one program embedding. This keeps the model genuinely text-only (no
GNN added, unlike HLSyn's actual hybrid) while eliminating the
truncation/information-loss bug.

Pragma substitution: each pragma placeholder appears in the source
wrapped in curly braces, e.g. `auto{__TILE__L0}` -- confirmed unique and
substring-safe between sibling placeholders (e.g. `{__PARA__L0}` is
never a substring of `{__PARA__L0_0}`, because the closing brace
disambiguates them), so no particular substitution order is needed.
Confirmed (2026-12-06 audit) this plain-text substitution method itself
matches HLSyn's own CodeT5-path substitution exactly (their ROSE-AST
substitution is a different code path, `data_repr='ast'`, not used by
their CodeT5 baseline) -- not a source of the gap.

Usage:
  python codet5_baseline.py --epochs 50 --split_seed 123 --eval_adaptation \
    --out ../../notes/results_regression_codet5_seed123.json
"""
import argparse
import functools
import json
import math
import os
import random
import sys
import time

print = functools.partial(print, flush=True)

import torch
import torch.nn as nn
from checkpoint_utils import atomic_save
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from torch_geometric.utils import scatter

sys.path.insert(0, os.path.dirname(__file__))
from dataset import (
    REGRESSION_TARGETS, IND_TEST_KERNELS, SPLIT_SEED,
    VAL_RATIO_IN_TRAIN_KERNELS, TEST_RATIO_IN_TRAIN_KERNELS, build_records_for_kernel,
)
from graphs import kernel_names, GRAPH_NAME_OVERRIDES
from model import MLP
from eval_utils import run_adaptation_protocol
import wandb_utils

DATA_ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "data", "data")
DESIGNS_DIR = os.path.join(DATA_ROOT, "designs", "v18")
SOURCES_DIR = os.path.join(DATA_ROOT, "sources")
CODET5_MODEL_NAME = "Salesforce/codet5-base"
# HLSyn's own windowing convention (config.py), reused as-is per GUIDANCE.md
# 2026-12-16 -- the per-chunk pooling method (mean, not their `chunk_emb: cls`)
# is the one deliberate departure, to stay genuinely text-only/simple.
MAX_CODE_TOKENS_LEN = 64  # chunk window size
CHUNK_OFFSET = 16  # overlap between consecutive windows (HF tokenizer `stride`)


def get_device():
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def load_source_text(kernel):
    stem = GRAPH_NAME_OVERRIDES.get(kernel, kernel)
    path = os.path.join(SOURCES_DIR, f"{stem}_kernel.c")
    with open(path) as f:
        return f.read()


def substitute_pragma_values(text, point):
    for key, value in point.items():
        if value == "":
            value = "empty"
        wrapped = "{" + key + "}"
        if wrapped in text:
            text = text.replace(wrapped, "{" + key + "=" + str(value) + "}")
    return text


class TextDesignPointDataset(Dataset):
    """Mirrors dataset.LazyDesignPointDataset's lazy-construction pattern
    (tokenize on access, not eagerly) but for CodeT5 text input instead
    of graph features. `records` are plain dataset.DesignPointRecord
    objects (reused directly -- kernel/point/y/raw_perf, no graph-specific
    fields), so eval_utils.run_adaptation_protocol's by_kernel grouping
    (which only needs `.kernel`) works unchanged.

    Mostly-not-truncated: the whole pragma-substituted source is
    tokenized into `ceil((len - overlap) / (window - overlap))`-many
    overlapping windows via the tokenizer's own `stride`/
    `return_overflowing_tokens` mechanism, so every pragma site is seen
    by at least one chunk for the vast majority of kernels (fixes the
    2026-12-06-audit-confirmed truncation bug). One practical cap
    remains: `max_chunks` bounds the worst-case per-sample chunk count
    (measured range across our 37 kernels: 8-95 chunks; `aes` alone
    needs 95) -- without a cap, GPU memory for a single training batch
    becomes a function of whichever kernel happens to land in it, which
    repeatedly OOM'd in practice even at batch_size=4 once 3 other jobs
    were sharing the GPU. `max_chunks=32` covers all but the longest
    outlier kernels in full (`aes`=95 is the only one that gets
    partially re-truncated at ~32*48+64=1600 tokens -- still a ~6x
    improvement over the original 256-token window, not a full fix for
    that one kernel specifically). This is a documented, deliberate
    memory/coverage tradeoff, not a silent regression back to the
    original bug."""

    def __init__(
        self, records, source_texts, tokenizer, max_length=MAX_CODE_TOKENS_LEN,
        chunk_offset=CHUNK_OFFSET, max_chunks=32,
    ):
        self.records = records
        self.source_texts = source_texts
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.chunk_offset = chunk_offset
        self.max_chunks = max_chunks

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        text = substitute_pragma_values(self.source_texts[rec.kernel], rec.point)
        enc = self.tokenizer(
            text, truncation=True, max_length=self.max_length, stride=self.chunk_offset,
            return_overflowing_tokens=True, padding="max_length", return_tensors="pt",
        )
        return {
            "chunk_input_ids": enc["input_ids"][: self.max_chunks],  # (num_chunks, max_length)
            "chunk_attention_mask": enc["attention_mask"][: self.max_chunks],
            "y": rec.y[0],
        }


def codet5_collate(batch):
    chunk_ids = torch.cat([item["chunk_input_ids"] for item in batch], dim=0)
    chunk_mask = torch.cat([item["chunk_attention_mask"] for item in batch], dim=0)
    chunk_batch_idx = torch.cat([
        torch.full((item["chunk_input_ids"].shape[0],), i, dtype=torch.long) for i, item in enumerate(batch)
    ])
    y = torch.stack([item["y"] for item in batch])
    return {
        "chunk_input_ids": chunk_ids, "chunk_attention_mask": chunk_mask,
        "chunk_batch_idx": chunk_batch_idx, "num_samples": len(batch), "y": y,
    }


class CodeT5Regressor(nn.Module):
    """Pretrained CodeT5 encoder (fine-tuned end to end, not frozen) +
    mean-pool over valid tokens within each chunk, then mean-pool across
    a sample's chunks (GUIDANCE.md 2026-12-16: genuinely text-only, no
    GNN added -- the one deliberate departure from HLSyn's own `chunk_emb:
    cls`-then-GNN-hybrid pooling) + per-target MLP heads (same MLP
    architecture model.py's GNN_DSE_2L uses, just with hidden=768 -- the
    CodeT5-base encoder's own output dim -- instead of 512)."""

    def __init__(self, targets, model_name=CODET5_MODEL_NAME):
        super().__init__()
        from transformers import T5ForConditionalGeneration

        self.targets = targets
        self.encoder = T5ForConditionalGeneration.from_pretrained(model_name).encoder
        hidden = self.encoder.config.d_model
        self.mlps = nn.ModuleDict({t: MLP(dims=[hidden, 256, 128, 64, 32, 16, 1]) for t in targets})

    def forward(self, chunk_input_ids, chunk_attention_mask, chunk_batch_idx, num_samples):
        out = self.encoder(input_ids=chunk_input_ids, attention_mask=chunk_attention_mask).last_hidden_state
        mask = chunk_attention_mask.unsqueeze(-1).float()
        chunk_pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1e-6)  # mean within each chunk
        pooled = scatter(chunk_pooled, chunk_batch_idx, dim=0, dim_size=num_samples, reduce="mean")  # mean across chunks
        return {t: self.mlps[t](pooled).squeeze(-1) for t in self.targets}


def codet5_forward_fn(model, batch, device):
    chunk_input_ids = batch["chunk_input_ids"].to(device)
    chunk_attention_mask = batch["chunk_attention_mask"].to(device)
    chunk_batch_idx = batch["chunk_batch_idx"].to(device)
    y = batch["y"].to(device)
    out = model(chunk_input_ids, chunk_attention_mask, chunk_batch_idx, batch["num_samples"])
    return out, y


def codet5_make_loader(dataset_subset, batch_size, shuffle):
    return DataLoader(dataset_subset, batch_size=batch_size, shuffle=shuffle, collate_fn=codet5_collate)


def build_text_splits(task="regression", split_seed=SPLIT_SEED):
    kernels = kernel_names(DESIGNS_DIR)
    source_texts = {k: load_source_text(k) for k in kernels}

    train_kernels = [k for k in kernels if k not in IND_TEST_KERNELS]
    test_kernels = [k for k in kernels if k in IND_TEST_KERNELS]

    train_rec, val_rec, trans_test_rec, ind_test_rec = [], [], [], []
    rng = random.Random(split_seed)
    for kernel in train_kernels:
        records = build_records_for_kernel(DESIGNS_DIR, kernel, task)
        idx = list(range(len(records)))
        rng.shuffle(idx)
        n = len(idx)
        n_val = int(n * VAL_RATIO_IN_TRAIN_KERNELS)
        n_test = int(n * TEST_RATIO_IN_TRAIN_KERNELS)
        val_idx = idx[:n_val]
        test_idx = idx[n_val:n_val + n_test]
        train_idx = idx[n_val + n_test:]
        val_rec.extend(records[i] for i in val_idx)
        trans_test_rec.extend(records[i] for i in test_idx)
        train_rec.extend(records[i] for i in train_idx)

    for kernel in test_kernels:
        ind_test_rec.extend(build_records_for_kernel(DESIGNS_DIR, kernel, task))

    return source_texts, train_rec, val_rec, trans_test_rec, ind_test_rec


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    sums = {t: 0.0 for t in REGRESSION_TARGETS}
    n = 0
    for batch in loader:
        out, y = codet5_forward_fn(model, batch, device)
        bsz = y.size(0)
        n += bsz
        for i, t in enumerate(REGRESSION_TARGETS):
            sums[t] += F.mse_loss(out[t].float(), y[:, i], reduction="sum").item()
    rmse = {t: math.sqrt(sums[t] / n) for t in REGRESSION_TARGETS}
    rmse["ALL"] = sum(rmse.values())
    return rmse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--epochs", type=int, default=1000,
        help="GUIDANCE.md 2026-12-13: a real budget, not a small fixed count -- "
        "early stopping (--patience) on val loss is what actually ends training "
        "now, matching the rest of this project's convention. This is just an "
        "upper bound.",
    )
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument(
        "--patience", type=int, default=15,
        help="early-stopping patience in epochs with no val improvement -- the "
        "actual training-budget bug fix (last round's fixed 50-epoch cap cut "
        "training off before this ever had a chance to fire).",
    )
    ap.add_argument(
        "--lr_schedule", choices=["plateau", "cosine"], default="plateau",
        help="GUIDANCE.md 2026-12-13's fix: 'plateau' (default, preferred) = "
        "ReduceLROnPlateau on val loss, self-adjusting instead of decaying to ~0 "
        "on a guessed fixed horizon (last round's actual bug -- LR hit ~0 by "
        "epoch 48/50 while train_loss was still declining). 'cosine' kept for "
        "comparison only, now scaled to --epochs (the real upper bound, not a "
        "short fixed count), so it no longer decays prematurely either.",
    )
    ap.add_argument("--lr_warmup_frac", type=float, default=0.05)
    ap.add_argument("--lr_plateau_patience", type=int, default=12)
    ap.add_argument("--lr_plateau_factor", type=float, default=0.5)
    ap.add_argument(
        "--max_chunks", type=int, default=32,
        help="per-sample chunk cap (bounds worst-case GPU memory -- see "
             "TextDesignPointDataset's docstring; our 37 kernels need 8-95 "
             "chunks, only `aes` exceeds 32).",
    )
    ap.add_argument(
        "--adapt_micro_batch_size", type=int, default=4,
        help="eval_utils.fine_tune's gradient-accumulation micro-batch size for "
             "the few-shot adaptation step (ADAPTATION_NUM_DP=20 total per step) "
             "-- bounds memory for the chunked variant without changing the "
             "resulting gradient (see eval_utils.fine_tune's docstring).",
    )
    ap.add_argument("--split_seed", type=int, default=SPLIT_SEED)
    ap.add_argument("--run_tag", default=None)
    ap.add_argument("--no_wandb", action="store_true", help="disable wandb logging (2026-12-08: on by default)")
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--eval_adaptation", action="store_true")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--checkpoint_every", type=int, default=1)
    ap.add_argument("--resume", action="store_true", help="deprecated, no-op: resuming is now automatic whenever a checkpoint exists")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    torch.manual_seed(args.split_seed)
    device = get_device()
    use_amp = not args.no_amp and device.type == "cuda"
    print(f"device: {device}, amp: {use_amp}")

    from transformers import RobertaTokenizerFast

    # fast tokenizer needed for multi-chunk return_overflowing_tokens --
    # the slow RobertaTokenizer's legacy truncation API only returns the
    # first window plus a flat `overflowing_tokens` list, not stacked
    # chunks (confirmed empirically before picking this).
    tokenizer = RobertaTokenizerFast.from_pretrained(CODET5_MODEL_NAME)
    source_texts, train_rec, val_rec, trans_test_rec, ind_test_rec = build_text_splits(split_seed=args.split_seed)
    print(f"train={len(train_rec)} val={len(val_rec)} trans_test={len(trans_test_rec)} ind_test={len(ind_test_rec)}")

    train_ds = TextDesignPointDataset(train_rec, source_texts, tokenizer, max_chunks=args.max_chunks)
    val_ds = TextDesignPointDataset(val_rec, source_texts, tokenizer, max_chunks=args.max_chunks)
    trans_test_ds = TextDesignPointDataset(trans_test_rec, source_texts, tokenizer, max_chunks=args.max_chunks)
    ind_test_ds = TextDesignPointDataset(ind_test_rec, source_texts, tokenizer, max_chunks=args.max_chunks)

    train_loader = codet5_make_loader(train_ds, args.batch_size, True)
    val_loader = codet5_make_loader(val_ds, args.batch_size, False)
    trans_test_loader = codet5_make_loader(trans_test_ds, args.batch_size, False)
    ind_test_loader = codet5_make_loader(ind_test_ds, args.batch_size, False)

    model = CodeT5Regressor(REGRESSION_TARGETS).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    if args.lr_schedule == "plateau":
        from torch.optim.lr_scheduler import ReduceLROnPlateau

        scheduler = ReduceLROnPlateau(opt, mode="min", patience=args.lr_plateau_patience, factor=args.lr_plateau_factor)
        print(
            f"LR schedule: plateau, lr={args.lr}, patience={args.lr_plateau_patience}, "
            f"factor={args.lr_plateau_factor} (GUIDANCE.md 2026-12-13 fix: self-adjusting, "
            f"doesn't decay to ~0 on a guessed horizon)"
        )
    else:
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
        print(f"LR schedule: cosine, lr={args.lr}, warmup_epochs={warmup_epochs}/{args.epochs} "
              f"(now scaled to the real --epochs upper bound, not a short fixed count)")

    best_val, best_state, best_val_epoch, epochs_no_improve = float("inf"), None, None, 0
    best_ind, best_ind_state, best_ind_epoch = float("inf"), None, None
    start_epoch = 0

    ckpt_tag_suffix = f"_{args.run_tag}" if args.run_tag else ""
    wandb_run = wandb_utils.init_run(
        project="chip-design-phase1-codet5",
        name=f"codet5_seed{args.split_seed}{ckpt_tag_suffix}",
        config=vars(args),
        enabled=not args.no_wandb,
    )
    ckpt_path = args.checkpoint or os.path.join(
        os.path.dirname(__file__), "..", "..", "cache", f"ckpt_codet5_seed{args.split_seed}{ckpt_tag_suffix}.pt",
    )
    # Auto-resume (2026-12-10 standing rule): no flag needed -- see
    # harp_train.py's identical block for the incident history. Falls back
    # to a fresh start if the checkpoint exists but fails to load.
    if os.path.exists(ckpt_path):
        try:
            ckpt = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(ckpt["model_state"])
            opt.load_state_dict(ckpt["opt_state"])
            scaler.load_state_dict(ckpt["scaler_state"])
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
                out, y = codet5_forward_fn(model, batch, device)
                loss = sum(F.mse_loss(out[t], y[:, i]) for i, t in enumerate(REGRESSION_TARGETS))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total_loss += loss.item()
            n_batches += 1

        val_metrics = evaluate(model, val_loader, device)
        val_score = val_metrics["ALL"]
        ind_metrics_epoch = evaluate(model, ind_test_loader, device)
        ind_score = ind_metrics_epoch["ALL"]
        print(
            f"epoch {epoch} train_loss={total_loss / n_batches:.4f} val_ALL_rmse={val_score:.4f} "
            f"ind_ALL_rmse={ind_score:.4f} lr={opt.param_groups[0]['lr']:.2e} ({time.time() - t0:.1f}s)"
        )
        wandb_utils.log(
            wandb_run,
            {
                "train_loss": total_loss / n_batches, "val_ALL_rmse": val_score,
                "ind_ALL_rmse": ind_score, "lr": opt.param_groups[0]["lr"],
            },
            step=epoch,
        )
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
                    "scaler_state": scaler.state_dict(), "scheduler_state": scheduler.state_dict(),
                    "best_val": best_val, "best_state": best_state, "best_val_epoch": best_val_epoch,
                    "best_ind": best_ind, "best_ind_state": best_ind_state, "best_ind_epoch": best_ind_epoch,
                    "epochs_no_improve": epochs_no_improve, "rng_state": torch.get_rng_state(),
                },
                ckpt_path,
            )
            print(f"checkpoint saved at epoch {epoch} -> {ckpt_path}")

    print(f"best_val={best_val:.4f} at epoch {best_val_epoch}")
    model.load_state_dict(best_state)

    tag_suffix = f"_{args.run_tag}" if args.run_tag else ""
    best_model_path = os.path.join(
        os.path.dirname(__file__), "..", "..", "notes", f"best_model_codet5_seed{args.split_seed}{tag_suffix}.pt",
    )
    atomic_save({"model_state": best_state, "epoch": best_val_epoch, "args": vars(args)}, best_model_path)
    print(f"saved model -> {best_model_path}")

    trans_metrics = evaluate(model, trans_test_loader, device)
    ind_metrics = evaluate(model, ind_test_loader, device)
    print("=== Trans test ===")
    print(json.dumps(trans_metrics, indent=2))
    print("=== Ind test (zero-shot) ===")
    print(json.dumps(ind_metrics, indent=2))

    results = {"epoch": best_val_epoch, "trans_test": trans_metrics, "ind_test": ind_metrics}

    if args.eval_adaptation:
        def model_factory():
            return CodeT5Regressor(REGRESSION_TARGETS).to(device)

        print("=== running HLSyn few-shot adaptation protocol ===")
        adapt_results = run_adaptation_protocol(
            model_factory, best_state, ind_test_ds, device, verbose=False,
            make_loader=codet5_make_loader, forward_fn=codet5_forward_fn,
            micro_batch_size=args.adapt_micro_batch_size,
        )  # default lr/num_mini_epochs (1e-4, 10) -- same as the GNN variants, no CodeT5-specific
          # override justified yet (the paper doesn't report an adapted CodeT5 number to match).
          # micro_batch_size IS CodeT5-specific (eval_utils.py 2026-12-07 fix): the adaptation
          # batch (20 samples x up to max_chunks chunks each, fp32, no autocast) OOM'd even
          # running alone once chunking replaced the single-256-token-window version.
        print(f"before_adaptation macro: {adapt_results['before_adaptation_macro']:.4f}")
        print(f"after_adaptation macro: {adapt_results['after_adaptation_macro']:.4f}")
        results["adaptation"] = adapt_results

    out_path = args.out or os.path.join(os.path.dirname(__file__), "..", "..", "notes", "results_codet5.json")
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
