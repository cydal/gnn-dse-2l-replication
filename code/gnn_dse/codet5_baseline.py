"""Phase 1.5, Track A (GUIDANCE.md 2026-12-12): CodeT5 baseline
reproduction on our official split -- the paper's own baseline table
reports CodeT5 (pretrained transformer over raw source text, no graph)
at Trans RMSE 0.5515, beating GNN-DSE-2L's 0.802 by ~31%. No pretraining
objective of our own is involved here -- we're just using an existing,
off-the-shelf pretrained checkpoint (Salesforce/codet5-base) the way the
paper itself did, which GUIDANCE.md's 2026-12-12 entry explicitly
clarifies is allowed (distinct from the closed self-supervised-CDFG-
pretraining thread).

**Deliberate simplification vs. HLSyn's own baseline code** (read
directly from repos/HLSyn/baselines/src/data_src_code.py before writing
this): their implementation operates on a ROSE-compiler-parsed AST
representation (node types like 'SgPragmaDeclaration'), substituting
each design point's pragma VALUE into the specific AST node's own
`#pragma ...` text line, then tokenizing per-node. Reproducing that
AST/ROSE machinery is a much larger undertaking than "feed source text
through CodeT5" as literally described. This script instead substitutes
pragma values directly into the plain `.c` source text (available in
data/data/sources/) -- same underlying idea (the model sees a
design-point-specific source string, not a generic one, so it CAN
differentiate points of the same kernel), tokenized and fed through
CodeT5's encoder directly, mean-pooled, regression heads on top. This is
not a reproduction of their exact mechanism, just a faithful-in-spirit,
much simpler one; flagging the difference explicitly rather than
implying bit-for-bit replication.

Substitution: each pragma placeholder appears in the source wrapped in
curly braces, e.g. `auto{__TILE__L0}` -- confirmed unique and
substring-safe between sibling placeholders (e.g. `{__PARA__L0}` is
never a substring of `{__PARA__L0_0}`, because the closing brace
disambiguates them), so no particular substitution order is needed,
unlike HLSyn's own shortest-key-first convention (which exists because
their code operates per-AST-node-text-line, not on the whole source at
once).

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
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset

sys.path.insert(0, os.path.dirname(__file__))
from dataset import (
    REGRESSION_TARGETS, IND_TEST_KERNELS, SPLIT_SEED,
    VAL_RATIO_IN_TRAIN_KERNELS, TEST_RATIO_IN_TRAIN_KERNELS, build_records_for_kernel,
)
from graphs import kernel_names, GRAPH_NAME_OVERRIDES
from model import MLP
from eval_utils import run_adaptation_protocol

DATA_ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "data", "data")
DESIGNS_DIR = os.path.join(DATA_ROOT, "designs", "v18")
SOURCES_DIR = os.path.join(DATA_ROOT, "sources")
CODET5_MODEL_NAME = "Salesforce/codet5-base"
MAX_CODE_TOKENS_LEN = 256  # matches HLSyn's own default for codet5 (config.py: max_code_tokens_len)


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
    (which only needs `.kernel`) works unchanged."""

    def __init__(self, records, source_texts, tokenizer, max_length=MAX_CODE_TOKENS_LEN):
        self.records = records
        self.source_texts = source_texts
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        text = substitute_pragma_values(self.source_texts[rec.kernel], rec.point)
        enc = self.tokenizer(
            text, truncation=True, max_length=self.max_length, padding="max_length", return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"][0],
            "attention_mask": enc["attention_mask"][0],
            "y": rec.y[0],
        }


class CodeT5Regressor(nn.Module):
    """Pretrained CodeT5 encoder (fine-tuned end to end, not frozen) +
    mean-pool over valid tokens + per-target MLP heads (same MLP
    architecture model.py's GNN_DSE_2L uses, just with hidden=768 -- the
    CodeT5-base encoder's own output dim -- instead of 512)."""

    def __init__(self, targets, model_name=CODET5_MODEL_NAME):
        super().__init__()
        from transformers import T5ForConditionalGeneration

        self.targets = targets
        self.encoder = T5ForConditionalGeneration.from_pretrained(model_name).encoder
        hidden = self.encoder.config.d_model
        self.mlps = nn.ModuleDict({t: MLP(dims=[hidden, 256, 128, 64, 32, 16, 1]) for t in targets})

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
        return {t: self.mlps[t](pooled).squeeze(-1) for t in self.targets}


def codet5_forward_fn(model, batch, device):
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    y = batch["y"].to(device)
    out = model(input_ids, attention_mask)
    return out, y


def codet5_make_loader(dataset_subset, batch_size, shuffle):
    return DataLoader(dataset_subset, batch_size=batch_size, shuffle=shuffle)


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
    ap.add_argument("--split_seed", type=int, default=SPLIT_SEED)
    ap.add_argument("--run_tag", default=None)
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--eval_adaptation", action="store_true")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--checkpoint_every", type=int, default=1)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    torch.manual_seed(args.split_seed)
    device = get_device()
    use_amp = not args.no_amp and device.type == "cuda"
    print(f"device: {device}, amp: {use_amp}")

    from transformers import RobertaTokenizer

    tokenizer = RobertaTokenizer.from_pretrained(CODET5_MODEL_NAME)
    source_texts, train_rec, val_rec, trans_test_rec, ind_test_rec = build_text_splits(split_seed=args.split_seed)
    print(f"train={len(train_rec)} val={len(val_rec)} trans_test={len(trans_test_rec)} ind_test={len(ind_test_rec)}")

    train_ds = TextDesignPointDataset(train_rec, source_texts, tokenizer)
    val_ds = TextDesignPointDataset(val_rec, source_texts, tokenizer)
    trans_test_ds = TextDesignPointDataset(trans_test_rec, source_texts, tokenizer)
    ind_test_ds = TextDesignPointDataset(ind_test_rec, source_texts, tokenizer)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    trans_test_loader = DataLoader(trans_test_ds, batch_size=args.batch_size, shuffle=False)
    ind_test_loader = DataLoader(ind_test_ds, batch_size=args.batch_size, shuffle=False)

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
    start_epoch = 0

    ckpt_tag_suffix = f"_{args.run_tag}" if args.run_tag else ""
    ckpt_path = args.checkpoint or os.path.join(
        os.path.dirname(__file__), "..", "..", "cache", f"ckpt_codet5_seed{args.split_seed}{ckpt_tag_suffix}.pt",
    )
    if args.resume and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        opt.load_state_dict(ckpt["opt_state"])
        scaler.load_state_dict(ckpt["scaler_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        best_val, best_state, best_val_epoch = ckpt["best_val"], ckpt["best_state"], ckpt["best_val_epoch"]
        epochs_no_improve = ckpt["epochs_no_improve"]
        start_epoch = ckpt["epoch"] + 1
        torch.set_rng_state(ckpt["rng_state"].cpu())
        print(f"resumed from {ckpt_path} at epoch {start_epoch} (best_val={best_val:.4f})")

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
        print(
            f"epoch {epoch} train_loss={total_loss / n_batches:.4f} val_ALL_rmse={val_score:.4f} "
            f"lr={opt.param_groups[0]['lr']:.2e} ({time.time() - t0:.1f}s)"
        )
        if args.lr_schedule == "plateau":
            scheduler.step(val_score)
        else:
            scheduler.step()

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
            os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
            torch.save(
                {
                    "epoch": epoch, "model_state": model.state_dict(), "opt_state": opt.state_dict(),
                    "scaler_state": scaler.state_dict(), "scheduler_state": scheduler.state_dict(),
                    "best_val": best_val, "best_state": best_state, "best_val_epoch": best_val_epoch,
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
    torch.save({"model_state": best_state, "epoch": best_val_epoch, "args": vars(args)}, best_model_path)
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
        )  # default lr/num_mini_epochs (1e-4, 10) -- same as the GNN variants, no CodeT5-specific
          # override justified yet (the paper doesn't report an adapted CodeT5 number to match)
        print(f"before_adaptation macro: {adapt_results['before_adaptation_macro']:.4f}")
        print(f"after_adaptation macro: {adapt_results['after_adaptation_macro']:.4f}")
        results["adaptation"] = adapt_results

    out_path = args.out or os.path.join(os.path.dirname(__file__), "..", "..", "notes", "results_codet5.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
