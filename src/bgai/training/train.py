"""Imitation training loop (plan Task 7).

    uv run python -m bgai.training.train --shards data/datasets/imitation \\
        --out data/checkpoints/imitation_v1 --epochs 3

Cluster-portable by construction: plain PyTorch, a config dataclass, no
hard-coded paths, device auto-selection (cuda > mps > cpu), and
checkpoint/resume so a run can move between the local box and a SLURM
node without code changes.

Loss = division-weighted cross-entropy over the legal candidates (the
policy) + MSE on the per-seat final-VP-share vector (the value), the
latter scaled by ``value_weight``, + (``aux_weight`` > 0) MSE on the aux
head's final-economy and rest-of-game VP-by-source targets. Value and aux
terms average over the seats present at each record's table.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from bgai.training.dataset import ImitationDataset, collate
from bgai.training.model import (
    ModelConfig,
    PolicyValueNet,
    aux_mse,
    masked_mse,
    model_config_from_checkpoint,
    seat_targets,
)
from bgai.training.rank_loss import ordering_stats, pairwise_rank_loss
from bgai.training.sampler import ShardBlockSampler
from bgai.training.vocab import ENCODING_VERSION, require_checkpoint_encoding


@dataclass(frozen=True)
class TrainConfig:
    shards: Path
    out: Path
    epochs: int = 3
    batch_size: int = 512
    lr: float = 3e-4
    weight_decay: float = 0.01
    value_weight: float = 0.5
    device: str = "auto"
    seed: int = 0
    num_workers: int = 0
    max_steps: int | None = None
    log_every: int = 50
    val_every_steps: int | None = None
    """Validate mid-epoch. At 39k steps/epoch on the population corpus,
    once-per-epoch validation is far too coarse to stop on."""
    early_stop_patience: int = 0
    """Stop after this many consecutive validations with no improvement in
    val loss. 0 disables early stopping."""
    shards_per_block: int = 4
    """Shards mixed together per sampling block; bounds resident memory."""
    resume: Path | None = None
    """Checkpoint to continue from (model + optimizer + step)."""
    allow_dirty_out: bool = False
    """Permit writing into a non-empty output directory. Off by default:
    metrics.jsonl appends and checkpoints overwrite, so reusing a directory
    silently mixes runs and destroys the previous one's weights."""
    value_simplex: bool = False
    """Softmax the value head over seats (see ModelConfig.value_simplex).
    Stored in the checkpoint config so agents rebuild the same head."""
    lr_schedule: str = "constant"
    """``constant`` (the original recipe) or ``cosine``: linear warmup over
    ``warmup_steps``, then cosine decay to ``LR_FLOOR`` x lr at ``max_steps``."""
    warmup_steps: int = 2000
    arch: dict | None = None
    """``ModelConfig`` overrides (torso, hidden, depth, ...) for the
    architecture sweep; ``value_simplex`` comes from its own field."""
    weight_power: float = 1.0
    """Exponent applied to the per-record strength weight at load time.
    The baked-in weights span only 0.6-1.0 (1.67x), so training imitates
    the average population player rather than a strong one -- and the
    agent measures at the 16th percentile of human play. Sharpening here
    avoids rebuilding a 2.5 GB shard set to change the weighting."""
    min_mover_mu: float | None = None
    """Train only on decisions whose mover's TrueSkill mu is at least this
    (unrated movers dropped). None keeps every record. Validation stays
    unfiltered so val loss is comparable across cuts."""
    mover_mu_center: float | None = None
    mover_mu_scale: float = 1.0
    train_fraction: float = 1.0
    """Train on this fraction of the training shards (whole shards, a fixed
    seeded choice; validation untouched) -- the data-scaling curve."""
    """Soft alternative to ``min_mover_mu``: every record's policy weight
    is multiplied by ``sigmoid((mu - center) / scale)``. A hard cut at
    mu 28 kept ~13% of the data and lost 5.8 VP to the cut at 26
    (overfitting); weighting keeps all of it while leaning toward
    strong movers. None leaves weights unchanged."""
    rank_weight: float = 0.0
    """Weight on the pairwise ranking term over the value vector. MSE
    optimises the share's magnitude; MCTS only uses the ordering, and the
    two diverge (share-MSE 0.00065 with 30% of pairs ordered backwards).
    Reported val loss deliberately excludes this term so it stays
    comparable across runs with different rank weights."""
    aux_weight: float = 0.0
    """Weight on the aux-head MSE. Above 0 the net gets an aux head with
    ``aux_vp_to_come`` (``ModelConfig``): final VP and towns per seat, plus
    rest-of-game VP from scoring tiles, town tiles and in total. The value
    target (final share) says who wins but not how much of the remaining VP
    comes from the round tiles or towns, nor when -- the bot's two largest
    measured VP deficits. 0 builds today's net and loss exactly."""


def pick_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def _losses(
    net: PolicyValueNet,
    batch: dict[str, torch.Tensor],
    value_weight: float,
    rank_weight: float = 0.0,
    aux_weight: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns ``(total, policy, value, logits, aux)``; ``aux`` is 0 for a
    net without an aux head.

    The value term is reported separately because the population corpus was
    gathered specifically to fix the value head's coverage (C5) -- a
    combined loss cannot answer whether that worked.

    ``rank_weight`` adds a pairwise ranking term over the seat vector.
    MSE on VP share optimises magnitude, but MCTS only uses the value to
    order positions, and the two come apart: share-MSE 0.00065 coexists
    with 30% of seat pairs ordered backwards. Default 0.0 keeps existing
    runs bit-identical.
    """
    inputs = (
        batch["hex_planes"], batch["globals"], batch["faction"],
        batch["candidates"], batch["cand_mask"],
    )
    if net.cfg.aux_head:
        logits, value, aux = net.forward_with_aux(*inputs)
    else:
        logits, value = net(*inputs)
        aux = None
    target, present = seat_targets(batch, value.shape[-1])
    # a final-economy-only (self-play) head matches the targets' leading blocks
    aux_loss = (
        aux_mse(aux, batch["aux"], present)
        if aux is not None
        else torch.zeros((), device=value.device)
    )
    per_sample = torch.nn.functional.cross_entropy(logits, batch["chosen"], reduction="none")
    weights = batch["weight"]
    policy_loss = (per_sample * weights).sum() / weights.sum().clamp(min=1e-6)
    value_loss = masked_mse(value, target, present)
    total = policy_loss + value_weight * value_loss
    if rank_weight:
        total = total + rank_weight * pairwise_rank_loss(value, target, seat_mask=present)
    if aux_weight:
        total = total + aux_weight * aux_loss
    return total, policy_loss, value_loss, logits, aux_loss


def _topk_correct(logits: torch.Tensor, chosen: torch.Tensor, k: int) -> int:
    k = min(k, logits.shape[1])
    return int((logits.topk(k, dim=-1).indices == chosen[:, None]).any(dim=-1).sum().item())


@torch.no_grad()
def evaluate(
    net: PolicyValueNet, loader: DataLoader, device: torch.device, value_weight: float,
    aux_weight: float = 0.0,
) -> dict[str, float]:
    net.eval()
    n = top1 = top3 = 0
    loss_sum = policy_sum = value_sum = aux_sum = 0.0
    winner = pairs_ok = pairs_tot = 0
    for batch in loader:
        batch = _to_device(batch, device)
        loss, policy_loss, value_loss, logits, aux_loss = _losses(
            net, batch, value_weight, aux_weight=aux_weight
        )
        bs = batch["chosen"].shape[0]
        n += bs
        loss_sum += loss.item() * bs
        policy_sum += policy_loss.item() * bs
        value_sum += value_loss.item() * bs
        aux_sum += aux_loss.item() * bs
        top1 += _topk_correct(logits, batch["chosen"], 1)
        top3 += _topk_correct(logits, batch["chosen"], 3)
        # ordering is what MCTS consumes; MSE alone cannot see it, and
        # rises by design once rank_weight is on
        _, value = net(
            batch["hex_planes"], batch["globals"], batch["faction"],
            batch["candidates"], batch["cand_mask"],
        )
        stats = ordering_stats(value, *seat_targets(batch, value.shape[-1]))
        winner += stats["winner_correct"]
        pairs_ok += stats["pairs_correct"]
        pairs_tot += stats["pairs_total"]
    net.train()
    if n == 0:
        nan = float("nan")
        return {
            "loss": nan, "policy": nan, "value": nan, "top1": nan, "top3": nan,
            "winner_top1": nan, "pairwise": nan, "n": 0,
            **({"aux": nan} if net.cfg.aux_head else {}),
        }
    return {
        "loss": loss_sum / n,
        "policy": policy_sum / n,
        "value": value_sum / n,
        **({"aux": aux_sum / n} if net.cfg.aux_head else {}),
        "top1": top1 / n,
        "top3": top3 / n,
        "winner_top1": winner / n,
        "pairwise": pairs_ok / max(pairs_tot, 1),
        "n": n,
    }


LR_SCHEDULES = ("constant", "cosine")
LR_FLOOR = 0.01


def lr_at(step: int, base: float, schedule: str, max_steps: int | None, warmup: int) -> float:
    """Learning rate for optimizer step ``step`` (0-based). A pure function of
    the step, so a resumed run lands on exactly the schedule it left."""
    if schedule == "constant":
        return base
    if schedule != "cosine":
        raise ValueError(f"unknown lr_schedule {schedule!r}; expected one of {LR_SCHEDULES}")
    if max_steps is None:
        raise ValueError("lr_schedule='cosine' needs max_steps (the decay horizon)")
    if step < warmup:
        return base * (step + 1) / (warmup + 1)
    progress = min(1.0, (step - warmup) / max(1, max_steps - warmup))
    return base * (LR_FLOOR + (1 - LR_FLOOR) * 0.5 * (1 + math.cos(math.pi * progress)))


def train(cfg: TrainConfig) -> dict[str, float]:
    lr_at(0, cfg.lr, cfg.lr_schedule, cfg.max_steps, cfg.warmup_steps)  # fail fast on bad config
    torch.manual_seed(cfg.seed)
    device = pick_device(cfg.device)
    cfg.out.mkdir(parents=True, exist_ok=True)
    existing = [p.name for p in cfg.out.iterdir()]
    if existing and not cfg.allow_dirty_out:
        raise ValueError(
            f"{cfg.out} is not empty ({', '.join(sorted(existing)[:5])}) -- "
            f"metrics.jsonl appends and checkpoints overwrite, so this would "
            f"mix runs and destroy the previous weights. Pick a fresh --out "
            f"or pass --allow-dirty-out."
        )
    metrics_path = cfg.out / "metrics.jsonl"

    train_ds = ImitationDataset(
        cfg.shards, "train", max_cached_shards=cfg.shards_per_block + 2,
        weight_power=cfg.weight_power, min_mover_mu=cfg.min_mover_mu,
        mover_mu_center=cfg.mover_mu_center, mover_mu_scale=cfg.mover_mu_scale,
        train_fraction=cfg.train_fraction,
    )
    val_ds = ImitationDataset(cfg.shards, "val", max_cached_shards=cfg.shards_per_block + 2)
    # block sampling rather than a global shuffle: see sampler module --
    # a global shuffle would miss the shard cache on nearly every access
    train_sampler = ShardBlockSampler(
        train_ds.index, shards_per_block=cfg.shards_per_block, seed=cfg.seed
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        sampler=train_sampler,
        collate_fn=collate,
        num_workers=cfg.num_workers,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False, collate_fn=collate,
        num_workers=cfg.num_workers,
    )

    resumed = None
    if cfg.resume is not None:
        resumed = torch.load(cfg.resume, map_location=device, weights_only=False)
        require_checkpoint_encoding(resumed.get("encoding_version"))
    # a resumed run keeps the architecture its weights were trained with
    # (an older checkpoint reads a narrower globals prefix)
    model_cfg = (
        model_config_from_checkpoint(resumed)
        if resumed is not None
        else ModelConfig(
            **(cfg.arch or {}), value_simplex=cfg.value_simplex,
            aux_head=cfg.aux_weight > 0, aux_vp_to_come=cfg.aux_weight > 0,
        )
    )
    net = PolicyValueNet(model_cfg).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    step = 0
    if resumed is not None:
        state = resumed
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        step = int(state.get("step", 0))
        print(f"resumed from {cfg.resume} at step {step:,}", flush=True)

    print(
        f"device={device} train={len(train_ds)} val={len(val_ds)} "
        f"params={sum(p.numel() for p in net.parameters()):,}",
        flush=True,
    )

    last: dict[str, float] = {}
    best_score = float("inf")
    stale = 0

    def validate() -> dict[str, float]:
        return evaluate(net, val_loader, device, cfg.value_weight, cfg.aux_weight)

    def selection_score(val: dict[str, float]) -> float:
        """Lower is better. With rank_weight on, val loss rises by design
        (the margin term widens correct gaps and so inflates value MSE),
        so selecting and stopping on it halts a run while the thing it
        optimises -- seat ordering -- is still improving. Select on
        ordering in that case."""
        return -val["pairwise"] if cfg.rank_weight else val["loss"]

    def checkpoint(val: dict[str, float], epoch: int, t0: float) -> dict[str, float]:
        """Validate-log-save. Returns the metrics row just written.

        Writes ``last.pt`` every time and ``best.pt`` only on improvement:
        saving one file unconditionally means the best weights are
        overwritten by whatever happens to validate last, so an early stop
        would keep the *worst* of its final validations.
        """
        row = {"epoch": epoch, "step": step, "secs": time.perf_counter() - t0,
               "lr": opt.param_groups[0]["lr"], **val}
        print(f"[val] {json.dumps(row)}", flush=True)
        with metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        blob = {
            "model": net.state_dict(),
            "optimizer": opt.state_dict(),
            "config": {
                **asdict(cfg), "shards": str(cfg.shards), "out": str(cfg.out),
                "model_config": asdict(net.cfg),
            },
            "encoding_version": ENCODING_VERSION,
            "step": step,
            "val": val,
        }
        torch.save(blob, cfg.out / "last.pt")
        if selection_score(val) < best_score:
            torch.save(blob, cfg.out / "best.pt")
        return row

    stop = False
    for epoch in range(cfg.epochs):
        train_sampler.set_epoch(epoch)
        t0 = time.perf_counter()
        for batch in train_loader:
            batch = _to_device(batch, device)
            loss, policy_loss, value_loss, logits, aux_loss = _losses(
                net, batch, cfg.value_weight, cfg.rank_weight, cfg.aux_weight
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            for group in opt.param_groups:
                group["lr"] = lr_at(step, cfg.lr, cfg.lr_schedule, cfg.max_steps, cfg.warmup_steps)
            opt.step()
            step += 1
            if step % cfg.log_every == 0:
                acc = _topk_correct(logits, batch["chosen"], 1) / batch["chosen"].shape[0]
                print(
                    f"epoch {epoch} step {step} loss {loss.item():.4f} "
                    f"policy {policy_loss.item():.4f} value {value_loss.item():.4f} "
                    f"batch_top1 {acc:.3f}"
                    + (f" aux {aux_loss.item():.4f}" if net.cfg.aux_head else ""),
                    flush=True,
                )
            if cfg.val_every_steps and step % cfg.val_every_steps == 0:
                last = checkpoint(validate(), epoch, t0)
                t0 = time.perf_counter()
                if selection_score(last) < best_score - 1e-4:
                    best_score, stale = selection_score(last), 0
                else:
                    stale += 1
                    if cfg.early_stop_patience and stale >= cfg.early_stop_patience:
                        print(
                            f"early stop: {stale} validations without improvement "
                            f"(best score {best_score:.4f}, "
                            f"{'pairwise' if cfg.rank_weight else 'loss'})",
                            flush=True,
                        )
                        stop = True
                        break
            if cfg.max_steps is not None and step >= cfg.max_steps:
                stop = True
                break
        if not cfg.val_every_steps:
            last = checkpoint(validate(), epoch, t0)
        if stop:
            break

    # A step-interval schedule leaves the trailing partial interval
    # unvalidated -- without this the final steps are trained and then
    # discarded, and `last.pt` lags the model that actually exists.
    if cfg.val_every_steps and last.get("step") != step:
        last = checkpoint(validate(), epoch, t0)
    return last


_ARCH_FLAGS = ("value_simplex", "aux_head", "aux_vp_to_come")


def parse_arch(text: str) -> dict:
    """``key=value,...`` -> ``ModelConfig`` overrides, typed by the field's default."""
    out: dict = {}
    for item in filter(None, (part.strip() for part in text.split(","))):
        key, _, raw = item.partition("=")
        field = ModelConfig.__dataclass_fields__.get(key)
        if field is None:
            raise ValueError(f"unknown ModelConfig field {key!r}")
        if key in _ARCH_FLAGS:
            raise ValueError(f"{key} has its own flag; not settable via --arch")
        out[key] = type(field.default)(raw)
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the imitation policy/value net.")
    parser.add_argument("--shards", type=Path, default=Path("data/datasets/imitation"))
    parser.add_argument("--out", type=Path, default=Path("data/checkpoints/imitation_v1"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val-every-steps", type=int, default=None)
    parser.add_argument("--early-stop-patience", type=int, default=0)
    parser.add_argument("--shards-per-block", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--allow-dirty-out", action="store_true")
    parser.add_argument("--rank-weight", type=float, default=0.0)
    parser.add_argument("--aux-weight", type=float, default=0.0,
                        help="MSE weight on the aux head (final economy + rest-of-game VP "
                             "by source); > 0 adds the head")
    parser.add_argument("--weight-power", type=float, default=1.0)
    parser.add_argument(
        "--min-mover-mu", type=float, default=None,
        help="train only on movers rated at least this TrueSkill mu",
    )
    parser.add_argument("--mover-mu-center", type=float, default=None,
                        help="weight each record by sigmoid((mover mu - center) / scale)")
    parser.add_argument("--mover-mu-scale", type=float, default=1.0)
    parser.add_argument("--train-fraction", type=float, default=1.0,
                        help="train on this fraction of training shards (data-scaling curve)")
    parser.add_argument("--value-simplex", action="store_true")
    parser.add_argument("--lr-schedule", choices=LR_SCHEDULES, default="constant")
    parser.add_argument("--warmup-steps", type=int, default=2000)
    parser.add_argument("--arch", default="", help="ModelConfig overrides: torso=hexgnn,depth=4")
    args = parser.parse_args(argv)
    train(
        TrainConfig(
            shards=args.shards,
            out=args.out,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            device=args.device,
            max_steps=args.max_steps,
            seed=args.seed,
            val_every_steps=args.val_every_steps,
            early_stop_patience=args.early_stop_patience,
            shards_per_block=args.shards_per_block,
            num_workers=args.num_workers,
            resume=args.resume,
            allow_dirty_out=args.allow_dirty_out,
            rank_weight=args.rank_weight,
            aux_weight=args.aux_weight,
            weight_power=args.weight_power,
            min_mover_mu=args.min_mover_mu,
            mover_mu_center=args.mover_mu_center,
            mover_mu_scale=args.mover_mu_scale,
            train_fraction=args.train_fraction,
            value_simplex=args.value_simplex,
            arch=parse_arch(args.arch),
            lr_schedule=args.lr_schedule,
            warmup_steps=args.warmup_steps,
        )
    )


if __name__ == "__main__":
    main()
