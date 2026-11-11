"""Faction-conditioned policy/value net (plan Task 6).

Candidate scoring, not a fixed action space: the torso embeds the state
(hex planes + globals + faction embedding) into a single vector, a small
MLP embeds each legal candidate's field ids, and the policy logit for a
candidate is their dot product. Masked positions get -inf before the
softmax, so the policy is defined over exactly the moves the engine
offered -- legality is structural, never learned.

The value head predicts each of the 4 mover-relative seats' share of the
table's final VP (master plan: 4-player value vector, not a scalar).

The optional aux head (``ModelConfig.aux_head``) trains the torso on
economy scale; its output layout is ``AUX_FINAL_DIM`` final-economy
outputs, then (``aux_vp_to_come``) the rest-of-game VP-by-source block.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from bgai.training.encode_move import MOVE_FIELDS
from bgai.training.encode_state import (
    GLOBAL_DIM,
    GLOBAL_DIM_V1,
    HEX_FEAT_DIM,
    HEX_FEAT_DIM_V5,
)
from bgai.training.torsos import build_torso, mlp_torso
from bgai.training.vocab import FACTION_NAMES, HEXES

# Every move field's id space (max id + 1); fields share one embedding
# table with per-field offsets, so a "loc" id can never collide with a
# "tile" id.
_FIELD_SIZES = (32, 128, 128, 8, 64, 8, 16, 8, 8, 8, 32, 32)
assert len(_FIELD_SIZES) == MOVE_FIELDS

AUX_FINAL_DIM = 8
"""Aux outputs every aux head has: 4 seats x final VP / 150, then 4 seats x
final town count / 3 (mover-relative). ``MCTSAgent.vp_weight`` reads [:4]."""
AUX_DIM_WITH_TO_COME = AUX_FINAL_DIM + 4 * 3
"""``aux_vp_to_come`` adds 3 blocks of 4 seats: score-tile, town, total VP to come."""


def final_economy_target(vps: np.ndarray, towns: np.ndarray) -> np.ndarray:
    """The first ``AUX_FINAL_DIM`` aux targets from mover-relative final VP
    and town counts."""
    return np.concatenate([vps / 150.0, towns / 3.0]).astype(np.float32)


@dataclass(frozen=True)
class ModelConfig:
    hidden: int = 1024
    embed: int = 256
    move_hidden: int = 256
    faction_embed: int = 32
    field_embed: int = 24
    dropout: float = 0.1
    aux_head: bool = False
    """Auxiliary economy-trajectory head (2026-08-15, C11 fix): predicts
    per-seat [final absolute VP / 150, final town count / 3] from the
    state embedding. Share targets are scale-blind -- a 100-VP and a
    140-VP win have the same share -- so nothing in the value loss ever
    asked the torso to model how BIG the engine being built will get.
    C11's diagnosis (cult-hoarding, town deficit, no surplus economy)
    is that blindness. Only training reads this head; ``forward`` and
    every search/checkpoint consumer are untouched."""
    aux_vp_to_come: bool = False
    """Widen the aux head from ``AUX_FINAL_DIM`` to ``AUX_DIM_WITH_TO_COME``
    outputs: after the 8 final-economy outputs, per seat the rest-of-game
    VP from round scoring tiles, from town tiles, and in total
    (``vp_to_come.SOURCES`` / ``VP_TO_COME_SCALE``). Only imitation data
    carries those targets (the corpus replay attributes VP by source;
    self-play games do not), so self-play trains the first 8 outputs and
    imitation trains all 20. Needs ``aux_head``."""
    torso: str = "mlp"
    """State torso (``torsos.TORSOS``). ``mlp`` is the original; the others
    are the 2026-10 architecture sweep's candidates."""
    depth: int = 2
    """Residual blocks (``resmlp``) or message-passing / attention layers
    (``hexgnn``/``hexformer``/``hybrid``). Ignored by ``mlp``, whose two
    layers are fixed."""
    hex_dim: int = 64
    """Per-hex token width for ``hexgnn``/``hexformer``/``hybrid``."""
    hex_summary: int = 128
    """Width of the ``hybrid`` graph summary appended to the mlp's input."""
    heads: int = 4
    """Attention heads for ``hexformer``."""
    value_simplex: bool = False
    """Softmax the value head over the 4 seats.

    The target is a share vector summing to 1, but the head is a bare
    Linear(...,4): MSE was the only thing keeping its output near share
    space, so adding the ranking loss inflated value MSE 128x. That also
    breaks MCTS, whose _select falls back to q=0.25 and weighs c_puct
    against Q assuming share-space magnitudes.

    Softmax is monotone, so it bounds the scale without undoing the
    ordering the ranking loss buys. Off by default: applying it to a net
    trained without it would flatten near-uniform outputs, so it belongs
    to runs trained (or fine-tuned) with it on."""
    global_dim: int = GLOBAL_DIM
    """Leading entries of the encoded ``globals`` vector the net reads.

    Encodings only append to ``globals``, so a net trained on an older,
    narrower encoding still runs on today's by reading its prefix. A
    checkpoint saved before this field existed restores as
    ``GLOBAL_DIM_V1`` (``model_config_from_checkpoint``); a fresh config
    reads the whole current vector."""
    hex_feat_dim: int = HEX_FEAT_DIM
    """Leading columns of each encoded hex-plane row the net reads.

    Encoding v6 appends the fifth seat's owner column to every row, so a
    net trained on 17-column rows reads their prefix, the way ``global_dim``
    reads the globals'. Every torso honours it. A checkpoint saved before
    this field existed restores as ``HEX_FEAT_DIM_V5``."""


class PolicyValueNet(nn.Module):
    def __init__(self, cfg: ModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or ModelConfig()
        c = self.cfg
        if not 0 < c.global_dim <= GLOBAL_DIM:
            raise ValueError(f"global_dim {c.global_dim} outside 1..{GLOBAL_DIM}")
        if not HEX_FEAT_DIM_V5 <= c.hex_feat_dim <= HEX_FEAT_DIM:
            raise ValueError(
                f"hex_feat_dim {c.hex_feat_dim} outside {HEX_FEAT_DIM_V5}..{HEX_FEAT_DIM}"
            )
        state_dim = len(HEXES) * c.hex_feat_dim + c.global_dim + c.faction_embed

        self.faction_embed = nn.Embedding(len(FACTION_NAMES), c.faction_embed)
        if c.torso != "mlp":
            self.torso = build_torso(c, state_dim)
        else:
            self.torso = mlp_torso(c, state_dim)

        offsets = torch.tensor(
            [sum(_FIELD_SIZES[:i]) for i in range(MOVE_FIELDS)], dtype=torch.long
        )
        self.register_buffer("field_offsets", offsets)
        self.field_embed = nn.Embedding(sum(_FIELD_SIZES), c.field_embed)
        self.move_mlp = nn.Sequential(
            nn.Linear(MOVE_FIELDS * c.field_embed, c.move_hidden),
            nn.LayerNorm(c.move_hidden),
            nn.SiLU(),
            nn.Linear(c.move_hidden, c.embed),
        )
        self.value_head = nn.Sequential(
            nn.Linear(c.embed, c.move_hidden), nn.SiLU(), nn.Linear(c.move_hidden, 4)
        )
        if c.aux_vp_to_come and not c.aux_head:
            raise ValueError("aux_vp_to_come needs aux_head")
        if c.aux_head:
            aux_dim = AUX_DIM_WITH_TO_COME if c.aux_vp_to_come else AUX_FINAL_DIM
            self.aux_head = nn.Sequential(
                nn.Linear(c.embed, c.move_hidden), nn.SiLU(), nn.Linear(c.move_hidden, aux_dim)
            )
        self.logit_scale = nn.Parameter(torch.tensor(1.0 / (c.embed**0.5)))

    def state_embedding(
        self, hex_planes: torch.Tensor, globals_: torch.Tensor, faction: torch.Tensor
    ) -> torch.Tensor:
        faction_vec = self.faction_embed(faction)
        # contiguous: a strided slice takes another matmul path, and a
        # 17-column net's outputs would drift in the last bits
        hex_planes = hex_planes[..., : self.cfg.hex_feat_dim].contiguous()
        globals_ = globals_[..., : self.cfg.global_dim]
        if self.cfg.torso != "mlp":
            return self.torso(hex_planes, globals_, faction_vec)
        flat = hex_planes.flatten(start_dim=1)
        return self.torso(torch.cat([flat, globals_, faction_vec], dim=-1))

    def move_embedding(self, candidates: torch.Tensor) -> torch.Tensor:
        ids = candidates.clamp(min=0) + self.field_offsets
        emb = self.field_embed(ids).flatten(start_dim=-2)
        return self.move_mlp(emb)

    def forward(
        self,
        hex_planes: torch.Tensor,
        globals_: torch.Tensor,
        faction: torch.Tensor,
        candidates: torch.Tensor,
        cand_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        state = self.state_embedding(hex_planes, globals_, faction)
        moves = self.move_embedding(candidates)
        logits = torch.einsum("be,bce->bc", state, moves) * self.logit_scale
        logits = logits.masked_fill(~cand_mask, float("-inf"))
        value = self.value_head(state)
        if self.cfg.value_simplex:
            value = value.softmax(dim=-1)
        return logits, value

    def forward_with_aux(
        self,
        hex_planes: torch.Tensor,
        globals_: torch.Tensor,
        faction: torch.Tensor,
        candidates: torch.Tensor,
        cand_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """``forward`` plus the auxiliary economy predictions (training,
        and search with ``MCTSAgent.vp_weight``)."""
        state = self.state_embedding(hex_planes, globals_, faction)
        moves = self.move_embedding(candidates)
        logits = torch.einsum("be,bce->bc", state, moves) * self.logit_scale
        logits = logits.masked_fill(~cand_mask, float("-inf"))
        value = self.value_head(state)
        if self.cfg.value_simplex:
            value = value.softmax(dim=-1)
        aux = self.aux_head(state) if self.cfg.aux_head else None
        return logits, value, aux


def model_config_from_checkpoint(checkpoint: dict) -> ModelConfig:
    """Rebuild the architecture a checkpoint was trained with.

    ``config["model_config"]`` (the full ``ModelConfig`` as a dict) pins
    every size. Checkpoints written before it existed carry only the two
    flags and get the default sizes -- which is what they were trained at.
    The ``value_simplex``/``aux_head`` flags still win when both are
    present, so a hand-edited flag cannot disagree with the dict silently:
    loading simplex-trained weights into an unconstrained head produces
    plausible-looking wrong values rather than an error.

    A checkpoint whose stored config has no ``global_dim`` predates
    encoding v2 and was trained on the v1 globals width; one with no
    ``hex_feat_dim`` predates v6 and was trained on 17-column hex rows.
    """
    stored = (checkpoint or {}).get("config") or {}
    arch = stored.get("model_config") or {}
    if not isinstance(arch, dict):
        raise ValueError("checkpoint config['model_config'] must be a dict")
    known = {k: v for k, v in arch.items() if k in ModelConfig.__dataclass_fields__}
    return ModelConfig(
        **{
            "global_dim": GLOBAL_DIM_V1,
            "hex_feat_dim": HEX_FEAT_DIM_V5,
            **known,
            "value_simplex": bool(stored.get("value_simplex", known.get("value_simplex", False))),
            "aux_head": bool(stored.get("aux_head", known.get("aux_head", False))),
        }
    )
