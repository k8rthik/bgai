"""Value head on the simplex.

The value target is a 4-seat share vector summing to 1, but the head is
a bare Linear(...,4) emitting unconstrained reals -- MSE was the only
thing holding it near share space. Adding the ranking loss removed that
implicit constraint and value MSE rose 128x, which also invalidates
MCTS: _select falls back to q=0.25 and weighs c_puct against Q on the
assumption that values live in share space.

Softmax makes the constraint explicit. It is monotone, so it preserves
the ordering the ranking loss buys.
"""

from __future__ import annotations

import pytest
import torch
from selfplay_helpers import four_seats

from bgai.training.encode_move import MOVE_FIELDS
from bgai.training.encode_state import (
    GLOBAL_DIM,
    HEX_FEAT_DIM,
    LEGACY_SEATS,
    MAX_SEATS,
    PLAYER_COUNTS,
    SEAT_MASK,
)
from bgai.training.model import ModelConfig, PolicyValueNet
from bgai.training.train import _losses


def _net(**kw) -> PolicyValueNet:
    torch.manual_seed(0)
    return PolicyValueNet(ModelConfig(**kw)).eval()


def _forward(net, seats: int = 4):
    b = 3
    globals_ = torch.rand(b, GLOBAL_DIM, generator=torch.Generator().manual_seed(1))
    globals_[:, SEAT_MASK : SEAT_MASK + MAX_SEATS] = 0.0
    globals_[:, SEAT_MASK : SEAT_MASK + seats] = 1.0
    return net(
        torch.zeros(b, 113, HEX_FEAT_DIM),
        globals_,
        torch.zeros(b, dtype=torch.long),
        torch.zeros(b, 5, 12, dtype=torch.long),
        torch.ones(b, 5, dtype=torch.bool),
    )[1]


def test_simplex_head_sums_to_one_and_is_nonnegative() -> None:
    v = _forward(_net(value_simplex=True))
    assert torch.allclose(v.sum(dim=-1), torch.ones(v.shape[0]), atol=1e-5)
    assert (v >= 0).all()


def test_default_stays_unconstrained_for_existing_checkpoints() -> None:
    v = _forward(_net())
    assert not torch.allclose(v.sum(dim=-1), torch.ones(v.shape[0]), atol=1e-3)


@pytest.mark.parametrize("seats", PLAYER_COUNTS)
def test_simplex_head_sums_to_one_over_the_seats_present(seats: int) -> None:
    v = _forward(_net(value_simplex=True), seats)
    assert v.shape == (3, MAX_SEATS)
    torch.testing.assert_close(v[:, :seats].sum(-1), torch.ones(3))
    assert (v[:, :seats] > 0).all() and (v[:, seats:] == 0).all()


@pytest.mark.parametrize("seats", PLAYER_COUNTS)
def test_unconstrained_head_zeroes_the_empty_slots(seats: int) -> None:
    v = _forward(_net(), seats)
    assert (v[:, seats:] == 0).all() and (v[:, :seats] != 0).all()


def test_legacy_head_has_four_unmasked_outputs() -> None:
    v = _forward(_net(seats=LEGACY_SEATS, value_simplex=True), seats=2)
    assert v.shape == (3, LEGACY_SEATS) and (v > 0).all()
    torch.testing.assert_close(v.sum(-1), torch.ones(3))


def test_softmax_preserves_ordering() -> None:
    """The whole point: bounding the scale must not undo the ranking."""
    logits = torch.tensor([[2.0, -1.0, 0.5, 3.0], [0.0, 1.0, -2.0, 0.25]])
    shares = torch.softmax(logits, dim=-1)
    assert torch.equal(logits.argsort(dim=-1), shares.argsort(dim=-1))


def test_config_is_recovered_from_a_checkpoint() -> None:
    """Five call sites rebuild the net from a checkpoint. If any drops
    value_simplex, it loads simplex-trained weights and runs them without
    the softmax -- silently wrong values, not a crash."""
    from bgai.training.model import model_config_from_checkpoint

    assert model_config_from_checkpoint({"config": {"value_simplex": True}}).value_simplex
    assert not model_config_from_checkpoint({"config": {"value_simplex": False}}).value_simplex
    # checkpoints predating the flag must keep the old behaviour
    assert not model_config_from_checkpoint({"config": {}}).value_simplex
    assert not model_config_from_checkpoint({}).value_simplex


def test_a_five_seat_head_trains_on_four_player_tables_as_the_four_seat_head_did() -> None:
    cfg = {"hidden": 64, "embed": 32, "move_hidden": 32, "dropout": 0.0, "value_simplex": True}
    four, five = _net(**cfg, seats=LEGACY_SEATS), _net(**cfg)
    wide = five.state_dict()
    for key, tensor in four.state_dict().items():
        if wide[key].shape == tensor.shape:
            wide[key] = tensor
        else:  # value_head.2: the fifth output row is new
            wide[key][: len(tensor)] = tensor
    five.load_state_dict(wide)
    torch.manual_seed(2)
    n, k = 6, 5
    batch = four_seats({
        "hex_planes": torch.rand(n, 113, HEX_FEAT_DIM), "globals": torch.rand(n, GLOBAL_DIM),
        "faction": torch.randint(0, 14, (n,)),
        "candidates": torch.randint(0, 7, (n, k, MOVE_FIELDS)),
        "cand_mask": torch.ones(n, k, dtype=torch.bool), "chosen": torch.randint(0, k, (n,)),
        "weight": torch.ones(n), "value": torch.softmax(torch.randn(n, 4), dim=-1),
    })
    opts = [torch.optim.AdamW(net.parameters(), lr=1e-2) for net in (four, five)]
    for _ in range(4):
        losses = []
        for net, opt in zip((four, five), opts, strict=True):
            total = _losses(net.train(), batch, value_weight=0.5, rank_weight=1.0)[0]
            opt.zero_grad()
            total.backward()
            opt.step()
            losses.append(total.detach())
        assert torch.equal(*losses)
    inputs = [batch[key] for key in ("hex_planes", "globals", "faction", "candidates", "cand_mask")]
    with torch.no_grad():
        v4, v5 = four.eval()(*inputs)[1], five.eval()(*inputs)[1]
    assert torch.equal(v4, v5[:, :4]) and (v5[:, 4] == 0).all()
