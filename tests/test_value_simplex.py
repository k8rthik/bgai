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

from bgai.training.encode_state import (
    GLOBAL_DIM,
    HEX_FEAT_DIM,
    LEGACY_SEATS,
    MAX_SEATS,
    PLAYER_COUNTS,
    SEAT_MASK,
)
from bgai.training.model import ModelConfig, PolicyValueNet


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
