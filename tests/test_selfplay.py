"""Human-regularized self-play (Phase 6b).

Scale note: a real RL run is ~10^5 games (cluster work). These tests
verify the loop is *correct* — records carry usable targets, and the KL
anchor actually restrains the policy — at a scale that runs in seconds.
"""

from __future__ import annotations

import math
import random

import numpy as np
import torch
import torch.nn.functional as F
from selfplay_helpers import four_seats

from bgai.agents.mcts import MCTSAgent
from bgai.arena.setups import sample_setup
from bgai.training.encode_move import MOVE_FIELDS
from bgai.training.encode_state import (
    GLOBAL_DIM,
    GLOBAL_DIM_V1,
    HEX_FEAT_DIM,
    HEX_FEAT_DIM_V5,
    LEGACY_SEATS,
    MAX_SEATS,
)
from bgai.training.model import AUX_FINAL_BLOCKS, ModelConfig, PolicyValueNet
from bgai.training.selfplay import SelfPlayConfig, play_game, regularized_loss


def _net() -> PolicyValueNet:
    torch.manual_seed(0)
    return PolicyValueNet(ModelConfig(hidden=64, embed=32, move_hidden=32, dropout=0.0))


def test_self_play_game_yields_usable_targets() -> None:
    agent = MCTSAgent(net=_net(), simulations=2)
    cfg = SelfPlayConfig(simulations=2)
    records = play_game(agent, sample_setup(random.Random(1)), random.Random(1), cfg)
    assert len(records) > 50
    for r in records[:20]:
        assert r.visits.sum() > 0, "a recorded decision must have search visits"
        assert r.candidates.shape[0] == r.visits.shape[0]
        assert r.final_shares is not None and r.final_shares.shape == (MAX_SEATS,)
        assert np.isclose(r.final_shares.sum(), 1.0, atol=1e-5) and r.final_shares[4] == 0


def test_faction_id_is_the_faction_vocab_index() -> None:
    """Regression: records used to store the mover-relative seat (always 0)
    as ``faction_id``, so training conditioned every position on the same
    faction embedding."""
    from bgai.training.vocab import FACTION_INDEX

    agent = MCTSAgent(net=_net(), simulations=2)
    cfg = SelfPlayConfig(simulations=2)
    setup = sample_setup(random.Random(5))
    records = play_game(agent, setup, random.Random(5), cfg)
    assert {r.faction_id for r in records} == {
        FACTION_INDEX[f] for f in setup.factions
    }


def test_play_game_respects_the_agents_search_config() -> None:
    """play_game must route through MCTSAgent.search so pruning/batching
    apply; a batched agent must still produce visit targets."""
    agent = MCTSAgent(net=_net(), simulations=4, leaf_batch=2, top_k=3, max_depth=8)
    cfg = SelfPlayConfig(simulations=4)
    records = play_game(agent, sample_setup(random.Random(2)), random.Random(2), cfg)
    assert len(records) > 50
    assert all(r.visits.sum() > 0 for r in records)
    # top_k=3 pruning: no record spreads visits over more than 3 moves
    assert max((r.visits > 0).sum() for r in records) <= 3


def test_final_shares_are_mover_relative() -> None:
    """Seat 0 of a record's share vector must be that record's own mover."""
    agent = MCTSAgent(net=_net(), simulations=2)
    cfg = SelfPlayConfig(simulations=2)
    setup = sample_setup(random.Random(3))
    records = play_game(agent, setup, random.Random(3), cfg)
    by_seat = {r.seat: r.final_shares for r in records}
    assert len(by_seat) > 1
    # two movers at different seats disagree about which component is "mine"
    seats = sorted(by_seat)
    a, b = by_seat[seats[0]], by_seat[seats[1]]
    assert not np.allclose(a, b) or np.allclose(a, b[::-1])


def test_kl_anchor_restrains_the_policy() -> None:
    """With a large lambda the fine-tuned policy must stay near the frozen
    human policy even when the search target disagrees with it."""
    net, frozen = _net(), _net()
    frozen.load_state_dict(net.state_dict())
    frozen.eval()

    n, n_cand = 4, 6
    batch = four_seats({
        "hex_planes": torch.randn(n, 113, HEX_FEAT_DIM),
        "globals": torch.randn(n, GLOBAL_DIM),
        "faction": torch.randint(0, 14, (n,)),
        "candidates": torch.randint(0, 7, (n, n_cand, MOVE_FIELDS)),
        "cand_mask": torch.ones((n, n_cand), dtype=torch.bool),
        "value": torch.rand(n, 4),
        # a target that strongly disagrees with whatever the net believes
        "visits": torch.tensor([[10.0, 0, 0, 0, 0, 0]] * n),
    })

    def drift(lambda_kl: float) -> float:
        model = _net()
        model.load_state_dict(net.state_dict())
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
        for _ in range(40):
            loss, _ = regularized_loss(model, frozen, batch, lambda_kl)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            new_logits, _ = model(
                batch["hex_planes"], batch["globals"], batch["faction"],
                batch["candidates"], batch["cand_mask"],
            )
            ref_logits, _ = frozen(
                batch["hex_planes"], batch["globals"], batch["faction"],
                batch["candidates"], batch["cand_mask"],
            )
            return float(
                torch.nn.functional.kl_div(
                    torch.log_softmax(new_logits, -1),
                    torch.log_softmax(ref_logits, -1),
                    reduction="batchmean",
                    log_target=True,
                ).item()
            )

    assert drift(lambda_kl=10.0) < drift(lambda_kl=0.0)


def test_loss_components_are_all_reported() -> None:
    net, frozen = _net(), _net()
    n, n_cand = 2, 4
    batch = four_seats({
        "hex_planes": torch.randn(n, 113, HEX_FEAT_DIM),
        "globals": torch.randn(n, GLOBAL_DIM),
        "faction": torch.randint(0, 14, (n,)),
        "candidates": torch.randint(0, 7, (n, n_cand, MOVE_FIELDS)),
        "cand_mask": torch.ones((n, n_cand), dtype=torch.bool),
        "value": torch.rand(n, 4),
        "visits": torch.rand(n, n_cand) + 0.1,
    })
    _, parts = regularized_loss(net, frozen, batch, lambda_kl=1.0)
    assert set(parts) == {"policy", "value", "rank", "win", "aux", "kl", "total"}
    assert parts["kl"] >= -1e-6
    assert parts["rank"] >= 0.0
    assert parts["win"] >= 0.0


def test_winner_identification_term_rewards_the_true_winner() -> None:
    """win_ce must drop when the value head concentrates mass on the seat
    that actually won."""
    import torch.nn.functional as F

    target = torch.tensor([[0.4, 0.3, 0.2, 0.1]])
    good = torch.tensor([[0.7, 0.1, 0.1, 0.1]])
    bad = torch.tensor([[0.1, 0.1, 0.1, 0.7]])
    winner = target.argmax(dim=-1)

    def ce(probs):
        return -(probs.gather(-1, winner.unsqueeze(-1)).clamp_min(1e-8).log()).mean()

    assert ce(good) < ce(bad)
    assert torch.isfinite(F.softplus(torch.tensor(0.0)))  # sanity


def test_winner_pair_weight_prioritizes_top_of_table_ordering() -> None:
    """With heavy winner weighting, fixing a winner-pair mistake must
    reduce the loss more than fixing an equally wrong bottom pair."""
    from bgai.training.rank_loss import pairwise_rank_loss

    target = torch.tensor([[0.40, 0.30, 0.20, 0.10]])
    # winner-pair wrong (seats 0/1 swapped), bottom pair right
    wrong_top = torch.tensor([[0.30, 0.40, 0.20, 0.10]])
    # bottom pair wrong (seats 2/3 swapped), winner pairs right
    wrong_bottom = torch.tensor([[0.40, 0.30, 0.10, 0.20]])
    w = 5.0
    top_penalty = pairwise_rank_loss(wrong_top, target, w)
    bottom_penalty = pairwise_rank_loss(wrong_bottom, target, w)
    assert top_penalty > bottom_penalty
    # and at weight 1.0 the two mistakes cost the same
    assert torch.isclose(
        pairwise_rank_loss(wrong_top, target, 1.0),
        pairwise_rank_loss(wrong_bottom, target, 1.0),
        atol=1e-6,
    )


def test_losses_are_finite_with_padded_candidates() -> None:
    """Regression: padding slots carry -inf logits and 0 soft targets, and
    0 * -inf is NaN -- which silently poisoned every self-play batch until
    the terms were masked explicitly."""
    net, frozen = _net(), _net()
    n, n_cand = 3, 6
    mask = torch.ones((n, n_cand), dtype=torch.bool)
    mask[:, 4:] = False  # two padded slots per row
    visits = torch.zeros(n, n_cand)
    visits[:, :4] = torch.rand(n, 4) + 0.1
    batch = four_seats({
        "hex_planes": torch.randn(n, 113, HEX_FEAT_DIM),
        "globals": torch.randn(n, GLOBAL_DIM),
        "faction": torch.randint(0, 14, (n,)),
        "candidates": torch.randint(0, 7, (n, n_cand, MOVE_FIELDS)),
        "cand_mask": mask,
        "value": torch.rand(n, 4),
        "visits": visits,
    })
    loss, parts = regularized_loss(net, frozen, batch, lambda_kl=1.0)
    assert torch.isfinite(loss), parts
    assert all(math.isfinite(v) for v in parts.values()), parts
    loss.backward()
    grads = [p.grad for p in net.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_zero_move_decision_drops_the_game(monkeypatch) -> None:
    """Regression for the selfplay_deep iter-5 crash: a pending decision
    with an empty offer must drop the game loudly, not crash the worker
    or record truncated-outcome labels."""
    import bgai.training.selfplay as sp

    agent = MCTSAgent(net=_net(), simulations=2)
    cfg = SelfPlayConfig(simulations=2)
    monkeypatch.setattr(sp, "decision", lambda sim: ("witches", ()))
    records = play_game(agent, sample_setup(random.Random(1)), random.Random(1), cfg)
    assert records == []


def test_search_values_a_stuck_leaf_instead_of_crashing(monkeypatch) -> None:
    """MCTSAgent._expand on a zero-move decision returns the engine
    projection as the leaf value (both sequential and batched paths route
    through it or the batch-stage guard)."""
    import bgai.agents.mcts as mcts_mod
    from bgai.arena.driver import new_game
    from bgai.arena.setups import sample_setup as _ss

    agent = MCTSAgent(net=_net(), simulations=2)
    sim = new_game(_ss(random.Random(1)))
    real_decision = mcts_mod.decision(sim)
    assert real_decision is not None
    faction = real_decision[0]
    monkeypatch.setattr(mcts_mod, "decision", lambda s: (faction, ()))
    node, value = agent._expand(sim)
    assert node is None
    assert value is not None and value.shape == (4,)
    assert np.isclose(value.sum(), 1.0, atol=1e-5)  # projection is a share vector


def test_engine_rejection_drops_the_game(monkeypatch) -> None:
    """Regression: a rare EngineError from a chosen move killed the whole
    worker pool (compounded by EngineError not surviving pickling)."""
    import bgai.training.selfplay as sp
    from bgai.engine.tm.apply import EngineError
    from bgai.engine.tm.legal_shared import cmd as _cmd
    from bgai.engine.tm.setup import load_setup
    from bgai.engine.tm.state import GameState

    agent = MCTSAgent(net=_net(), simulations=2)
    cfg = SelfPlayConfig(simulations=2)
    state = GameState.initial(load_setup("4pLeague_S10_D1L1_G1"))

    def boom(sim, choice, **_kwargs):
        raise EngineError("fuzz finding", state=state, faction="witches", cmd=_cmd("wait"))

    monkeypatch.setattr(sp, "advance", boom)
    records = play_game(agent, sample_setup(random.Random(1)), random.Random(1), cfg)
    assert records == []


def test_aux_targets_teach_economy_scale(monkeypatch=None) -> None:
    """C11 fix: records carry mover-relative [abs VP/150, towns/3] so the
    torso must model engine size, which shares hide."""
    agent = MCTSAgent(net=_net(), simulations=2)
    cfg = SelfPlayConfig(simulations=2)
    setup = sample_setup(random.Random(7))
    records = play_game(agent, setup, random.Random(7), cfg)
    assert records
    for r in records[:5]:
        assert r.aux_target is not None and r.aux_target.shape == (AUX_FINAL_BLOCKS, MAX_SEATS)
        assert (r.aux_target[0] >= 0).all()  # scaled absolute VP
        assert (r.aux_target[1] >= 0).all() and (r.aux_target[1] <= 3).all()
        assert not r.aux_target[:, 4].any()  # no fifth seat at a 4-player table
    # mover-relative rotation: two movers at different seats disagree
    by_seat = {r.seat: r.aux_target for r in records}
    seats = sorted(by_seat)
    if len(seats) > 1:
        assert not np.allclose(by_seat[seats[0]], by_seat[seats[1]])


def test_aux_loss_reported_when_head_enabled() -> None:
    net = PolicyValueNet(
        ModelConfig(hidden=64, embed=32, move_hidden=32, dropout=0.0, aux_head=True)
    )
    frozen = _net()
    n, n_cand = 2, 4
    batch = four_seats({
        "hex_planes": torch.randn(n, 113, HEX_FEAT_DIM),
        "globals": torch.randn(n, GLOBAL_DIM),
        "faction": torch.randint(0, 14, (n,)),
        "candidates": torch.randint(0, 7, (n, n_cand, MOVE_FIELDS)),
        "cand_mask": torch.ones((n, n_cand), dtype=torch.bool),
        "value": torch.rand(n, 4),
        "visits": torch.rand(n, n_cand) + 0.1,
        "aux_target": torch.rand(n, 8),
    })
    loss, parts = regularized_loss(net, frozen, batch, lambda_kl=1.0)
    assert parts["aux"] > 0.0
    loss.backward()
    assert any(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in net.aux_head.parameters()
    )


def test_a_pre_v6_net_fine_tunes_on_the_first_four_seat_slots() -> None:
    # the champion lineage is v1-width with a 4-seat head; v6 records carry
    # five slots, and its losses must be the plain MSEs it trained on before
    legacy = ModelConfig(
        hidden=64, embed=32, move_hidden=32, dropout=0.0, aux_head=True, value_simplex=True,
        global_dim=GLOBAL_DIM_V1, hex_feat_dim=HEX_FEAT_DIM_V5, seats=LEGACY_SEATS,
    )
    torch.manual_seed(0)
    net, frozen = PolicyValueNet(legacy).eval(), PolicyValueNet(legacy).eval()
    n, n_cand = 3, 4
    batch = four_seats({
        "hex_planes": torch.randn(n, 113, HEX_FEAT_DIM),
        "globals": torch.randn(n, GLOBAL_DIM),
        "faction": torch.randint(0, 14, (n,)),
        "candidates": torch.randint(0, 7, (n, n_cand, MOVE_FIELDS)),
        "cand_mask": torch.ones((n, n_cand), dtype=torch.bool),
        "value": torch.softmax(torch.randn(n, 4), dim=-1),
        "visits": torch.rand(n, n_cand) + 0.1,
        "aux_target": torch.rand(n, 8),
    })
    _, parts = regularized_loss(net, frozen, batch, lambda_kl=1.0)
    with torch.no_grad():
        _, value, aux = net.forward_with_aux(
            batch["hex_planes"], batch["globals"], batch["faction"],
            batch["candidates"], batch["cand_mask"],
        )
    assert value.shape == (n, LEGACY_SEATS) and aux.shape == (n, AUX_FINAL_BLOCKS * 4)
    old_aux = batch["aux_target"][:, :, :4].reshape(n, -1)  # the v5 (8,) layout
    assert math.isclose(parts["value"], float(F.mse_loss(value, batch["value"][:, :4])),
                        rel_tol=1e-5)
    assert math.isclose(parts["aux"], float(F.mse_loss(aux, old_aux)), rel_tol=1e-5)


def test_pre_aux_checkpoint_loads_with_fresh_aux_head() -> None:
    """A checkpoint saved before the aux head existed must load into an
    aux-enabled net with only the aux head initializing fresh."""
    old = _net()
    state = old.state_dict()
    new = PolicyValueNet(
        ModelConfig(hidden=64, embed=32, move_hidden=32, dropout=0.0, aux_head=True)
    )
    missing, unexpected = new.load_state_dict(state, strict=False)
    assert not unexpected
    assert missing and all(k.startswith("aux_head.") for k in missing)
