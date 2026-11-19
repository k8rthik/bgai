"""RolloutAgent: candidates judged by full-game policy rollouts."""

from __future__ import annotations

import random
from pathlib import Path

import pytest
import torch

from bgai.agents import rollout
from bgai.agents.rollout import RolloutAgent
from bgai.arena.driver import SimState, advance, decision, new_game
from bgai.arena.run import _build_agents
from bgai.arena.series import table_setup_rng
from bgai.arena.setups import sample_setup
from bgai.data.ledger_parser import ParsedCommand
from bgai.engine.tm.legal_shared import cmd
from bgai.training.model import ModelConfig, PolicyValueNet
from bgai.training.vocab import ENCODING_VERSION

NET = ModelConfig(hidden=64, embed=32, move_hidden=32, dropout=0.0, aux_head=True)


@pytest.fixture(scope="module")
def net() -> PolicyValueNet:
    torch.manual_seed(0)
    return PolicyValueNet(NET)


@pytest.fixture(scope="module")
def ckpt(net, tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("ckpt") / "tiny.pt"
    torch.save(
        {"model": net.state_dict(), "encoding_version": ENCODING_VERSION,
         "config": {"model_config": NET.__dict__}},
        path,
    )
    return path


@pytest.fixture(scope="module")
def trail(net) -> list[SimState]:
    """Every decision point of one argmax-policy game, in order."""
    sim = new_game(sample_setup(table_setup_rng(0, 0)))
    player = rollout.PriorPlayer(RolloutAgent(net=net)._policy, 0.0, 0)
    trail = []
    while (pending := decision(sim)) is not None:
        trail.append(sim)
        sim = advance(sim, player.choose_sim(sim, *pending, random.Random(0)), current=pending)
    return trail


@pytest.fixture(scope="module")
def late_game(trail) -> SimState:
    """A decision with 3+ moves near the end, so real rollouts are short."""
    return [s for s in trail if len(decision(s)[1]) >= 3][-3]


@pytest.fixture(scope="module")
def wide(trail) -> SimState:
    """A late decision with 4+ moves, for plans that start from four."""
    return [s for s in trail if len(decision(s)[1]) >= 4][-3]


def _counts(
    decisions: int, rollouts: int, errors: int, switches: int, skipped: int = 0
) -> dict[str, int]:
    return {
        "decisions": decisions, "rollouts": rollouts, "rollout_errors": errors,
        "switches": switches, "skipped": skipped,
    }


def _choose(agent: RolloutAgent, sim: SimState) -> ParsedCommand:
    faction, offer = decision(sim)
    return agent.choose_sim(sim, faction, offer, random.Random(0))


def _candidates(agent: RolloutAgent, sim: SimState) -> list[ParsedCommand]:
    faction, offer = decision(sim)
    priors, _ = agent._policy._evaluate(sim.game, faction, offer)
    return [offer[i] for i in rollout.top_candidates(priors, agent.cands)]


def _stub_rollouts(monkeypatch, sim: SimState, mover_vps: list) -> None:
    """Rollouts are listed candidate by candidate; each ends on its scripted
    mover VP with every other seat on 100, or fails with a scripted error."""
    faction, _ = decision(sim)

    def play_outs(_agent, starts):
        assert len(starts) == len(mover_vps)
        return [
            vp if isinstance(vp, Exception)
            else {f: (vp if f == faction else 100) for f in sim.game.setup.factions}
            for vp in mover_vps
        ]

    monkeypatch.setattr(rollout, "play_outs", play_outs)


def _stub_stages(monkeypatch, sim: SimState, stages: list[list]) -> list[list[float]]:
    """``_stub_rollouts`` with one script per stage. Returns, per stage
    played, the first draw of each rollout's random stream."""
    faction, _ = decision(sim)
    scripts = iter(stages)
    draws: list[list[float]] = []

    def play_outs(_agent, starts):
        mover_vps = next(scripts)
        assert len(starts) == len(mover_vps)
        draws.append([rng.random() for _sim, _player, rng in starts])
        return [
            vp if isinstance(vp, Exception)
            else {f: (vp if f == faction else 100) for f in sim.game.setup.factions}
            for vp in mover_vps
        ]

    monkeypatch.setattr(rollout, "play_outs", play_outs)
    return draws


def _first_draw(agent: RolloutAgent, sim: SimState, j: int) -> float:
    """Rollout ``j``'s first draw under the seed rule the flat agent has
    always used."""
    seed = f"{agent.seed}:{sim.game.setup.game_id}:{sim.decisions}:{j}"
    return random.Random(seed).random()


def test_a_single_move_decision_makes_no_rollouts(net, monkeypatch) -> None:
    def fail(*_args):
        raise AssertionError("rolled out a forced move")

    monkeypatch.setattr(rollout, "play_outs", fail)
    agent = RolloutAgent(net=net)
    sim = new_game(sample_setup(table_setup_rng(0, 0)))
    faction, offer = decision(sim)
    assert agent.choose_sim(sim, faction, offer[:1], random.Random(0)) == offer[0]
    assert agent.counters == _counts(0, 0, 0, 0)


def test_the_candidate_with_the_best_mean_is_played(net, late_game, monkeypatch) -> None:
    agent = RolloutAgent(net=net, cands=3, rollouts=2)
    _stub_rollouts(monkeypatch, late_game, [90, 110, 80, 130, 104, 104])
    assert _choose(agent, late_game) == _candidates(agent, late_game)[1]
    assert agent.counters == _counts(1, 6, 0, 1)


def test_a_tie_goes_to_the_higher_prior(net, late_game, monkeypatch) -> None:
    agent = RolloutAgent(net=net, cands=3, rollouts=2)
    _stub_rollouts(monkeypatch, late_game, [90, 90, 120, 100, 110, 110])
    assert _choose(agent, late_game) == _candidates(agent, late_game)[1]
    _stub_rollouts(monkeypatch, late_game, [110, 110, 120, 100, 110, 110])
    assert _choose(agent, late_game) == _candidates(agent, late_game)[0]
    assert agent.counters["switches"] == 1


def test_a_confident_prior_is_played_without_rollouts_and_counted(
    net, late_game, monkeypatch
) -> None:
    faction, offer = decision(late_game)
    priors, _ = RolloutAgent(net=net)._policy._evaluate(late_game.game, faction, offer)
    top = float(priors.max())

    def fail(*_args):
        raise AssertionError("rolled out a skipped decision")

    monkeypatch.setattr(rollout, "play_outs", fail)
    confident = RolloutAgent(net=net, cands=3, rollouts=2, skip_above=top)
    made = confident.decide(late_game, faction, offer)
    assert made.move == offer[int(priors.argmax())] == _choose(confident, late_game)
    assert not made.rolled_out and not made.switched and made.means == ()
    assert confident.counters == _counts(0, 0, 0, 0, skipped=2)

    # just under the threshold the rollouts decide, here against the prior
    _stub_rollouts(monkeypatch, late_game, [90, 90, 120, 120, 100, 100])
    unsure = RolloutAgent(net=net, cands=3, rollouts=2, skip_above=min(1.0, top + 1e-3))
    assert _choose(unsure, late_game) == _candidates(unsure, late_game)[1]
    assert unsure.counters == _counts(1, 6, 0, 1)
    with pytest.raises(ValueError, match="skip_above"):
        RolloutAgent(net=net, skip_above=0.0)


def test_the_decision_reports_what_the_rollouts_measured(net, late_game, monkeypatch) -> None:
    faction, offer = decision(late_game)
    agent = RolloutAgent(net=net, cands=3, rollouts=2)
    priors, _ = agent._policy._evaluate(late_game.game, faction, offer)
    dead = rollout.GameAborted("cap")
    _stub_rollouts(monkeypatch, late_game, [90, 110, 80, dead, dead, dead])
    made = agent.decide(late_game, faction, offer)
    assert made.offer == offer and made.rolled_out
    assert list(made.candidates) == rollout.top_candidates(priors, 3)
    assert made.means[:2] == (100.0, 80.0) and made.means[2] != made.means[2]  # NaN
    assert made.survivors == (2, 1, 0)
    assert made.chosen == made.candidates[0] and not made.switched
    assert made.move == offer[made.chosen] == _choose(agent, late_game)

    forced = agent.decide(late_game, faction, offer[:1])
    assert (forced.candidates, forced.chosen, forced.rolled_out) == ((0,), 0, False)


def test_objectives_rank_the_same_rollouts_differently(net, late_game, monkeypatch) -> None:
    """Candidate 0 ends on 120 of 420 VP (share .29), candidate 1 on 60 of
    120 (share .5): VP plays the first, share the second, and the mix
    follows whichever its weight favours."""
    faction, _ = decision(late_game)
    seats = late_game.game.setup.factions
    finals = [
        {f: (120 if f == faction else 100) for f in seats},
        {f: (60 if f == faction else 20) for f in seats},
    ]

    def played(**options) -> int:
        monkeypatch.setattr(rollout, "play_outs", lambda *_args: finals)
        agent = RolloutAgent(net=net, cands=2, rollouts=1, **options)
        return _candidates(agent, late_game).index(_choose(agent, late_game))

    assert played(obj="vp") == 0
    assert played(obj="share") == 1
    assert played(obj="mix", w=0.1) == 1
    assert played(obj="mix", w=1.0) == 0


def test_a_failed_rollout_is_dropped_and_counted(net, late_game, monkeypatch) -> None:
    agent = RolloutAgent(net=net, cands=2, rollouts=2)
    _stub_rollouts(monkeypatch, late_game, [100, 100, rollout.GameAborted("cap"), 140])
    assert _choose(agent, late_game) == _candidates(agent, late_game)[1]
    assert agent.counters == _counts(1, 4, 1, 1)


def test_a_candidate_with_no_surviving_rollout_cannot_be_played(
    net, late_game, monkeypatch
) -> None:
    agent = RolloutAgent(net=net, cands=3, rollouts=1)
    dead = rollout.GameAborted("cap")
    _stub_rollouts(monkeypatch, late_game, [dead, dead, 5])
    assert _choose(agent, late_game) == _candidates(agent, late_game)[2]
    _stub_rollouts(monkeypatch, late_game, [dead, dead, dead])
    assert _choose(agent, late_game) == _candidates(agent, late_game)[0]
    assert agent.counters["rollout_errors"] == 5


def test_candidates_share_each_rollouts_seed_and_seeds_follow_the_agent_seed(
    net, late_game, monkeypatch
) -> None:
    def draws(seed: int) -> list[list[float]]:
        seen: list[float] = []

        def play_outs(_agent, starts):
            seen.extend(rng.random() for _sim, _player, rng in starts)
            return [dict.fromkeys(sim.game.setup.factions, 100) for sim, _player, _rng in starts]

        monkeypatch.setattr(rollout, "play_outs", play_outs)
        _choose(RolloutAgent(net=net, cands=3, rollouts=4, seed=seed), late_game)
        return [seen[i : i + 4] for i in range(0, 12, 4)]

    first = draws(0)
    assert first[0] == first[1] == first[2] and len(set(first[0])) == 4
    assert draws(0) == first
    assert draws(1) != first


def test_the_live_state_is_untouched_and_the_choice_repeats(net, late_game) -> None:
    faction, offer = decision(late_game)
    game = late_game.game
    before = (late_game, dict(game.factions), game.round, game.phase, tuple(game.pending))
    agent = RolloutAgent(net=net, cands=3, rollouts=3, seed=7)
    choice = _choose(agent, late_game)
    assert choice in offer
    assert late_game.game is game
    assert (late_game, dict(game.factions), game.round, game.phase, tuple(game.pending)) == before
    assert decision(late_game) == (faction, offer)
    assert _choose(RolloutAgent(net=net, cands=3, rollouts=3, seed=7), late_game) == choice
    assert agent.counters["rollouts"] == 9 and agent.counters["rollout_errors"] == 0


def test_the_spec_builds_the_agent(ckpt) -> None:
    spec = (
        f"rollout:ckpt={ckpt},cands=3,rollouts=5,temp=0.5,obj=mix,w=0.25,seed=9,explore=10,"
        f"skip=0.9"
    )
    agent = _build_agents(spec)["rollout"]
    assert isinstance(agent, RolloutAgent)
    assert agent.skip_above == 0.9
    assert (agent.cands, agent.rollouts, agent.temp, agent.obj, agent.w, agent.seed) == (
        3, 5, 0.5, "mix", 0.25, 9,
    )
    assert agent.explore == 10

    default = _build_agents(f"rollout:ckpt={ckpt}")["rollout"]
    assert (default.cands, default.rollouts, default.temp, default.obj, default.w) == (
        4, 8, 1.0, "vp", 1.0,
    )
    assert (default.seed, default.explore) == (0, rollout.ROLLOUT_EXPLORE)
    assert default.skip_above == 1.0


def test_lockstep_rollouts_each_report_their_own_game_and_repeat(net, trail, late_game) -> None:
    """Not compared with rollouts played one at a time: a batched pass moves
    priors by ~1e-6, enough to break an exact tie between two moves the
    other way, so only the distribution is the same."""
    policy = RolloutAgent(net=net)._policy
    over = trail[-1]
    while (pending := decision(over)) is not None:
        over = advance(over, pending[1][-1], current=pending)
    seats = over.game.setup.factions

    def play() -> list:
        starts = [
            (sim, rollout.PriorPlayer(policy, 1.0, 10), random.Random(j))
            for j, sim in enumerate([late_game, over, late_game, trail[-40]])
        ]
        return rollout.play_outs(policy, starts)

    finals = play()
    assert finals[1] == {f: over.game.factions[f].vp for f in seats}
    assert all(set(final) == set(seats) for final in finals)
    assert play() == finals


def test_a_rollout_that_fails_midway_leaves_the_others_running(
    net, late_game, monkeypatch
) -> None:
    policy = RolloutAgent(net=net)._policy
    faction, offer = decision(late_game)
    after = advance(late_game, offer[0], current=(faction, offer))
    doomed = rollout.PriorPlayer(policy, 1.0, 10)
    monkeypatch.setattr(doomed, "pick", lambda *_args: cmd("wait"))
    starts = [
        (after, rollout.PriorPlayer(policy, 1.0, 10), random.Random(0)),
        (after, doomed, random.Random(1)),
    ]
    survivor, failure = rollout.play_outs(policy, starts)
    assert set(survivor) == set(after.game.setup.factions)
    assert isinstance(failure, rollout.EngineError)


def test_an_unknown_objective_is_rejected(net, ckpt) -> None:
    with pytest.raises(ValueError, match="unknown obj"):
        RolloutAgent(net=net, obj="wins")
    with pytest.raises(SystemExit, match="unknown obj"):
        _build_agents(f"rollout:ckpt={ckpt},obj=wins")


def test_the_end_of_a_game_plays_out_and_replays_from_its_seed(net, trail) -> None:
    """The last 25 decisions through the arena's own loop: a whole game is
    ~400 rollout decisions, minutes even on a tiny net."""

    def play(seed: int) -> tuple[dict[str, int], dict[str, int]]:
        agent = RolloutAgent(net=net, cands=2, rollouts=2, seed=seed)
        sim = trail[-25]
        while (pending := decision(sim)) is not None:
            choice = agent.choose_sim(sim, *pending, random.Random(0))
            sim = advance(sim, choice, current=pending)
        return {f: sim.game.factions[f].vp for f in sim.game.setup.factions}, agent.counters

    vps, counters = play(0)
    assert counters["decisions"] > 5
    assert counters["rollouts"] == 4 * counters["decisions"]
    assert counters["rollout_errors"] == 0
    assert play(0) == (vps, counters)


def test_a_staged_plan_gives_the_stage_leaders_more_rollouts_on_the_next_seeds(
    net, wide, monkeypatch
) -> None:
    """Candidate 2 leads stage 1 on 120 and ends on 80 over its six
    rollouts, behind candidate 3's 110: the cumulative mean decides, and
    candidate 0, dropped on 100, is not brought back."""
    faction, offer = decision(wide)
    agent = RolloutAgent(net=net, plan="4x2+2x4", seed=3)
    draws = _stub_stages(
        monkeypatch, wide,
        [[100, 100, 90, 90, 120, 120, 110, 110], [60, 60, 60, 60, 110, 110, 110, 110]],
    )
    made = agent.decide(wide, faction, offer)
    assert made.survivors == (2, 2, 6, 6)
    assert made.means == (100.0, 90.0, 80.0, 110.0)
    assert made.chosen == made.candidates[3] and made.switched and made.rolled_out
    assert agent.counters == _counts(1, 16, 0, 1)

    first = [_first_draw(agent, wide, j) for j in range(6)]
    assert draws == [first[:2] * 4, first[2:] * 2]
    assert len(set(first)) == 6


def test_a_tie_after_any_stage_goes_to_the_higher_prior(net, wide, monkeypatch) -> None:
    faction, offer = decision(wide)
    agent = RolloutAgent(net=net, plan="3x1+2x1")
    # candidates 1 and 2 tie for the second place of stage 2: 1 goes through
    _stub_stages(monkeypatch, wide, [[100, 90, 90], [80, 120]])
    made = agent.decide(wide, faction, offer)
    assert made.survivors == (2, 2, 1) and made.chosen == made.candidates[1]
    # candidate 2 leads stage 1, then ties candidate 0 on 100 over both rollouts
    _stub_stages(monkeypatch, wide, [[90, 80, 110], [110, 90]])
    made = agent.decide(wide, faction, offer)
    assert made.means == (100.0, 80.0, 100.0) and made.chosen == made.candidates[0]


def test_failed_rollouts_in_a_staged_plan(net, wide, monkeypatch) -> None:
    faction, offer = decision(wide)
    dead = rollout.GameAborted("cap")
    agent = RolloutAgent(net=net, plan="3x1+2x2")
    _stub_stages(monkeypatch, wide, [[100, 90, 80], [dead, dead, dead, 70]])
    made = agent.decide(wide, faction, offer)
    assert made.survivors == (1, 2, 1) and made.means == (100.0, 80.0, 80.0)
    assert made.chosen == made.candidates[0]
    assert agent.counters == _counts(1, 7, 3, 0)

    # one candidate left with a finished rollout: nothing to compare, no stage 2
    _stub_stages(monkeypatch, wide, [[dead, 50, dead]])
    made = agent.decide(wide, faction, offer)
    assert made.survivors == (0, 1, 0) and made.chosen == made.candidates[1]
    _stub_stages(monkeypatch, wide, [[dead, dead, dead]])
    assert agent.decide(wide, faction, offer).chosen == made.candidates[0]
    assert agent.counters == _counts(3, 13, 8, 1)


def test_a_confident_prior_skips_every_stage(net, wide, monkeypatch) -> None:
    faction, offer = decision(wide)
    agent = RolloutAgent(net=net, plan="4x2+2x4", skip_above=0.999)
    priors, _ = agent._policy._evaluate(wide.game, faction, offer)
    agent.skip_above = float(priors.max())
    _stub_stages(monkeypatch, wide, [])
    made = agent.decide(wide, faction, offer)
    assert not made.rolled_out and made.chosen == int(priors.argmax())
    assert len(made.candidates) == 4 and made.means == ()
    assert agent.counters == _counts(0, 0, 0, 0, skipped=1)


def test_the_flat_agent_is_the_single_stage_plan_on_the_same_seeds(
    net, late_game, monkeypatch
) -> None:
    faction, offer = decision(late_game)
    flat = RolloutAgent(net=net, cands=3, rollouts=3, seed=7)
    staged = RolloutAgent(net=net, plan="3x3", seed=7)
    made = flat.decide(late_game, faction, offer)
    assert staged.decide(late_game, faction, offer) == made
    assert flat.counters == staged.counters == _counts(1, 9, 0, int(made.switched))

    draws = _stub_stages(monkeypatch, late_game, [[100] * 9])
    flat.decide(late_game, faction, offer)
    assert draws == [[_first_draw(flat, late_game, j) for j in range(3)] * 3]


@pytest.mark.parametrize(
    "plan",
    ["2x8+4x8", "4x8+1x8", "1x8", "4x0", "4x8+2x0", "4", "4x8+", "4xx8", "axb", ""],
)
def test_a_bad_plan_is_rejected(net, plan) -> None:
    with pytest.raises(ValueError, match="plan"):
        RolloutAgent(net=net, plan=plan)


def test_a_plan_cannot_be_combined_with_cands_or_rollouts(net, ckpt) -> None:
    for flat in ({"cands": 4}, {"rollouts": 8}):
        with pytest.raises(ValueError, match="plan replaces"):
            RolloutAgent(net=net, plan="4x8+2x8", **flat)
    with pytest.raises(SystemExit, match="plan replaces"):
        _build_agents(f"rollout:ckpt={ckpt},plan=4x8+2x8,rollouts=8")


def test_the_spec_builds_a_staged_agent(ckpt) -> None:
    agent = _build_agents(f"rollout:ckpt={ckpt},plan=4x16+2x48,temp=0.5,obj=vp,skip=0.9")[
        "rollout"
    ]
    assert isinstance(agent, RolloutAgent)
    assert agent.plan == ((4, 16), (2, 48))
    assert (agent.cands, agent.rollouts) == (4, 64)
    assert (agent.temp, agent.obj, agent.skip_above) == (0.5, "vp", 0.9)
    assert _build_agents(f"rollout:ckpt={ckpt},cands=3,rollouts=5")["rollout"].plan == ((3, 5),)
