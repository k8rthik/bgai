"""tools/rollout_headroom.py: the cross-fitted gain estimator on synthetic
rollouts, and the tool end to end with an untrained tiny net."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from bgai.agents import rollout
from bgai.agents.mcts import MCTSAgent
from bgai.training.model import ModelConfig, PolicyValueNet
from bgai.training.vocab import ENCODING_VERSION

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import rollout_headroom as rh  # noqa: E402

NET = ModelConfig(
    hidden=64, embed=32, move_hidden=32, dropout=0.0,
    aux_head=True, aux_vp_to_come=True, value_simplex=True,
)
CANDIDATES, ROLLOUTS, DECISIONS = 4, 32, 4000


def _mean_gains(scores: np.ndarray) -> tuple[float, float]:
    gains = [rh.rollout_gain(s) for s in scores]
    return (
        float(np.mean([g.crossfit for g in gains])),
        float(np.mean([g.naive for g in gains])),
    )


def test_identical_candidates_read_zero_where_the_naive_max_does_not() -> None:
    rng = np.random.default_rng(0)
    scores = rng.normal(100.0, 10.0, size=(DECISIONS, CANDIDATES, ROLLOUTS))
    crossfit, naive = _mean_gains(scores)
    # one decision's cross-fit gain has SD ~2.5 here, so the mean's SE is ~0.04
    assert abs(crossfit) < 0.15
    assert naive > 1.0


def test_a_planted_gap_is_recovered() -> None:
    rng = np.random.default_rng(1)
    scores = rng.normal(100.0, 10.0, size=(DECISIONS, CANDIDATES, ROLLOUTS))
    scores[:, 2] += 8.0
    crossfit, _naive = _mean_gains(scores)
    # 16 rollouts of SD 10 pick the +8 candidate almost every time
    assert 7.5 < crossfit < 8.1


def test_a_gap_too_small_to_select_reads_below_the_gap_and_above_zero() -> None:
    rng = np.random.default_rng(2)
    scores = rng.normal(100.0, 10.0, size=(DECISIONS, CANDIDATES, ROLLOUTS))
    scores[:, 1] += 2.0
    crossfit, naive = _mean_gains(scores)
    assert 0.3 < crossfit < 2.0 < naive


def test_exact_rollouts_give_the_exact_gain_and_ties_keep_the_prior_move() -> None:
    gain = rh.rollout_gain(np.array([[100, 100], [103, 103], [90, 90]]))
    assert (gain.crossfit, gain.naive, gain.switched_half, gain.switched_full) == (
        3.0, 3.0, 1.0, True,
    )
    tie = rh.rollout_gain(np.array([[100, 100], [100, 100]]))
    assert (tie.crossfit, tie.switched_half, tie.switched_full) == (0.0, 0.0, False)


def test_an_odd_rollout_count_is_rejected() -> None:
    with pytest.raises(ValueError, match="even"):
        rh.rollout_gain(np.zeros((2, 3)))


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("ckpt") / "tiny.pt"
    torch.manual_seed(0)
    torch.save(
        {"model": PolicyValueNet(NET).state_dict(), "encoding_version": ENCODING_VERSION,
         "config": {"model_config": NET.__dict__}},
        path,
    )
    return path


def _config(ckpt: Path, **overrides) -> rh.RolloutConfig:
    base = dict(
        checkpoint=str(ckpt), seed=0, decisions_per_game=2, candidates=2, rollouts=2,
        temperature=1.0, explore_decisions=rh.EXPLORE_DECISIONS,
    )
    return rh.RolloutConfig(**(base | overrides))


def test_end_to_end_reports_every_sampled_decision(ckpt, tmp_path, capsys) -> None:
    out = tmp_path / "headroom.json"
    rh.main([
        "--ckpt", str(ckpt), "--out", str(out), "--games", "1", "--decisions-per-game", "2",
        "--candidates", "2", "--rollouts", "2", "--seed", "0",
    ])
    payload = json.loads(out.read_text())
    summary, decisions = payload["summary"], payload["decisions"]
    assert summary["errors"] == 0 and summary["games"] == 1
    assert summary["decisions"] == len(decisions) == 2
    assert summary["rollouts"] == 2 * 2 * 2
    assert sum(r["decisions"] for r in summary["by_round"].values()) == 2
    assert sum(r["decisions"] for r in summary["by_kind"].values()) == 2
    assert summary["choice_decisions_per_seat_per_game"] > 2
    for d in decisions:
        assert d["priors"] == sorted(d["priors"], reverse=True)
        assert np.array(d["vp"]).shape == np.array(d["share"]).shape == (2, 2)
        assert np.array(d["share"]).min() > 0.0 and np.array(d["share"]).max() < 1.0
    assert "projected VP gain per seat per game" in capsys.readouterr().out


def test_argmax_rollouts_repeat_exactly(ckpt) -> None:
    agent = MCTSAgent(ckpt, simulations=0)
    outcome = rh.evaluate_game(_config(ckpt, temperature=0.0), agent, 0)
    assert outcome.samples
    for sample in outcome.samples:
        assert all(len(set(row)) == 1 for row in sample.vp)


def test_a_failed_rollout_drops_its_decision_and_counts_an_error(ckpt, monkeypatch) -> None:
    def abort(_agent, starts):
        return [rh.GameAborted("decision cap exceeded")] * len(starts)

    monkeypatch.setattr(rollout, "play_outs", abort)
    outcome = rh.evaluate_game(_config(ckpt), MCTSAgent(ckpt, simulations=0), 0)
    assert outcome.samples == () and len(outcome.errors) == 2
    summary = rh.summarize([outcome])
    assert summary["errors"] == 2 and summary["decisions"] == 0
