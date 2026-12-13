"""Environment contract tests: Gymnasium API, accounting, observations, determinism."""

from __future__ import annotations

import math

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from turnip import obs as obs_module
from turnip.env import TurnipEnv
from turnip.price_generator import N_SLOTS, Week


def week_of(prices, *, base: int = 100, pattern: int = 0) -> Week:
    """Build a week from explicit prices."""
    return Week(pattern=pattern, base=base, prices=np.asarray(prices, dtype=np.int64))


SIMPLE_PRICES = [90, 95, 100, 105, 110, 120, 130, 120, 110, 100, 95, 90]


def run_actions(env: TurnipEnv, weeks, actions):
    """Reset on ``weeks`` and apply ``actions``; return rewards, infos, obs."""
    obs, info = env.reset(options={"weeks": weeks})
    rewards, infos = [], []
    for action in actions:
        obs, reward, terminated, truncated, info = env.step(action)
        rewards.append(reward)
        infos.append(info)
        if terminated or truncated:
            break
    return rewards, infos, obs


def _dummy_belief(ctx):
    """A stand-in belief provider (Phase 2 will pass the real Bayesian filter)."""
    assert ctx.true_pattern is None, "the belief provider must not see the hidden pattern"
    return np.full(4, 0.25), 2.0


# --------------------------------------------------------------------------- #
# Gymnasium API
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("level", "n_weeks", "obs_mode", "kwargs"),
    [
        ("L0", 1, "pattern_known", {}),
        ("L1", 1, "min", {}),
        ("L1", 1, "hist", {}),
        ("L1", 1, "belief", {"belief_provider": _dummy_belief}),
        ("L2", 3, "min", {}),
        ("L2", 3, "hist", {}),
        ("L2", 3, "belief", {"belief_provider": _dummy_belief}),
    ],
)
def test_gymnasium_check_env(level, n_weeks, obs_mode, kwargs) -> None:
    env = TurnipEnv(level=level, n_weeks=n_weeks, obs_mode=obs_mode, **kwargs)
    check_env(env, skip_render_check=True)


def test_spaces() -> None:
    env = TurnipEnv(level="L1", obs_mode="min")
    assert env.action_space.n == 5
    assert env.observation_space.shape == (obs_module.obs_dim("min", "L1"),)
    assert env.observation_space.dtype == np.float32


def test_reset_returns_obs_inside_space() -> None:
    env = TurnipEnv(level="L2", n_weeks=2, obs_mode="hist", seed=3)
    obs, info = env.reset()
    assert env.observation_space.contains(obs)
    assert isinstance(info, dict)


@pytest.mark.parametrize("level,n_weeks", [("L1", 1), ("L2", 1), ("L2", 3)])
def test_episode_length(level, n_weeks) -> None:
    env = TurnipEnv(level=level, n_weeks=n_weeks, seed=0)
    rewards, infos, _ = run_actions(
        env,
        [gen_week_for(0, i) for i in range(n_weeks)],
        [0] * (13 * n_weeks + 5),  # extra actions are ignored after termination
    )
    assert len(rewards) == 13 * n_weeks
    assert infos[-1]["episode"]["n_weeks"] == n_weeks


def gen_week_for(prev: int, index: int, *, base: int = 100) -> Week:
    """A deterministic week used whenever the test does not care about prices."""
    rng = np.random.default_rng(1000 + index)
    prices = rng.integers(60, 140, size=N_SLOTS)
    return Week(pattern=(prev + index) % 4, base=base, prices=prices)


def test_step_before_reset_raises() -> None:
    env = TurnipEnv()
    with pytest.raises(RuntimeError):
        env.step(0)


def test_invalid_action_raises() -> None:
    env = TurnipEnv()
    env.reset(options={"weeks": [week_of(SIMPLE_PRICES)]})
    with pytest.raises(ValueError):
        env.step(5)
    with pytest.raises(ValueError):
        env.step(-1)


def test_invalid_week_count_in_options() -> None:
    env = TurnipEnv(level="L2", n_weeks=2)
    with pytest.raises(ValueError):
        env.reset(options={"weeks": [week_of(SIMPLE_PRICES)]})


def test_inconsistent_level_and_horizon_raises() -> None:
    with pytest.raises(ValueError):
        TurnipEnv(level="L1", n_weeks=3)


# --------------------------------------------------------------------------- #
# Accounting
# --------------------------------------------------------------------------- #


def test_buy_all_in_on_sunday() -> None:
    env = TurnipEnv(level="L1", B0=1000)
    week = week_of(SIMPLE_PRICES, base=100)
    obs, info = env.reset(options={"weeks": [week]})
    assert info["state"]["bells"] == 1000
    assert info["state"]["held"] == 0

    _, reward, _, _, info = env.step(4)
    assert info["state"]["held"] == 10  # floor(1000 / 100)
    assert info["state"]["bells"] == 0
    assert reward == pytest.approx(-1.0)  # -1000 bells / B0


def test_partial_buy_uses_quarter_fractions() -> None:
    env = TurnipEnv(level="L1", B0=1000)
    env.reset(options={"weeks": [week_of(SIMPLE_PRICES, base=100)]})
    _, _, _, _, info = env.step(2)  # half the money
    assert info["state"]["held"] == 5
    assert info["state"]["bells"] == 500


def test_sell_everything_at_slot_price() -> None:
    env = TurnipEnv(level="L1", B0=1000)
    env.reset(options={"weeks": [week_of(SIMPLE_PRICES, base=100)]})
    env.step(4)  # buy 10
    _, reward, _, _, info = env.step(4)  # Monday AM, price 90
    assert info["state"]["held"] == 0
    assert info["state"]["bells"] == 900
    assert reward == pytest.approx(0.9)


def test_partial_sale() -> None:
    env = TurnipEnv(level="L1", B0=1000)
    env.reset(options={"weeks": [week_of(SIMPLE_PRICES, base=100)]})
    env.step(4)  # 10 turnips
    _, _, _, _, info = env.step(1)  # sell 1/4 -> 2 turnips
    assert info["state"]["held"] == 8
    assert info["state"]["bells"] == 180


def test_spoilage_at_end_of_week() -> None:
    env = TurnipEnv(level="L1", B0=1000)
    rewards, infos, _ = run_actions(env, [week_of(SIMPLE_PRICES)], [4] + [0] * 12)
    record = env.week_log[0]
    assert record["bought"] == 10
    assert record["spoiled"] == 10
    assert record["revenue"] == 0
    assert record["profit"] == -1000
    assert env.episode_summary()["final_wealth"] == 0
    assert sum(rewards) == pytest.approx(-1.0)


def test_auto_liquidate_last_slot() -> None:
    env = TurnipEnv(level="L1", B0=1000, auto_liquidate_last_slot=True)
    run_actions(env, [week_of(SIMPLE_PRICES)], [4] + [0] * 12)
    record = env.week_log[0]
    assert record["spoiled"] == 0
    assert record["revenue"] == 10 * SIMPLE_PRICES[-1]
    assert record["forced_sold"] == 10


def test_neutral_reward_sums_to_the_profit() -> None:
    env = TurnipEnv(level="L1", B0=1000)
    rewards, _, _ = run_actions(env, [week_of(SIMPLE_PRICES)], [4] + [0] * 6 + [4] + [0] * 5)
    final_wealth = env.episode_summary()["final_wealth"]
    assert sum(rewards) * env.reward_scale == pytest.approx(final_wealth - env.B0)
    assert env.week_log[0]["profit"] == final_wealth - env.B0


def test_multi_week_reward_identity_with_weekly_income() -> None:
    env = TurnipEnv(level="L2", n_weeks=3, B0=1000, weekly_income=100)
    weeks = [week_of(SIMPLE_PRICES, pattern=i) for i in range(3)]
    actions = ([4] + [0] * 6 + [4] + [0] * 5) * 3
    rewards, _, _ = run_actions(env, weeks, actions)
    summary = env.episode_summary()
    expected_profit = summary["final_wealth"] - env.B0 - summary["income_total"]
    assert sum(rewards) * env.reward_scale == pytest.approx(expected_profit)
    assert summary["income_total"] == 200


def test_log_reward_only_at_week_end() -> None:
    env = TurnipEnv(level="L2", n_weeks=2, B0=1000, weekly_income=0, risk_mode="log")
    weeks = [week_of(SIMPLE_PRICES, pattern=i) for i in range(2)]
    rewards, infos, _ = run_actions(env, weeks, ([4] + [0] * 6 + [4] + [0] * 5) * 2)
    nonzero = [i for i, r in enumerate(rewards) if r != 0.0]
    assert nonzero == [12, 25]
    for index, record in zip(nonzero, env.week_log, strict=True):
        expected = math.log(record["wealth_end"]) - math.log(record["wealth_start"])
        assert rewards[index] == pytest.approx(expected)


# --------------------------------------------------------------------------- #
# Observations
# --------------------------------------------------------------------------- #


def test_history_mask_grows_with_the_week() -> None:
    env = TurnipEnv(level="L1", B0=1000)
    env.reset(options={"weeks": [week_of(SIMPLE_PRICES)]})
    env.step(4)
    for slot in range(3):
        _, _, _, _, info = env.step(4 if slot == 0 else 0)
        mask = info["state"]["history_mask"]
        assert mask[: slot + 1].tolist() == [1.0] * (slot + 1)
        assert mask[slot + 1 :].sum() == 0


def test_hist_observation_contains_the_observed_prices() -> None:
    env = TurnipEnv(level="L1", obs_mode="hist", B0=1000)
    obs, _ = env.reset(options={"weeks": [week_of(SIMPLE_PRICES)]})
    slice_ = obs_module.obs_layout("hist", "L1")["history_ratios"]
    assert np.all(obs[slice_] == 0)
    env.step(4)  # buy
    obs, _, _, _, _ = env.step(4)  # sell at Monday AM
    slice_ = obs_module.obs_layout("hist", "L1")["history_ratios"]
    assert obs[slice_][0] == pytest.approx(SIMPLE_PRICES[0] / 100)


def test_previous_week_ratios_on_l2() -> None:
    env = TurnipEnv(level="L2", n_weeks=2, obs_mode="hist", B0=1000)
    weeks = [week_of(SIMPLE_PRICES, pattern=0), week_of(SIMPLE_PRICES, base=110, pattern=1)]
    env.reset(options={"weeks": weeks})
    env.step(4)  # buy
    for _ in range(11):
        env.step(0)  # hold through Monday AM .. Saturday PM
    # the 13th step ends week 0 and starts week 1
    obs, _, terminated, _, info = env.step(0)
    assert not terminated
    layout = obs_module.obs_layout("hist", "L2")
    assert np.allclose(obs[layout["prev_week_ratios"]], np.array(SIMPLE_PRICES) / 100)
    assert np.allclose(obs[layout["history_mask"]], 0.0)
    assert info["state"]["week_index"] == 1


def test_pattern_known_observation_contains_the_pattern() -> None:
    env = TurnipEnv(level="L0", obs_mode="pattern_known", B0=1000)
    week = week_of(SIMPLE_PRICES, pattern=2)
    obs, _ = env.reset(options={"weeks": [week]})
    slice_ = obs_module.obs_layout("pattern_known", "L0")["pattern_onehot"]
    assert obs[slice_].tolist() == [0.0, 0.0, 1.0, 0.0]


def test_min_observation_does_not_leak_the_pattern() -> None:
    """Same prices, different hidden pattern -> identical memoryless observation."""
    prices = SIMPLE_PRICES
    first = TurnipEnv(level="L1", obs_mode="min", B0=1000)
    second = TurnipEnv(level="L1", obs_mode="min", B0=1000)
    no_leak, _ = first.reset(options={"weeks": [week_of(prices, pattern=0)]})
    leaked, _ = second.reset(options={"weeks": [week_of(prices, pattern=3)]})
    assert np.array_equal(no_leak, leaked)

    for action in [4, 4, 0, 2]:
        no_leak, *_ = first.step(action)
        leaked, *_ = second.step(action)
        assert np.array_equal(no_leak, leaked)


@pytest.mark.parametrize("obs_mode", ["min", "hist"])
def test_future_price_does_not_change_public_obs(obs_mode: str) -> None:
    """A later sell price is invisible until that slot is the current quote.

    Saturday PM differs. Observations through Saturday AM stay equal for both
    public modes. ``info["privileged"]`` still carries the full curve.
    """
    shared = list(SIMPLE_PRICES)
    other = list(SIMPLE_PRICES)
    other[-1] = 40
    first = TurnipEnv(level="L1", obs_mode=obs_mode, B0=1000)
    second = TurnipEnv(level="L1", obs_mode=obs_mode, B0=1000)
    obs_a, info_a = first.reset(options={"weeks": [week_of(shared)]})
    obs_b, info_b = second.reset(options={"weeks": [week_of(other)]})
    assert np.array_equal(obs_a, obs_b)
    assert info_a["privileged"]["week_prices"][-1] != info_b["privileged"]["week_prices"][-1]

    # Eleven steps land on Saturday AM (phase 11), whose quote is still shared.
    for action in [4] + [0] * 10:
        obs_a, _, _, _, info_a = first.step(action)
        obs_b, _, _, _, info_b = second.step(action)
        assert info_a["state"]["phase"] <= 11
        assert np.array_equal(obs_a, obs_b)

    assert info_a["state"]["phase"] == 11
    obs_a, _, _, _, _ = first.step(0)
    obs_b, _, _, _, _ = second.step(0)
    assert not np.array_equal(obs_a, obs_b)


def test_hist_observation_does_not_leak_the_pattern() -> None:
    """Same prices, different hidden pattern -> identical hist observation."""
    prices = SIMPLE_PRICES
    first = TurnipEnv(level="L1", obs_mode="hist", B0=1000)
    second = TurnipEnv(level="L1", obs_mode="hist", B0=1000)
    obs_a, info_a = first.reset(options={"weeks": [week_of(prices, pattern=0)]})
    obs_b, info_b = second.reset(options={"weeks": [week_of(prices, pattern=3)]})
    assert np.array_equal(obs_a, obs_b)
    assert info_a["privileged"]["week_pattern"] == 0
    assert info_b["privileged"]["week_pattern"] == 3

    for action in [4] + [0] * 12:
        obs_a, *_ = first.step(action)
        obs_b, *_ = second.step(action)
        assert np.array_equal(obs_a, obs_b)


def test_belief_observation_uses_the_provider() -> None:
    env = TurnipEnv(level="L1", obs_mode="belief", belief_provider=_dummy_belief)
    obs, _ = env.reset(options={"weeks": [week_of(SIMPLE_PRICES)]})
    layout = obs_module.obs_layout("belief", "L1")
    assert np.allclose(obs[layout["belief"]], 0.25)
    assert obs[layout["expected_future_max"]][0] == pytest.approx(2.0)


def test_belief_mode_requires_a_provider() -> None:
    with pytest.raises(ValueError, match="belief_provider"):
        TurnipEnv(level="L1", obs_mode="belief")


def test_pattern_known_only_on_l0() -> None:
    with pytest.raises(ValueError):
        TurnipEnv(level="L1", obs_mode="pattern_known")


# --------------------------------------------------------------------------- #
# Determinism and replay
# --------------------------------------------------------------------------- #


def test_same_seed_same_episode() -> None:
    def prices(seed: int) -> np.ndarray:
        env = TurnipEnv(level="L2", n_weeks=2, seed=seed)
        env.reset()
        run = [0] * 13 + [0] * 13
        for action in run:
            _, _, terminated, _, _ = env.step(action)
            if terminated:
                break
        return np.stack([r["prices"] for r in env.week_log])

    assert np.array_equal(prices(5), prices(5))


def test_fixed_weeks_are_replayed_exactly() -> None:
    weeks = [
        week_of(SIMPLE_PRICES, base=100, pattern=0),
        week_of([70, 72, 75, 80, 85, 90, 95, 99, 101, 99, 97, 95], base=105, pattern=2),
    ]
    env = TurnipEnv(level="L2", n_weeks=2)
    env.reset(options={"weeks": weeks})
    for _ in range(26):
        _, _, terminated, _, _ = env.step(0)
        if terminated:
            break
    assert [r["pattern"] for r in env.week_log] == [0, 2]
    assert np.array_equal(env.week_log[1]["prices"], weeks[1].prices)
    assert env.week_log[1]["base"] == 105


# --------------------------------------------------------------------------- #
# Info / episode summary
# --------------------------------------------------------------------------- #


def test_info_contains_the_public_state_and_privileged_block() -> None:
    env = TurnipEnv(level="L1", B0=1000)
    _, info = env.reset(options={"weeks": [week_of(SIMPLE_PRICES, pattern=1)]})
    for key in ("phase", "slot", "week_index", "base", "price", "price_ratio", "held", "bells"):
        assert key in info["state"]
    assert info["privileged"]["week_pattern"] == 1
    assert np.array_equal(info["privileged"]["week_prices"], SIMPLE_PRICES)
    assert info["state"]["slot"] is None  # Sunday


def test_episode_summary_reports_the_patterns() -> None:
    # A weekly income equal to the budget keeps both weeks able to buy.
    env = TurnipEnv(level="L2", n_weeks=2, B0=1000, weekly_income=1000)
    weeks = [week_of(SIMPLE_PRICES, pattern=1), week_of(SIMPLE_PRICES, pattern=3)]
    run_actions(env, weeks, ([4] + [0] * 12) * 2)
    summary = env.episode_summary()
    assert summary["patterns"] == [1, 3]
    assert summary["n_weeks"] == 2
    assert len(summary["weekly"]) == 2
    assert summary["total_bought"] == 20  # 10 turnips bought each week
