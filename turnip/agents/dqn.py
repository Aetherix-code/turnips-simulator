"""DQN training and the evaluation adapter for L1 with history.

The builder returns :class:`turnip.agents.double_dqn.DoubleDQN`, a
Stable-Baselines3 ``DQN`` whose TD target uses the online network to choose the
next action and the target network to evaluate it. Replay buffer, target
network, epsilon-greedy exploration, Huber loss, and Adam remain the library
implementations.

The smoke configuration is a first check that learning, saving, and the
existing rollout agree. It is not a tuned agent.
"""

from __future__ import annotations

import argparse
import time
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback

from turnip.agents.double_dqn import DoubleDQN
from turnip.agents.hyperparams import DQNHyperparams
from turnip.agents.ppo import make_train_env as _configured_train_env
from turnip.baselines.threshold import ThresholdPolicy
from turnip.env import TurnipEnv
from turnip.eval_sets import build_split_set
from turnip.metrics import summarize_weeks
from turnip.rollout import run_policy

SMOKE_TIMESTEPS = 10_000
SMOKE_SEED = 42
MODEL_PATH = Path("results/models/dqn_l1_hist_smoke")


def make_train_env(
    level: str = "L1",
    *,
    obs_mode: str = "hist",
    belief_provider=None,
    seed: int | None = None,
) -> TurnipEnv:
    """Online unrestricted environment with the history observation.

    ``level`` is ``L1`` (one week) or ``L2`` (four weeks). History replaces the
    configured ``min`` observation. Every other parameter comes from
    ``configs/env.yaml``, and ``reset`` draws new weeks.
    """
    return _configured_train_env(
        level, obs_mode=obs_mode, belief_provider=belief_provider, seed=seed
    )


def build_dqn(
    env: TurnipEnv,
    *,
    seed: int = SMOKE_SEED,
    hyperparams: DQNHyperparams | Mapping[str, Any] | None = None,
) -> DoubleDQN:
    """Double DQN with one environment. Defaults match the historical smoke configuration.

    Values that are not fields of :class:`DQNHyperparams` stay at the
    Stable-Baselines3 2.9 defaults: ``tau=1`` (hard target copy), ``n_steps=1``,
    ``max_grad_norm=10``, ``optimize_memory_usage=False``, the standard replay
    buffer, Huber loss, Adam, and ReLU. ``device`` is CPU rather than ``"auto"``.
    """
    config = DQNHyperparams.from_mapping(hyperparams)
    return DoubleDQN(
        "MlpPolicy",
        env,
        device="cpu",
        seed=seed,
        verbose=0,
        **config.dqn_kwargs(),
    )


class DQNPolicy:
    """Evaluation wrapper. ``predict`` sees the observation and nothing else."""

    name = "dqn"

    def __init__(self, model: DQN) -> None:
        self.model = model

    def reset(self, info: Mapping[str, object]) -> None:
        """No recurrent state. The argument is accepted and ignored."""
        return None

    def act(self, obs: np.ndarray, info: Mapping[str, object]) -> int:
        """Deterministic action. ``info`` is not forwarded to the network."""
        del info
        action, _state = self.model.predict(np.asarray(obs), deterministic=True)
        return int(np.asarray(action).reshape(-1)[0])


class TrainingTrace(BaseCallback):
    """Record episode rewards and sampled Sunday actions. Does not evaluate."""

    def __init__(self, learning_starts: int) -> None:
        super().__init__(verbose=0)
        self.learning_starts = learning_starts
        self.episode_rewards: list[float] = []
        self.sunday = np.zeros(5, dtype=int)
        self.sunday_warmup = np.zeros(5, dtype=int)

    def _on_step(self) -> bool:
        for info in self.locals.get("infos") or []:
            episode = info.get("episode")
            if episode is not None:
                self.episode_rewards.append(float(episode["r"]))
            # The step that just left Sunday reports phase 1 and that action.
            if int(info.get("phase", -1)) == 1 and info.get("last_action") is not None:
                action = int(info["last_action"])
                if 0 <= action < 5:
                    self.sunday[action] += 1
                    if int(self.num_timesteps) <= self.learning_starts:
                        self.sunday_warmup[action] += 1
        return True


def _format_float(value: float, digits: int = 4) -> str:
    if value != value:  # NaN
        return "nan"
    return f"{value:.{digits}f}"


def _counts(values: np.ndarray) -> str:
    return ",".join(str(int(count)) for count in values)


def _sunday_observations(env: TurnipEnv, eval_set) -> np.ndarray:
    """Sunday is the observation returned by ``reset``."""
    observations: list[np.ndarray] = []
    for weeks in eval_set.episodes():
        obs, _info = env.reset(options={"weeks": weeks})
        observations.append(np.array(obs, copy=True))
    return np.stack(observations)


def _mean_sunday_q(model: DQN, observations: np.ndarray) -> np.ndarray:
    """Mean greedy Q-values. Not a probability distribution."""
    tensor, _vectorized = model.policy.obs_to_tensor(observations)
    with torch.no_grad():
        values = model.q_net(tensor)
    return values.detach().cpu().numpy().mean(axis=0)


def score_policy(name: str, env: TurnipEnv, factory, eval_set, model: DQN | None) -> None:
    """Print one deterministic evaluation on the fixed weeks."""
    frame = run_policy(env, factory, eval_set, policy_name=name)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
        summary = summarize_weeks(frame, n_boot=200)
    sunday: list[int] = []
    for weeks in eval_set.episodes():
        obs, info = env.reset(options={"weeks": weeks})
        policy = factory()
        policy.reset(info)
        sunday.append(int(policy.act(obs, info)))
    sunday_actions = np.asarray(sunday, dtype=int)
    bought = frame["bought"].to_numpy()
    purchase_frequency = float((bought > 0).mean()) if bought.size else float("nan")
    sold = float(frame["sold"].to_numpy(dtype=np.float64).mean())
    spoiled = float(frame["spoiled"].to_numpy(dtype=np.float64).mean())
    fraction = float(np.mean(sunday_actions / 4.0))
    print(
        f"RESULT name={name} profit={_format_float(summary['mean_profit_bells'], 1)} "
        f"ratio={_format_float(summary['mean_profit_ratio'])} "
        f"losing={_format_float(summary['losing_share'], 3)} "
        f"cvar={_format_float(summary['cvar5_bells'], 1)} "
        f"buy={_format_float(purchase_frequency, 3)} "
        f"sunday={_counts(np.bincount(sunday_actions, minlength=5))} "
        f"purchase_fraction={_format_float(fraction, 3)} "
        f"sold={_format_float(sold, 1)} spoiled={_format_float(spoiled, 1)}"
    )
    if model is not None:
        q_values = _mean_sunday_q(model, _sunday_observations(env, eval_set))
        print(
            "  sunday_q="
            + " ".join(_format_float(float(value), 4) for value in q_values)
        )


def _fixed_observations(env: TurnipEnv, model: DQN, n_episodes: int = 1) -> list[np.ndarray]:
    """Observations from the start of the validation stream, under this model."""
    eval_set = build_split_set("validation", level="L1", n_weeks=1, n_episodes=n_episodes)
    seen: list[np.ndarray] = []
    policy = DQNPolicy(model)
    for weeks in eval_set.episodes():
        obs, info = env.reset(options={"weeks": weeks})
        policy.reset(info)
        terminated = truncated = False
        while not (terminated or truncated):
            seen.append(np.array(obs, copy=True))
            action = policy.act(obs, info)
            obs, _reward, terminated, truncated, info = env.step(action)
    return seen


def deterministic_actions(model: DQN, observations: Sequence[np.ndarray]) -> list[int]:
    """Actions ``model`` returns for these observations with deterministic predict."""
    actions: list[int] = []
    for obs in observations:
        action, _state = model.predict(np.asarray(obs), deterministic=True)
        actions.append(int(np.asarray(action).reshape(-1)[0]))
    return actions


def _logged_metrics(model: DQN) -> dict[str, float]:
    """DQN log entries from the latest dump. Empty before ``learn`` starts."""
    logger = getattr(model, "_logger", None)
    if logger is None:
        return {}
    recorded: dict[str, float] = {}
    for key, value in logger.name_to_value.items():
        if key.startswith(("train/", "rollout/")):
            recorded[key] = float(value)
    return recorded


def _learning_rate(model: DQN) -> float:
    schedule = model.learning_rate
    if callable(schedule):
        return float(schedule(1.0))
    return float(schedule)


def main(argv: Sequence[str] | None = None) -> int:
    """Train the L1 smoke DQN and compare it with the threshold on 500 validation weeks."""
    parser = argparse.ArgumentParser(description="Smoke-test DQN on L1 with history.")
    parser.add_argument("--timesteps", type=int, default=SMOKE_TIMESTEPS)
    parser.add_argument("--seed", type=int, default=SMOKE_SEED)
    parser.add_argument("--n-episodes", type=int, default=500)
    parser.add_argument("--save", type=Path, default=MODEL_PATH)
    args = parser.parse_args(argv)

    eval_env = make_train_env()
    train_env = make_train_env()
    obs_shape = tuple(train_env.observation_space.shape)
    action_n = int(train_env.action_space.n)
    print(f"env_obs_shape {obs_shape} env_action Discrete({action_n})")
    if obs_shape != (41,) or action_n != 5:
        print("BLOCKER observation or action space does not match the DQN smoke setup")
        return 1

    eval_set = build_split_set("validation", level="L1", n_weeks=1, n_episodes=args.n_episodes)
    model = build_dqn(train_env, seed=args.seed)
    model_shape = tuple(model.observation_space.shape)
    model_actions = int(model.action_space.n)
    print(f"model_obs_shape {model_shape} model_action Discrete({model_actions})")
    if model_shape != (41,) or model_actions != 5:
        print("BLOCKER DQN did not adopt the environment spaces")
        return 1

    print(eval_set.describe())
    print(
        "dqn: MlpPolicy L1 hist neutral liquidate=off unrestricted "
        f"lr={_learning_rate(model)} gamma={model.gamma} "
        f"net_arch={list(model.policy.net_arch)} buffer_size={model.buffer_size} "
        f"learning_starts={model.learning_starts} batch_size={model.batch_size} "
        f"train_freq={model.train_freq} gradient_steps={model.gradient_steps} "
        f"target_update_interval={model.target_update_interval} "
        f"eps_initial={model.exploration_initial_eps} eps_final={model.exploration_final_eps} "
        f"exploration_fraction={model.exploration_fraction} "
        f"n_envs={model.env.num_envs} seed={args.seed} device={model.device}"
    )
    print(
        "library defaults: "
        f"tau={model.tau} n_steps={model.n_steps} max_grad_norm={model.max_grad_norm} "
        f"optimize_memory_usage={model.optimize_memory_usage} "
        f"replay_buffer_class={model.replay_buffer_class} "
        f"stats_window_size={model._stats_window_size} action_noise={model.action_noise} "
        f"activation={model.policy.activation_fn.__name__} "
        "loss=smooth_l1 target_update=q_net_target at the online argmax "
        f"optimizer={type(model.policy.optimizer).__name__}"
    )
    print(
        "algorithm=double_dqn double_dqn=true "
        "target is Q_target(next, argmax_a Q_online(next, a))"
    )
    print(
        "exploration: linear from the initial epsilon to the final epsilon over the "
        "first exploration_fraction of training, then held at the final epsilon; "
        "while num_timesteps < learning_starts every action is uniform random"
    )

    print("deterministic scores use predict(obs, deterministic=True)")
    score_policy("dqn_untrained", eval_env, lambda: DQNPolicy(model), eval_set, model)
    score_policy(
        "threshold_2.00",
        eval_env,
        lambda: ThresholdPolicy(theta=2.0),
        eval_set,
        None,
    )

    started = time.perf_counter()
    trace = TrainingTrace(model.learning_starts)
    model.learn(total_timesteps=args.timesteps, callback=trace, progress_bar=False)
    elapsed = time.perf_counter() - started
    actual = int(model.num_timesteps)
    rate = actual / elapsed if elapsed > 0 else float("nan")
    rewards = trace.episode_rewards
    recent = rewards[-100:]
    print(f"requested_timesteps {args.timesteps}")
    print(f"actual_timesteps {actual}")
    print(f"train_seconds {elapsed:.2f}")
    print(f"steps_per_second {rate:.1f}")
    print(f"completed_episodes {len(rewards)}")
    print(
        "train_ep_rew_all={all_rew} train_ep_rew_last100={recent} "
        "train_ep_profit_all={all_profit} train_ep_profit_last100={recent_profit}".format(
            all_rew=_format_float(float(np.mean(rewards)) if rewards else float("nan")),
            recent=_format_float(float(np.mean(recent)) if recent else float("nan")),
            all_profit=_format_float(
                float(np.mean(rewards)) * 100_000 if rewards else float("nan"), 1
            ),
            recent_profit=_format_float(
                float(np.mean(recent)) * 100_000 if recent else float("nan"), 1
            ),
        )
    )
    print(
        f"train_sunday={_counts(trace.sunday)} "
        f"train_sunday_warmup={_counts(trace.sunday_warmup)} "
        f"train_sunday_after_warmup={_counts(trace.sunday - trace.sunday_warmup)}"
    )
    buffer = model.replay_buffer
    buffer_size = int(buffer.size()) if buffer is not None else 0
    print(
        f"exploration_rate={_format_float(float(model.exploration_rate))} "
        f"n_updates={int(model._n_updates)} replay_size={buffer_size} "
        f"replay_capacity={model.buffer_size}"
    )
    metrics = _logged_metrics(model)
    if metrics:
        print(
            "  "
            + " ".join(f"{key}={_format_float(value, 6)}" for key, value in sorted(metrics.items()))
        )
    else:
        print("  dqn_logs=na")

    args.save.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.save)
    loaded = DQN.load(args.save, device="cpu")
    observations = _fixed_observations(eval_env, model, n_episodes=1)
    same = deterministic_actions(model, observations) == deterministic_actions(loaded, observations)
    print(f"save_load_match {same} n_obs {len(observations)} path {args.save}")
    if not same:
        return 1

    score_policy("dqn_trained", eval_env, lambda: DQNPolicy(loaded), eval_set, loaded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
