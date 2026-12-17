"""Minimal PPO training and the evaluation adapter for L1.

The smoke configuration is a first check that learning, saving, and the
existing rollout agree. It is not a tuned agent.

``PPOHyperparams`` sets the historical values explicitly, including the
Stable-Baselines3 2.9 defaults ``n_epochs=10``, ``clip_range=0.2``,
``vf_coef=0.5``, and ``max_grad_norm=0.5``. These stay at the library values
unless a configuration overrides them:

- ``clip_range_vf=None``
- ``normalize_advantage=True``
- ``use_sde=False``
- ``sde_sample_freq=-1``
- ``target_kl=None``
- ``stats_window_size=100``
- ``tensorboard_log=None``
- ``verbose=0``

``--ent-coef`` still overrides entropy for the existing callers. A
configuration that sets a different ``ent_coef`` is rejected rather than
silently replaced.
"""

from __future__ import annotations

import argparse
import random
import time
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from turnip.agents.hyperparams import (
    PPOHyperparams,
    RecurrentPPOHyperparams,
    apply_ent_coef,
)
from turnip.baselines.threshold import ThresholdPolicy
from turnip.config import env_config_for
from turnip.env import TurnipEnv
from turnip.eval_sets import build_split_set
from turnip.metrics import summarize_weeks
from turnip.rollout import run_policy

SMOKE_TIMESTEPS = 10_000
SMOKE_SEED = 42
MODEL_PATH = Path("results/models/ppo_l1_min_smoke")
LONG_MODEL_PATH = Path("results/models/ppo_l1_min_100k")
TRAIN_METRIC_KEYS: tuple[str, ...] = (
    "train/entropy_loss",
    "train/policy_gradient_loss",
    "train/value_loss",
    "train/approx_kl",
    "train/clip_fraction",
    "train/loss",
    "train/explained_variance",
    "train/n_updates",
)


def make_train_env(
    level: str = "L1",
    *,
    obs_mode: str | None = None,
    belief_provider=None,
    seed: int | None = None,
) -> TurnipEnv:
    """Online training environment for L0, L1, L2 (4 weeks), or L2 (12 weeks).

    Parameters come from ``configs/env.yaml`` (``L0``, ``L1``, ``L2_4``,
    ``L2_12``). ``"L2"`` is an alias for ``L2_4``. ``obs_mode`` replaces the
    configured observation when an algorithm needs another view.
    ``belief_provider`` is forwarded for the ``belief`` observation ablation.
    ``reset`` draws new weeks; it does not replay a saved set.
    """
    keys = {
        "L0": "L0",
        "L1": "L1",
        "L2": "L2_4",
        "L2_4": "L2_4",
        "L2_12": "L2_12",
    }
    if level not in keys:
        raise ValueError(
            f"training level must be one of {sorted(keys)}, got {level!r}"
        )
    config = env_config_for(keys[level])
    if obs_mode is not None:
        config = replace(config, obs_mode=obs_mode)
    return config.to_env(seed=seed, belief_provider=belief_provider)


def build_ppo(
    env: TurnipEnv,
    *,
    seed: int = SMOKE_SEED,
    ent_coef: float | None = None,
    hyperparams: PPOHyperparams | Mapping[str, Any] | None = None,
) -> PPO:
    """PPO with one environment. Defaults match the historical smoke configuration.

    ``ent_coef=None`` keeps the configuration value, which defaults to ``0.0``.
    Pass a number to override entropy the way existing callers do.
    """
    if isinstance(hyperparams, RecurrentPPOHyperparams):
        raise TypeError("memoryless PPO does not accept a Recurrent PPO configuration")
    config = apply_ent_coef(PPOHyperparams.from_mapping(hyperparams), ent_coef, hyperparams)
    return PPO(
        "MlpPolicy",
        env,
        device="cpu",
        seed=seed,
        verbose=0,
        **config.ppo_kwargs(),
    )


class PPOPolicy:
    """Evaluation wrapper. ``predict`` sees the observation and nothing else."""

    name = "ppo"

    def __init__(self, model: PPO) -> None:
        self.model = model

    def reset(self, info: Mapping[str, object]) -> None:
        """No recurrent state. The argument is accepted and ignored."""
        return None

    def act(self, obs: np.ndarray, info: Mapping[str, object]) -> int:
        """Deterministic action. ``info`` is not forwarded to the network."""
        del info
        action, _state = self.model.predict(np.asarray(obs), deterministic=True)
        return int(np.asarray(action).reshape(-1)[0])


def _purchase_share(frame) -> float:
    bought = frame["bought"].to_numpy()
    if bought.size == 0:
        return float("nan")
    return float((bought > 0).mean())


def _print_summary(name: str, frame) -> None:
    # A policy that never buys leaves every profit ratio undefined. That is a
    # real summary, and nanmean warns on the empty slice.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
        summary = summarize_weeks(frame, n_boot=200)
    print(
        f"{name:<16}{summary['n_weeks']:>7d}"
        f"{summary['mean_profit_bells']:>12.1f}"
        f"{summary['mean_profit_ratio']:>10.4f}"
        f"{summary['losing_share']:>8.3f}"
        f"{summary['cvar5_bells']:>12.1f}"
        f"{_purchase_share(frame):>8.3f}"
    )


def _fixed_observations(env: TurnipEnv, model: PPO, n_episodes: int = 1) -> list[np.ndarray]:
    """Observations from the start of the validation stream, under this model."""
    eval_set = build_split_set("validation", level="L1", n_weeks=1, n_episodes=n_episodes)
    seen: list[np.ndarray] = []
    policy = PPOPolicy(model)
    for weeks in eval_set.episodes():
        obs, info = env.reset(options={"weeks": weeks})
        policy.reset(info)
        terminated = truncated = False
        while not (terminated or truncated):
            seen.append(np.array(obs, copy=True))
            action = policy.act(obs, info)
            obs, _reward, terminated, truncated, info = env.step(action)
    return seen


def deterministic_actions(model: PPO, observations: Sequence[np.ndarray]) -> list[int]:
    """Actions ``model`` returns for these observations with deterministic predict."""
    actions: list[int] = []
    for obs in observations:
        action, _state = model.predict(np.asarray(obs), deterministic=True)
        actions.append(int(np.asarray(action).reshape(-1)[0]))
    return actions


def due_milestones(steps: int, milestones: Sequence[int], done: set[int]) -> list[int]:
    """Milestones whose requested step count has been reached and not yet reported."""
    return [milestone for milestone in milestones if milestone not in done and steps >= milestone]


def action_probabilities(model: PPO, observations: np.ndarray) -> np.ndarray:
    """Categorical probabilities for a batch of observations. No sampling."""
    tensor, _vectorized = model.policy.obs_to_tensor(np.asarray(observations))
    with torch.no_grad():
        distribution = model.policy.get_distribution(tensor)
        probabilities = distribution.distribution.probs
    return probabilities.detach().cpu().numpy()


def _logged_train_metrics(model: PPO) -> dict[str, float]:
    """PPO log entries from the latest update. Empty before ``learn`` starts."""
    logger = getattr(model, "_logger", None)
    if logger is None:
        return {}
    values = logger.name_to_value
    return {key: float(values[key]) for key in TRAIN_METRIC_KEYS if key in values}


def _sunday_snapshot(
    env: TurnipEnv, model: PPO, eval_set
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic Sunday actions and probabilities on the fixed episodes.

    Sunday is the observation returned by ``reset``. Only that observation is
    passed to the network.
    """
    actions: list[int] = []
    observations: list[np.ndarray] = []
    policy = PPOPolicy(model)
    for weeks in eval_set.episodes():
        obs, info = env.reset(options={"weeks": weeks})
        policy.reset(info)
        actions.append(policy.act(obs, info))
        observations.append(np.array(obs, copy=True))
    probabilities = action_probabilities(model, np.stack(observations))
    return np.asarray(actions, dtype=int), probabilities


def _policy_sunday_actions(env: TurnipEnv, factory, eval_set) -> np.ndarray:
    """Deterministic Sunday action of any policy on each fixed episode."""
    actions: list[int] = []
    for weeks in eval_set.episodes():
        obs, info = env.reset(options={"weeks": weeks})
        policy = factory()
        policy.reset(info)
        actions.append(int(policy.act(obs, info)))
    return np.asarray(actions, dtype=int)


def _metric_row(frame, sunday_actions: np.ndarray) -> dict[str, float]:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
        summary = summarize_weeks(frame, n_boot=200)
    spent = frame["spent"].to_numpy(dtype=np.float64)
    return {
        "n_weeks": float(summary["n_weeks"]),
        "mean_profit_bells": summary["mean_profit_bells"],
        "mean_profit_ratio": summary["mean_profit_ratio"],
        "losing_share": summary["losing_share"],
        "cvar5_bells": summary["cvar5_bells"],
        "purchase_frequency": _purchase_share(frame),
        "mean_purchase_fraction": float(np.mean(sunday_actions / 4.0)),
        "mean_spent": float(np.mean(spent)) if spent.size else float("nan"),
    }


def _format_float(value: float, digits: int = 4) -> str:
    if value != value:  # NaN
        return "nan"
    return f"{value:.{digits}f}"


def report_checkpoint(
    model: PPO,
    eval_env: TurnipEnv,
    eval_set,
    *,
    actual_steps: int,
    targets: Sequence[int],
    episode_rewards: Sequence[float],
    train_sunday_interval: Sequence[int],
    train_seconds: float,
) -> None:
    """Score the deterministic policy and record the training distribution."""
    frame = run_policy(eval_env, lambda: PPOPolicy(model), eval_set, policy_name="ppo")
    sunday_actions, probabilities = _sunday_snapshot(eval_env, model, eval_set)
    counts = np.bincount(sunday_actions, minlength=5)
    mean_probabilities = probabilities.mean(axis=0)
    entropy = float(
        np.mean(np.sum(-probabilities * np.log(np.clip(probabilities, 1e-12, 1.0)), axis=1))
    )
    row = _metric_row(frame, sunday_actions)
    recent = episode_rewards[-100:]
    metrics = _logged_train_metrics(model)
    target_text = ",".join(str(target) for target in targets) if targets else "0"
    print(
        f"CHECKPOINT actual={actual_steps} target={target_text} "
        f"eval_episodes={int(row['n_weeks'])} eval_decisions={int(row['n_weeks']) * 13} "
        f"train_seconds={train_seconds:.2f}"
    )
    print(
        "  det_profit={profit} det_ratio={ratio} det_losing={losing} det_cvar={cvar} "
        "det_buy_freq={buy} det_sunday={sunday} det_purchase_fraction={fraction} "
        "det_mean_spent={spent}".format(
            profit=_format_float(row["mean_profit_bells"], 1),
            ratio=_format_float(row["mean_profit_ratio"]),
            losing=_format_float(row["losing_share"], 3),
            cvar=_format_float(row["cvar5_bells"], 1),
            buy=_format_float(row["purchase_frequency"], 3),
            sunday=",".join(str(int(count)) for count in counts),
            fraction=_format_float(row["mean_purchase_fraction"], 3),
            spent=_format_float(row["mean_spent"], 1),
        )
    )
    print(
        "  sunday_probs={probs} sunday_entropy={entropy} mode_matches_det={matches}".format(
            probs=" ".join(_format_float(float(prob)) for prob in mean_probabilities),
            entropy=_format_float(entropy),
            matches=int(np.sum(np.argmax(probabilities, axis=1) == sunday_actions)),
        )
    )
    mean_all = float(np.mean(episode_rewards)) if episode_rewards else float("nan")
    mean_recent = float(np.mean(recent)) if recent else float("nan")
    print(
        "  train_episodes={n} ep_rew_all={all_rew} ep_rew_last100={recent} "
        "train_sunday_since_prev={sunday}".format(
            n=len(episode_rewards),
            all_rew=_format_float(mean_all),
            recent=_format_float(mean_recent),
            sunday=",".join(str(int(count)) for count in train_sunday_interval),
        )
    )
    if metrics:
        print(
            "  ppo_loss={loss} pg_loss={pg} value_loss={value} entropy_loss={entropy} "
            "approx_kl={kl} clip_fraction={clip} explained_variance={explained} "
            "n_updates={updates}".format(
                loss=_format_float(metrics.get("train/loss", float("nan")), 6),
                pg=_format_float(metrics.get("train/policy_gradient_loss", float("nan")), 6),
                value=_format_float(metrics.get("train/value_loss", float("nan")), 6),
                entropy=_format_float(metrics.get("train/entropy_loss", float("nan")), 6),
                kl=_format_float(metrics.get("train/approx_kl", float("nan")), 6),
                clip=_format_float(metrics.get("train/clip_fraction", float("nan")), 6),
                explained=_format_float(metrics.get("train/explained_variance", float("nan")), 6),
                updates=_format_float(metrics.get("train/n_updates", float("nan")), 0),
            )
        )
    else:
        print("  ppo_loss=na (no update yet)")


class CheckpointEvalCallback(BaseCallback):
    """Evaluate after the update that consumes the rollout crossing each milestone.

    Evaluation uses a separate environment. Global RNGs are restored so the
    callback does not change the actions sampled during training.
    """

    def __init__(
        self,
        milestones: Sequence[int],
        evaluate,
        *,
        started: float,
    ) -> None:
        super().__init__(verbose=0)
        self.milestones = list(milestones)
        self.evaluate = evaluate
        self.started = started
        self.done: set[int] = set()
        self.episode_rewards: list[float] = []
        self.sunday_interval = np.zeros(5, dtype=int)
        self.eval_seconds = 0.0

    def _on_step(self) -> bool:
        infos = self.locals.get("infos") or []
        for info in infos:
            episode = info.get("episode")
            if episode is not None:
                self.episode_rewards.append(float(episode["r"]))
            # The step that just left Sunday reports phase 1 and that action.
            if int(info.get("phase", -1)) == 1 and info.get("last_action") is not None:
                action = int(info["last_action"])
                if 0 <= action < 5:
                    self.sunday_interval[action] += 1
        return True

    def _on_rollout_start(self) -> None:
        self._eval_due()

    def _on_training_end(self) -> None:
        self._eval_due()

    def _eval_due(self) -> None:
        steps = int(self.model.num_timesteps)
        due = due_milestones(steps, self.milestones, self.done)
        if not due:
            return
        self.done.update(due)
        interval = self.sunday_interval.copy()
        self.sunday_interval[:] = 0
        elapsed = time.perf_counter() - self.started - self.eval_seconds
        py_state = random.getstate()
        np_state = np.random.get_state()
        torch_state = torch.get_rng_state()
        training = bool(self.model.policy.training)
        eval_started = time.perf_counter()
        try:
            self.evaluate(
                steps,
                due,
                list(self.episode_rewards),
                interval,
                elapsed,
            )
        finally:
            self.eval_seconds += time.perf_counter() - eval_started
            random.setstate(py_state)
            np.random.set_state(np_state)
            torch.set_rng_state(torch_state)
            self.model.policy.set_training_mode(training)


def main(argv: Sequence[str] | None = None) -> int:
    """Train the L1 smoke PPO and compare it with the threshold on 500 validation weeks."""
    parser = argparse.ArgumentParser(description="Smoke-test PPO on L1.")
    parser.add_argument("--timesteps", type=int, default=SMOKE_TIMESTEPS)
    parser.add_argument("--seed", type=int, default=SMOKE_SEED)
    parser.add_argument("--ent-coef", type=float, default=0.0)
    parser.add_argument("--n-episodes", type=int, default=500)
    parser.add_argument("--save", type=Path, default=MODEL_PATH)
    parser.add_argument(
        "--checkpoints",
        type=str,
        default="",
        help="Comma-separated step targets. Evaluation runs after the update that crosses each one.",
    )
    args = parser.parse_args(argv)
    checkpoints = [int(part) for part in args.checkpoints.split(",") if part.strip()]

    eval_env = make_train_env()
    eval_set = build_split_set(
        "validation", level="L1", n_weeks=1, n_episodes=args.n_episodes
    )
    train_env = make_train_env()
    model = build_ppo(train_env, seed=args.seed, ent_coef=args.ent_coef)

    print(eval_set.describe())
    print(
        "ppo: MlpPolicy L1 min neutral liquidate=off "
        f"lr={model.learning_rate} gamma={model.gamma} gae_lambda={model.gae_lambda} "
        f"n_steps={model.n_steps} batch_size={model.batch_size} n_epochs={model.n_epochs} "
        f"net_arch={model.policy_kwargs.get('net_arch')} n_envs={model.env.num_envs} "
        f"ent_coef={model.ent_coef} seed={args.seed} device={model.device}"
    )
    print(
        "library defaults: "
        f"clip_range={model.clip_range} clip_range_vf={model.clip_range_vf} "
        f"normalize_advantage={model.normalize_advantage} "
        f"vf_coef={model.vf_coef} max_grad_norm={model.max_grad_norm} "
        f"use_sde={model.use_sde} sde_sample_freq={model.sde_sample_freq} "
        f"target_kl={model.target_kl}"
    )
    print(
        f"{'policy':<16}{'weeks':>7}{'profit':>12}{'ratio':>10}"
        f"{'loss':>8}{'cvar5':>12}{'buy%':>8}"
    )
    if checkpoints:
        if args.save == MODEL_PATH:
            args.save = LONG_MODEL_PATH if args.ent_coef == 0.0 else Path(
                f"results/models/ppo_l1_min_100k_ent{args.ent_coef:g}"
            )
        print(f"checkpoints {checkpoints}")
        print(f"save_path {args.save}")
        print("deterministic scores use predict(obs, deterministic=True)")
        print("sunday_probs are the categorical distribution on the same public Sunday observations")
        threshold = run_policy(
            eval_env,
            lambda: ThresholdPolicy(theta=2.0),
            eval_set,
            policy_name="threshold_2.00",
        )
        threshold_actions = _policy_sunday_actions(
            eval_env, lambda: ThresholdPolicy(theta=2.0), eval_set
        )
        threshold_row = _metric_row(threshold, threshold_actions)
        print(
            "  threshold_sunday="
            + ",".join(str(int(count)) for count in np.bincount(threshold_actions, minlength=5))
        )
        print(
            "THRESHOLD actual=na target=na "
            f"eval_episodes={int(threshold_row['n_weeks'])} "
            f"det_profit={_format_float(threshold_row['mean_profit_bells'], 1)} "
            f"det_ratio={_format_float(threshold_row['mean_profit_ratio'])} "
            f"det_losing={_format_float(threshold_row['losing_share'], 3)} "
            f"det_cvar={_format_float(threshold_row['cvar5_bells'], 1)} "
            f"det_buy_freq={_format_float(threshold_row['purchase_frequency'], 3)} "
            f"det_purchase_fraction={_format_float(threshold_row['mean_purchase_fraction'], 3)} "
            f"det_mean_spent={_format_float(threshold_row['mean_spent'], 1)}"
        )
        report_checkpoint(
            model,
            eval_env,
            eval_set,
            actual_steps=0,
            targets=(0,),
            episode_rewards=(),
            train_sunday_interval=(0, 0, 0, 0, 0),
            train_seconds=0.0,
        )
        started = time.perf_counter()
        callback = CheckpointEvalCallback(
            checkpoints,
            lambda steps, due, rewards, interval, elapsed: report_checkpoint(
                model,
                eval_env,
                eval_set,
                actual_steps=steps,
                targets=due,
                episode_rewards=rewards,
                train_sunday_interval=interval,
                train_seconds=elapsed,
            ),
            started=started,
        )
        model.learn(total_timesteps=args.timesteps, callback=callback, progress_bar=False)
        wall = time.perf_counter() - started
        actual = int(model.num_timesteps)
        train_seconds = wall - callback.eval_seconds
        rate = actual / train_seconds if train_seconds > 0 else float("nan")
        print(f"requested_timesteps {args.timesteps}")
        print(f"actual_timesteps {actual}")
        print(f"train_seconds {train_seconds:.2f}")
        print(f"eval_seconds {callback.eval_seconds:.2f}")
        print(f"wall_seconds {wall:.2f}")
        print(f"steps_per_second {rate:.1f}")
        args.save.parent.mkdir(parents=True, exist_ok=True)
        model.save(args.save)
        loaded = PPO.load(args.save, device="cpu")
        observations = _fixed_observations(eval_env, model, n_episodes=1)
        same = deterministic_actions(model, observations) == deterministic_actions(
            loaded, observations
        )
        print(f"save_load_match {same} n_obs {len(observations)} path {args.save}")
        return 0 if same else 1

    untrained = run_policy(
        eval_env, lambda: PPOPolicy(model), eval_set, policy_name="ppo_untrained"
    )
    _print_summary("ppo_untrained", untrained)

    started = time.perf_counter()
    model.learn(total_timesteps=args.timesteps, progress_bar=False)
    elapsed = time.perf_counter() - started
    actual = int(model.num_timesteps)
    rate = actual / elapsed if elapsed > 0 else float("nan")
    print(f"requested_timesteps {args.timesteps}")
    print(f"actual_timesteps {actual}")
    print(f"train_seconds {elapsed:.2f}")
    print(f"steps_per_second {rate:.1f}")

    args.save.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.save)
    loaded = PPO.load(args.save, device="cpu")
    observations = _fixed_observations(eval_env, model, n_episodes=1)
    original = deterministic_actions(model, observations)
    restored = deterministic_actions(loaded, observations)
    same = original == restored
    print(f"save_load_match {same} n_obs {len(observations)} path {args.save}")
    if not same:
        return 1

    trained = run_policy(
        eval_env, lambda: PPOPolicy(model), eval_set, policy_name="ppo_trained"
    )
    threshold = run_policy(
        eval_env, lambda: ThresholdPolicy(theta=2.0), eval_set, policy_name="threshold_2.00"
    )
    _print_summary("ppo_trained", trained)
    _print_summary("threshold_2.00", threshold)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
