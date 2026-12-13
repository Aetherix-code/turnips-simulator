"""Fine-tune the selling-only PPO on the unrestricted environment.

The saved seller is loaded with Stable-Baselines3 ``PPO.load``. That restores
the network weights and the Adam state. It does not continue the pretraining
random stream: ``_setup_model`` calls ``set_random_seed`` with the saved seed.
``learn(..., reset_num_timesteps=False)`` then adds steps to the saved counter
instead of starting again at zero.
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList

from turnip.agents.ppo import (
    CheckpointEvalCallback,
    PPOPolicy,
    _format_float,
    _logged_train_metrics,
    action_probabilities,
    make_train_env,
)
from turnip.agents.selling_only import make_selling_env, rollout
from turnip.eval_sets import build_split_set
from turnip.metrics import summarize_weeks

PRETRAINED_PATH = Path("results/models/ppo_l1_sellonly_100k")
CURRICULUM_PATH = Path("results/models/ppo_l1_curriculum_100k")
ADDITIONAL_TARGETS = (10_000, 25_000, 50_000, 75_000, 100_000)


def load_pretrained(path: Path, env) -> PPO:
    """Load a saved PPO onto ``env`` without building a new policy."""
    return PPO.load(path, env=env, device="cpu")


def optimizer_signature(model: PPO) -> tuple[int, float]:
    """Number of optimizer-state elements and their sum, for a transfer check."""
    count = 0
    total = 0.0
    for slot in model.policy.optimizer.state_dict()["state"].values():
        for value in slot.values():
            if torch.is_tensor(value):
                count += int(value.numel())
                total += float(value.detach().float().sum())
    return count, total


def policy_signature(model: PPO) -> tuple[int, float]:
    count = 0
    total = 0.0
    for value in model.policy.state_dict().values():
        if torch.is_tensor(value):
            count += int(value.numel())
            total += float(value.detach().float().sum())
    return count, total


def _purchase_frequency(frame: pd.DataFrame) -> float:
    bought = frame["bought"].to_numpy()
    if bought.size == 0:
        return float("nan")
    return float((bought > 0).mean())


def unrestricted_rollout(env, model: PPO, eval_set) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, list[int]]:
    """Week results, Sunday observations, full action rows, and sells made while holding stock."""
    frame, actions = rollout(env, lambda: PPOPolicy(model), eval_set, "ppo_curriculum")
    sunday_obs: list[np.ndarray] = []
    held_sells: list[int] = []
    for weeks in eval_set.episodes():
        obs, info = env.reset(options={"weeks": weeks})
        sunday_obs.append(np.array(obs, copy=True))
        policy = PPOPolicy(model)
        policy.reset(info)
        terminated = truncated = False
        while not (terminated or truncated):
            phase = int(info["state"]["phase"])
            held = int(info["state"]["held"])
            action = policy.act(obs, info)
            if phase > 0 and held > 0:
                held_sells.append(action)
            obs, _reward, terminated, truncated, info = env.step(action)
    return frame, actions, np.stack(sunday_obs), held_sells


def report_unrestricted(
    name: str,
    frame: pd.DataFrame,
    actions: np.ndarray,
    sunday_obs: np.ndarray,
    held_sells: Sequence[int],
    model: PPO,
    *,
    additional_steps: int,
    target: str,
    episode_rewards: Sequence[float],
    sampled_sunday: np.ndarray | None,
    train_seconds: float | None,
) -> None:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
        summary = summarize_weeks(frame, n_boot=200)
    sunday = actions[:, 0]
    probabilities = action_probabilities(model, sunday_obs)
    mean_probabilities = probabilities.mean(axis=0)
    entropy = float(np.mean(np.sum(-probabilities * np.log(np.clip(probabilities, 1e-12, 1.0)), axis=1)))
    spent = float(frame["spent"].to_numpy(dtype=np.float64).mean())
    sold = float(frame["sold"].to_numpy(dtype=np.float64).mean())
    spoiled = float(frame["spoiled"].to_numpy(dtype=np.float64).mean())
    recent = episode_rewards[-100:]
    print(
        f"CHECKPOINT name={name} additional={additional_steps} target={target} "
        f"absolute={int(model.num_timesteps) if additional_steps or target == '0' else 'na'} "
        f"eval_episodes={int(summary['n_weeks'])}"
        f"{'' if train_seconds is None else f' train_seconds={train_seconds:.2f}'}"
    )
    print(
        "  det_profit={profit} det_ratio={ratio} det_losing={losing} det_cvar={cvar} "
        "buy_freq={buy} purchase_fraction={fraction} mean_spent={spent} "
        "mean_sold={sold} mean_spoiled={spoiled}".format(
            profit=_format_float(summary["mean_profit_bells"], 1),
            ratio=_format_float(summary["mean_profit_ratio"]),
            losing=_format_float(summary["losing_share"], 3),
            cvar=_format_float(summary["cvar5_bells"], 1),
            buy=_format_float(_purchase_frequency(frame), 3),
            fraction=_format_float(float(np.mean(sunday / 4.0)), 3),
            spent=_format_float(spent, 1),
            sold=_format_float(sold, 1),
            spoiled=_format_float(spoiled, 1),
        )
    )
    print(
        "  sunday_actions="
        + ",".join(str(int(count)) for count in np.bincount(sunday, minlength=5))
        + " sunday_probs="
        + " ".join(_format_float(float(prob)) for prob in mean_probabilities)
        + f" sunday_entropy={_format_float(entropy)}"
    )
    if held_sells:
        print(
            "  sell_when_held="
            + ",".join(str(int(count)) for count in np.bincount(held_sells, minlength=5))
            + f" n={len(held_sells)}"
        )
    else:
        print("  sell_when_held=none")
    if sampled_sunday is not None:
        mean_all = float(np.mean(episode_rewards)) if episode_rewards else float("nan")
        mean_recent = float(np.mean(recent)) if recent else float("nan")
        print(
            "  train_episodes={n} ep_rew_all={all_rew} ep_rew_last100={recent} "
            "train_sunday={sunday}".format(
                n=len(episode_rewards),
                all_rew=_format_float(mean_all),
                recent=_format_float(mean_recent),
                sunday=",".join(str(int(count)) for count in sampled_sunday),
            )
        )
    metrics = _logged_train_metrics(model)
    if metrics:
        print(
            "  pg_loss={pg} value_loss={value} entropy_loss={entropy} approx_kl={kl} "
            "clip_fraction={clip} explained_variance={explained} n_updates={updates}".format(
                pg=_format_float(metrics.get("train/policy_gradient_loss", float("nan")), 6),
                value=_format_float(metrics.get("train/value_loss", float("nan")), 6),
                entropy=_format_float(metrics.get("train/entropy_loss", float("nan")), 6),
                kl=_format_float(metrics.get("train/approx_kl", float("nan")), 6),
                clip=_format_float(metrics.get("train/clip_fraction", float("nan")), 6),
                explained=_format_float(metrics.get("train/explained_variance", float("nan")), 6),
                updates=_format_float(metrics.get("train/n_updates", float("nan")), 0),
            )
        )


def report_selling_skill(model: PPO, eval_set, label: str) -> None:
    """Score the current weights on the diagnostic wrapper, where Sunday is bought for the agent."""
    frame, actions = rollout(make_selling_env(), lambda: PPOPolicy(model), eval_set, label)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
        summary = summarize_weeks(frame, n_boot=200)
    sold = float(frame["sold"].to_numpy(dtype=np.float64).mean())
    spoiled = float(frame["spoiled"].to_numpy(dtype=np.float64).mean())
    print(
        f"SELLING_SKILL label={label} det_profit={_format_float(summary['mean_profit_bells'], 1)} "
        f"det_ratio={_format_float(summary['mean_profit_ratio'])} "
        f"det_losing={_format_float(summary['losing_share'], 3)} "
        f"det_cvar={_format_float(summary['cvar5_bells'], 1)} "
        f"mean_sold={_format_float(sold, 1)} mean_spoiled={_format_float(spoiled, 1)} "
        "sell_actions="
        + ",".join(str(int(count)) for count in np.bincount(actions.reshape(-1), minlength=5))
    )


def main() -> int:
    """Continue the saved seller for 100,000 unrestricted steps."""
    full_env = make_train_env()
    seller_env = make_selling_env()
    assert full_env.observation_space == seller_env.observation_space
    assert full_env.action_space == seller_env.action_space
    assert full_env.observation_space.shape == (17,)
    assert full_env.action_space.n == 5

    reference = PPO.load(PRETRAINED_PATH, device="cpu")
    model = load_pretrained(PRETRAINED_PATH, make_train_env())
    same_weights = policy_signature(reference) == policy_signature(model)
    same_optimizer = optimizer_signature(reference) == optimizer_signature(model)
    pretrained_steps = int(model.num_timesteps)
    print(
        "transfer "
        f"obs={tuple(model.observation_space.shape)} action={model.action_space.n} "
        f"weight_match={same_weights} optimizer_match={same_optimizer} "
        f"optimizer_elements={optimizer_signature(model)[0]} "
        f"num_timesteps={pretrained_steps} n_updates={int(model._n_updates)} seed={model.seed}"
    )
    print(
        "ppo: "
        f"lr={model.learning_rate} gamma={model.gamma} gae_lambda={model.gae_lambda} "
        f"n_steps={model.n_steps} batch_size={model.batch_size} n_epochs={model.n_epochs} "
        f"net_arch={model.policy_kwargs.get('net_arch')} ent_coef={model.ent_coef} "
        f"n_envs={model.env.num_envs} device={model.device}"
    )
    print(
        "timestep_counter=continued reset_num_timesteps=False "
        "rng=reseeded_to_saved_seed_during_load optimizer_state=restored_from_zip"
    )
    if not same_weights or not same_optimizer:
        return 1

    eval_set = build_split_set("validation", level="L1", n_weeks=1, n_episodes=500)
    print(eval_set.describe())
    print("unrestricted task: the agent chooses Sunday and all twelve sells")
    report_selling_skill(model, eval_set, "pretrained_on_wrapper")
    frame, actions, sunday_obs, held_sells = unrestricted_rollout(full_env, model, eval_set)
    report_unrestricted(
        "curriculum",
        frame,
        actions,
        sunday_obs,
        held_sells,
        model,
        additional_steps=0,
        target="0",
        episode_rewards=(),
        sampled_sunday=np.zeros(5, dtype=int),
        train_seconds=0.0,
    )

    milestones = [pretrained_steps + target for target in ADDITIONAL_TARGETS]
    started = time.perf_counter()

    def evaluate(steps: int, targets: Sequence[int], rewards, interval, elapsed) -> None:
        current, current_actions, current_sunday, current_held = unrestricted_rollout(
            full_env, model, eval_set
        )
        report_unrestricted(
            "curriculum",
            current,
            current_actions,
            current_sunday,
            current_held,
            model,
            additional_steps=int(steps) - pretrained_steps,
            target=",".join(str(target - pretrained_steps) for target in targets),
            episode_rewards=rewards,
            sampled_sunday=np.asarray(interval),
            train_seconds=elapsed,
        )

    callback = CheckpointEvalCallback(milestones, evaluate, started=started)
    model.learn(
        total_timesteps=100_000,
        callback=CallbackList([callback]),
        progress_bar=False,
        reset_num_timesteps=False,
    )
    wall = time.perf_counter() - started
    train_seconds = wall - callback.eval_seconds
    additional = int(model.num_timesteps) - pretrained_steps
    print(f"requested_additional_timesteps {100_000}")
    print(f"actual_additional_timesteps {additional}")
    print(f"absolute_timesteps {int(model.num_timesteps)}")
    print(f"completed_finetune_episodes {len(callback.episode_rewards)}")
    print(f"train_seconds {train_seconds:.2f}")
    print(f"eval_seconds {callback.eval_seconds:.2f}")
    print(f"wall_seconds {wall:.2f}")
    print(f"steps_per_second {additional / train_seconds if train_seconds else float('nan'):.1f}")
    print(f"n_updates_after {int(model._n_updates)}")
    report_selling_skill(model, eval_set, "finetuned_on_wrapper")

    CURRICULUM_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(CURRICULUM_PATH)
    loaded = PPO.load(CURRICULUM_PATH, device="cpu")
    probe, _info = full_env.reset(seed=0)
    original, _ = model.predict(probe, deterministic=True)
    restored, _ = loaded.predict(probe, deterministic=True)
    same = int(np.asarray(original).reshape(-1)[0]) == int(np.asarray(restored).reshape(-1)[0])
    print(f"save_load_match {same} path {CURRICULUM_PATH}")
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())
