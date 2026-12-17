"""Direct DQN versus a selling-only curriculum, with an explicit transfer.

``DQN.load`` restores the online Q-network, the target Q-network, and the Adam
state, because those live in the policy state dict and ``policy.optimizer``.
The replay buffer is excluded from the zip, and ``_setup_model`` creates an
empty one. ``num_timesteps`` and ``_n_calls`` are restored. The exploration
rate is not stored as a stage clock: ``learn`` recomputes it from
``num_timesteps / _total_timesteps``.

Continuing with ``reset_num_timesteps=False`` would therefore not do what this
experiment needs. The saved counter is already past ``learning_starts``, so
gradients would start on the first handful of new transitions. The combined
horizon would also already be past ``exploration_fraction``, so epsilon would
stay at its floor and Sunday purchases would barely be tried.

``finetune_unrestricted`` avoids that:

- The replay buffer is cleared, even though a normal zip already omits it.
  Fine-tuning samples only unrestricted transitions.
- ``learn(..., reset_num_timesteps=True)`` starts this stage's step counter at
  zero. ``learning_starts`` then collects 1,000 fresh transitions before the
  first gradient update, and epsilon decays across this stage alone.
- The loaded weights, target network, and Adam moments are left in place.
  ``_n_updates`` is not cleared, so the logged total keeps growing.
  ``load`` does reseed the RNGs with the saved seed.

The loaded object is a Double DQN: its target is
``Q_target(next, argmax_a Q_online(next, a))``. The transfer keeps the online
network, target network, and Adam state.
"""

from __future__ import annotations

import random
import time
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback

from turnip.agents.dqn import (
    DQNPolicy,
    _counts,
    _format_float,
    build_dqn,
    make_train_env,
    score_policy,
)
from turnip.agents.selling_only import rollout
from turnip.baselines.threshold import ThresholdPolicy
from turnip.env import TurnipEnv
from turnip.eval_sets import build_split_set
from turnip.metrics import summarize_weeks
from turnip.selling_only import SellingOnlyEnv

DIRECT_STEPS = 200_000
STAGE_STEPS = 100_000
STAGE_CHECKPOINTS = (25_000, 50_000, 75_000, 100_000)
DIRECT_CHECKPOINTS = (
    25_000,
    50_000,
    75_000,
    100_000,
    125_000,
    150_000,
    175_000,
    200_000,
)
DIRECT_PATH = Path("results/models/dqn_l1_hist_direct_200k")
SELLER_PATH = Path("results/models/dqn_l1_hist_sellonly_100k")
CURRICULUM_PATH = Path("results/models/dqn_l1_hist_curriculum_100k")
REWARD_SCALE = 100_000


def make_selling_env() -> SellingOnlyEnv:
    """The history L1 environment with Sunday bought by the wrapper."""
    return SellingOnlyEnv(make_train_env())


def zip_path(path: Path) -> Path:
    return path if path.suffix == ".zip" else path.with_suffix(".zip")


def optimizer_signature(model: DQN) -> tuple[int, float]:
    """Element count and sum of the Adam moments."""
    count = 0
    total = 0.0
    for slot in model.policy.optimizer.state_dict()["state"].values():
        for value in slot.values():
            if torch.is_tensor(value):
                count += int(value.numel())
                total += float(value.detach().float().sum())
    return count, total


def states_equal(left, right) -> bool:
    """True when two modules have identical parameter tensors."""
    left_state = left.state_dict()
    right_state = right.state_dict()
    if left_state.keys() != right_state.keys():
        return False
    return all(
        torch.equal(left_state[key].detach().cpu(), right_state[key].detach().cpu())
        for key in left_state
    )


def scheduled_epsilon(model: DQN, completed_fraction: float) -> float:
    """Epsilon after this fraction of the stage passed to ``learn``.

    Stable-Baselines3 feeds ``1 - completed_fraction`` to ``LinearSchedule``.
    The rate reaches ``exploration_final_eps`` once the completed fraction
    passes ``exploration_fraction``, then stays there.
    """
    return float(model.exploration_schedule(1.0 - completed_fraction))


def reset_replay_buffer(model: DQN) -> None:
    """Drop every stored transition. The allocated arrays stay in place."""
    if model.replay_buffer is None:
        raise RuntimeError("DQN has no replay buffer to reset")
    model.replay_buffer.reset()


def load_for_transfer(path: Path, env: TurnipEnv) -> DQN:
    """Load a saved DQN onto ``env`` without reading a replay-buffer file."""
    from turnip.agents.double_dqn import DoubleDQN

    return DoubleDQN.load(zip_path(path), env=env, device="cpu")


def finetune_unrestricted(
    model: DQN,
    timesteps: int,
    callback: BaseCallback | None = None,
) -> int:
    """Continue from loaded weights on a new stage clock and an empty buffer.

    Returns the gradient-update count from before this call. The count after
    ``learn`` includes the updates made here.
    """
    reset_replay_buffer(model)
    updates_before = int(model._n_updates)
    model.learn(
        total_timesteps=timesteps,
        callback=callback,
        progress_bar=False,
        reset_num_timesteps=True,
    )
    return updates_before


def _due(steps: int, milestones: Sequence[int], done: set[int]) -> list[int]:
    return [milestone for milestone in milestones if milestone not in done and steps >= milestone]


def _reward_text(rewards: Sequence[float]) -> str:
    if not rewards:
        return "ep_rew_all=nan ep_rew_last100=nan ep_profit_all=nan episodes=0"
    recent = rewards[-100:]
    mean_all = float(np.mean(rewards))
    mean_recent = float(np.mean(recent))
    return (
        f"episodes={len(rewards)} ep_rew_all={_format_float(mean_all)} "
        f"ep_rew_last100={_format_float(mean_recent)} "
        f"ep_profit_all={_format_float(mean_all * REWARD_SCALE, 1)} "
        f"ep_profit_last100={_format_float(mean_recent * REWARD_SCALE, 1)}"
    )


def score_selling(name: str, env: SellingOnlyEnv, model: DQN, eval_set) -> None:
    """Score a seller. Sunday is not an agent decision in this environment."""
    frame, actions = rollout(env, lambda: DQNPolicy(model), eval_set, name)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
        summary = summarize_weeks(frame, n_boot=200)
    bought = frame["bought"].to_numpy()
    purchase_frequency = float((bought > 0).mean()) if bought.size else float("nan")
    sold = float(frame["sold"].to_numpy(dtype=np.float64).mean())
    spoiled = float(frame["spoiled"].to_numpy(dtype=np.float64).mean())
    monday = np.bincount(actions[:, 0], minlength=5)
    print(
        f"RESULT name={name} profit={_format_float(summary['mean_profit_bells'], 1)} "
        f"ratio={_format_float(summary['mean_profit_ratio'])} "
        f"losing={_format_float(summary['losing_share'], 3)} "
        f"cvar={_format_float(summary['cvar5_bells'], 1)} "
        f"buy={_format_float(purchase_frequency, 3)} sunday=na "
        f"monday={_counts(monday)} purchase_fraction=na "
        f"sold={_format_float(sold, 1)} spoiled={_format_float(spoiled, 1)}"
    )


class StageCallback(BaseCallback):
    """Evaluate after the update that reaches each milestone, and record training."""

    def __init__(
        self,
        milestones: Sequence[int],
        evaluate: Callable[[int, list[float], np.ndarray, float], None],
        *,
        learning_starts: int,
        started: float,
    ) -> None:
        super().__init__(verbose=0)
        self.milestones = list(milestones)
        self.evaluate = evaluate
        self.learning_starts = learning_starts
        self.started = started
        self.done: set[int] = set()
        self.episode_rewards: list[float] = []
        self.sunday = np.zeros(5, dtype=int)
        self.sunday_warmup = np.zeros(5, dtype=int)
        self.eval_seconds = 0.0

    def _on_step(self) -> bool:
        for info in self.locals.get("infos") or []:
            episode = info.get("episode")
            if episode is not None:
                self.episode_rewards.append(float(episode["r"]))
            if int(info.get("phase", -1)) == 1 and info.get("last_action") is not None:
                action = int(info["last_action"])
                if 0 <= action < 5:
                    self.sunday[action] += 1
                    if int(self.num_timesteps) <= self.learning_starts:
                        self.sunday_warmup[action] += 1
        return True

    def _on_rollout_start(self) -> None:
        self._eval_due()

    def _on_training_end(self) -> None:
        self._eval_due()

    def _eval_due(self) -> None:
        steps = int(self.model.num_timesteps)
        due = _due(steps, self.milestones, self.done)
        if not due:
            return
        self.done.update(due)
        elapsed = time.perf_counter() - self.started - self.eval_seconds
        py_state = random.getstate()
        np_state = np.random.get_state()
        torch_state = torch.get_rng_state()
        training = bool(self.model.policy.training)
        eval_started = time.perf_counter()
        try:
            self.evaluate(steps, list(self.episode_rewards), self.sunday.copy(), elapsed)
        finally:
            self.eval_seconds += time.perf_counter() - eval_started
            random.setstate(py_state)
            np.random.set_state(np_state)
            torch.set_rng_state(torch_state)
            self.model.policy.set_training_mode(training)


def _print_train_state(
    model: DQN,
    *,
    steps: int,
    rewards: Sequence[float],
    sunday: np.ndarray,
    train_seconds: float,
) -> None:
    buffer = model.replay_buffer
    replay_size = int(buffer.size()) if buffer is not None else 0
    print(
        f"  steps={steps} exploration={_format_float(float(model.exploration_rate))} "
        f"replay={replay_size} n_updates={int(model._n_updates)} "
        f"train_seconds={train_seconds:.2f} {_reward_text(rewards)} "
        f"train_sunday={_counts(sunday)}"
    )


def _require_absent(path: Path) -> None:
    saved = zip_path(path)
    if saved.exists():
        raise FileExistsError(f"refusing to overwrite {saved}")


def run_fresh_stage(
    *,
    name: str,
    model: DQN,
    timesteps: int,
    checkpoints: Sequence[int],
    evaluate,
    save_path: Path,
) -> None:
    """Train a new stage from the model's current counter, which starts at zero."""
    _require_absent(save_path)
    print(f"STAGE_START name={name} requested={timesteps} checkpoints={list(checkpoints)}")
    started = time.perf_counter()
    callback = StageCallback(
        checkpoints,
        evaluate,
        learning_starts=int(model.learning_starts),
        started=started,
    )
    model.learn(
        total_timesteps=timesteps,
        callback=callback,
        progress_bar=False,
        reset_num_timesteps=True,
    )
    wall = time.perf_counter() - started
    train_seconds = wall - callback.eval_seconds
    actual = int(model.num_timesteps)
    print(
        f"STAGE_END name={name} requested={timesteps} actual={actual} "
        f"n_updates={int(model._n_updates)} "
        f"exploration={_format_float(float(model.exploration_rate))} "
        f"replay={int(model.replay_buffer.size()) if model.replay_buffer else 0} "
        f"train_seconds={train_seconds:.2f} wall_seconds={wall:.2f} "
        f"{_reward_text(callback.episode_rewards)} "
        f"train_sunday={_counts(callback.sunday)} "
        f"train_sunday_warmup={_counts(callback.sunday_warmup)}"
    )
    save_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(save_path)
    print(f"SAVED path={zip_path(save_path)}")


def main() -> int:
    """Train direct DQN for 200,000 steps and the two curriculum stages."""
    outputs = (DIRECT_PATH, SELLER_PATH, CURRICULUM_PATH)
    for path in outputs:
        _require_absent(path)

    eval_set = build_split_set("validation", level="L1", n_weeks=1, n_episodes=500)
    unrestricted_eval = make_train_env()
    selling_eval = make_selling_env()
    print(eval_set.describe())
    print(
        "transfer: load restores q_net, q_net_target, and Adam; "
        "the zip does not contain the replay buffer; "
        "finetune clears the buffer again and calls learn(reset_num_timesteps=True) "
        "so learning_starts and the epsilon schedule apply to the fine-tune stage"
    )
    print(
        "schedule: epsilon decays over the first exploration_fraction of the "
        "stage passed to learn, then stays at the final epsilon; "
        "the first learning_starts steps of each stage are uniform random"
    )
    direct = build_dqn(make_train_env(), seed=42)
    print(
        f"direct_epsilon_at_start={scheduled_epsilon(direct, 0.0):.4f} "
        "continued_200k_horizon_at_100k="
        f"{scheduled_epsilon(direct, 0.5):.4f}"
    )

    def unrestricted(name: str, model: DQN) -> None:
        score_policy(name, unrestricted_eval, lambda: DQNPolicy(model), eval_set, model)

    def selling(name: str, model: DQN) -> None:
        score_selling(name, selling_eval, model, eval_set)

    print("EVAL name=threshold")
    score_policy(
        "threshold_2.00",
        unrestricted_eval,
        lambda: ThresholdPolicy(theta=2.0),
        eval_set,
        None,
    )

    print("EVAL name=direct_before steps=0")
    unrestricted("direct_before", direct)

    def direct_checkpoint(steps, rewards, sunday, train_seconds):
        print(f"EVAL name=direct steps={steps}")
        unrestricted(f"direct_{steps}", direct)
        _print_train_state(
            direct, steps=steps, rewards=rewards, sunday=sunday, train_seconds=train_seconds
        )

    run_fresh_stage(
        name="direct",
        model=direct,
        timesteps=DIRECT_STEPS,
        checkpoints=DIRECT_CHECKPOINTS,
        evaluate=direct_checkpoint,
        save_path=DIRECT_PATH,
    )

    seller = build_dqn(make_selling_env(), seed=42)
    print("EVAL name=seller_before steps=0")
    selling("seller_before", seller)

    def seller_checkpoint(steps, rewards, sunday, train_seconds):
        print(f"EVAL name=seller steps={steps}")
        selling(f"seller_{steps}", seller)
        _print_train_state(
            seller, steps=steps, rewards=rewards, sunday=sunday, train_seconds=train_seconds
        )

    run_fresh_stage(
        name="seller",
        model=seller,
        timesteps=STAGE_STEPS,
        checkpoints=STAGE_CHECKPOINTS,
        evaluate=seller_checkpoint,
        save_path=SELLER_PATH,
    )

    loaded = load_for_transfer(SELLER_PATH, make_train_env())
    online_match = states_equal(loaded.q_net, seller.q_net)
    target_match = states_equal(loaded.q_net_target, seller.q_net_target)
    optim_match = optimizer_signature(loaded) == optimizer_signature(seller)
    replay_size = int(loaded.replay_buffer.size()) if loaded.replay_buffer else -1
    print(
        "TRANSFER "
        f"online_match={online_match} target_match={target_match} "
        f"optimizer_match={optim_match} optimizer={optimizer_signature(loaded)} "
        f"replay_size={replay_size} loaded_num_timesteps={int(loaded.num_timesteps)} "
        f"loaded_n_updates={int(loaded._n_updates)} loaded_n_calls={int(loaded._n_calls)} "
        f"learning_starts={int(loaded.learning_starts)} seed={loaded.seed}"
    )
    if not (online_match and target_match and optim_match and replay_size == 0):
        print("BLOCKER transfer did not restore the networks or did not start from an empty buffer")
        return 1

    print("EVAL name=curriculum_before_finetune steps=0")
    unrestricted("curriculum_before_finetune", loaded)
    updates_before = int(loaded._n_updates)

    def finetune_checkpoint(steps, rewards, sunday, train_seconds):
        print(f"EVAL name=curriculum steps={steps} absolute={STAGE_STEPS + steps}")
        unrestricted(f"curriculum_{steps}", loaded)
        _print_train_state(
            loaded, steps=steps, rewards=rewards, sunday=sunday, train_seconds=train_seconds
        )

    print(
        f"STAGE_START name=finetune requested={STAGE_STEPS} "
        f"checkpoints={list(STAGE_CHECKPOINTS)} reset_num_timesteps=True fresh_buffer=True"
    )
    started = time.perf_counter()
    callback = StageCallback(
        STAGE_CHECKPOINTS,
        finetune_checkpoint,
        learning_starts=int(loaded.learning_starts),
        started=started,
    )
    returned_updates = finetune_unrestricted(loaded, STAGE_STEPS, callback)
    wall = time.perf_counter() - started
    train_seconds = wall - callback.eval_seconds
    stage_updates = int(loaded._n_updates) - updates_before
    print(
        f"STAGE_END name=finetune requested={STAGE_STEPS} actual={int(loaded.num_timesteps)} "
        f"updates_before={returned_updates} stage_updates={stage_updates} "
        f"n_updates={int(loaded._n_updates)} "
        f"exploration={_format_float(float(loaded.exploration_rate))} "
        f"replay={int(loaded.replay_buffer.size()) if loaded.replay_buffer else 0} "
        f"train_seconds={train_seconds:.2f} wall_seconds={wall:.2f} "
        f"{_reward_text(callback.episode_rewards)} "
        f"train_sunday={_counts(callback.sunday)} "
        f"train_sunday_warmup={_counts(callback.sunday_warmup)}"
    )
    if returned_updates != updates_before:
        print("BLOCKER finetune did not report the pre-stage update count")
        return 1
    loaded.save(CURRICULUM_PATH)
    print(f"SAVED path={zip_path(CURRICULUM_PATH)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
