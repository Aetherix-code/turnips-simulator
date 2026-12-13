"""Direct Recurrent PPO versus a selling-only curriculum.

``RecurrentPPO.load`` restores the policy, which includes the actor MLP, the
critic MLP, both LSTMs, and the Adam state. It also restores ``num_timesteps``
and ``_n_updates``. The rollout buffer is not in the zip. ``_setup_model``
builds a new empty buffer and replaces ``_last_lstm_states`` with zeros.

The saved ``_last_episode_starts`` flag can still say that the selling episode
was in progress, and ``_last_obs`` is cleared because load uses
``force_reset=True``. ``prepare_continuation`` clears the episode flag and the
LSTM state again. ``learn(..., reset_num_timesteps=False)`` then sees no
current observation, resets the new environment, and sets the first collected
step as an episode start. That start zeros the LSTM inside the recurrent
forward pass as well. Hidden state from the last selling episode is not used.
"""

from __future__ import annotations

import random
import time
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch
from sb3_contrib import RecurrentPPO
from sb3_contrib.common.recurrent.type_aliases import RNNStates
from stable_baselines3.common.callbacks import BaseCallback

from turnip.agents.ppo import due_milestones, make_train_env
from turnip.agents.ppo_recurrent import (
    RecurrentPPOPolicy,
    _counts,
    _format_float,
    _sunday_observations,
    build_recurrent_ppo,
    load_recurrent_ppo,
    save_recurrent_ppo,
    score_policy,
    sunday_probabilities,
)
from turnip.agents.selling_only import make_selling_env, rollout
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
DIRECT_PATH = Path("results/models/ppo_l1_recurrent_direct_200k")
SELLER_PATH = Path("results/models/ppo_l1_recurrent_sellonly_100k")
CURRICULUM_PATH = Path("results/models/ppo_l1_recurrent_curriculum_100k")
REWARD_SCALE = 100_000


def zip_path(path: Path) -> Path:
    return path if path.suffix == ".zip" else path.with_suffix(".zip")


def load_for_transfer(path: Path, env: TurnipEnv) -> RecurrentPPO:
    """Load a saved Recurrent PPO onto ``env`` without a saved rollout buffer.

    A pickled instance-level ``predict`` method is removed. The returned model's
    policy, optimizer, timestep counter, and update counter are the saved ones.
    """
    return load_recurrent_ppo(zip_path(path), env=env)


def prepare_continuation(model: RecurrentPPO) -> None:
    """Drop carried LSTM memory and mark the next collected step as a new episode.

    Network weights, Adam state, ``num_timesteps``, and ``_n_updates`` stay.
    """
    n_envs = int(model.n_envs)
    hidden = int(model.policy.lstm_actor.hidden_size)
    layers = int(model.policy.lstm_actor.num_layers)
    shape = (layers, n_envs, hidden)
    model._last_obs = None
    model._last_episode_starts = np.ones((n_envs,), dtype=bool)
    model._last_lstm_states = RNNStates(
        (torch.zeros(shape, device=model.device), torch.zeros(shape, device=model.device)),
        (torch.zeros(shape, device=model.device), torch.zeros(shape, device=model.device)),
    )


def policy_matches(left: RecurrentPPO, right: RecurrentPPO) -> bool:
    """True when both policies, including both LSTMs, have identical weights."""
    left_state = left.policy.state_dict()
    right_state = right.policy.state_dict()
    if left_state.keys() != right_state.keys():
        return False
    return all(
        torch.equal(left_state[key].detach().cpu(), right_state[key].detach().cpu())
        for key in left_state
    )


def optimizer_matches(left: RecurrentPPO, right: RecurrentPPO) -> bool:
    """True when both Adam states match, including the step counters."""
    left_state = left.policy.optimizer.state_dict()["state"]
    right_state = right.policy.optimizer.state_dict()["state"]
    if left_state.keys() != right_state.keys():
        return False
    for key in left_state:
        if left_state[key].keys() != right_state[key].keys():
            return False
        for name in left_state[key]:
            left_value = left_state[key][name]
            right_value = right_state[key][name]
            if torch.is_tensor(left_value):
                if not torch.equal(left_value.detach().cpu(), right_value.detach().cpu()):
                    return False
            elif left_value != right_value:
                return False
    return True


def lstm_state_is_zero(model: RecurrentPPO) -> bool:
    state = model._last_lstm_states
    tensors = (*state.pi, *state.vf)
    return all(torch.count_nonzero(tensor).item() == 0 for tensor in tensors)


def _reward_text(rewards: Sequence[float]) -> str:
    if not rewards:
        return "episodes=0 ep_rew_all=nan ep_rew_last100=nan ep_profit_all=nan"
    recent = rewards[-100:]
    mean_all = float(np.mean(rewards))
    mean_recent = float(np.mean(recent))
    return (
        f"episodes={len(rewards)} ep_rew_all={_format_float(mean_all)} "
        f"ep_rew_last100={_format_float(mean_recent)} "
        f"ep_profit_all={_format_float(mean_all * REWARD_SCALE, 1)} "
        f"ep_profit_last100={_format_float(mean_recent * REWARD_SCALE, 1)}"
    )


def _probe_sunday(model: RecurrentPPO, sunday_obs: np.ndarray) -> None:
    """Network Sunday decision from a zero actor state. Not an action taken in the wrapper."""
    probabilities = sunday_probabilities(model, sunday_obs)
    choices = probabilities.argmax(axis=1)
    mean_probabilities = probabilities.mean(axis=0)
    print(
        "  sunday_probe="
        + _counts(np.bincount(choices, minlength=5))
        + " sunday_probs="
        + " ".join(_format_float(float(prob)) for prob in mean_probabilities)
    )


class StageCallback(BaseCallback):
    """Evaluate after the update that crosses each absolute milestone."""

    def __init__(
        self,
        milestones: Sequence[int],
        evaluate: Callable[[int, list[float], float], None],
        *,
        started: float,
    ) -> None:
        super().__init__(verbose=0)
        self.milestones = list(milestones)
        self.evaluate = evaluate
        self.started = started
        self.done: set[int] = set()
        self.episode_rewards: list[float] = []
        self.eval_seconds = 0.0

    def _on_step(self) -> bool:
        for info in self.locals.get("infos") or []:
            episode = info.get("episode")
            if episode is not None:
                self.episode_rewards.append(float(episode["r"]))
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
        elapsed = time.perf_counter() - self.started - self.eval_seconds
        py_state = random.getstate()
        np_state = np.random.get_state()
        torch_state = torch.get_rng_state()
        training = bool(self.model.policy.training)
        eval_started = time.perf_counter()
        try:
            self.evaluate(steps, list(self.episode_rewards), elapsed)
        finally:
            self.eval_seconds += time.perf_counter() - eval_started
            random.setstate(py_state)
            np.random.set_state(np_state)
            torch.set_rng_state(torch_state)
            self.model.policy.set_training_mode(training)


def _require_absent(path: Path) -> None:
    saved = zip_path(path)
    if saved.exists():
        raise FileExistsError(f"refusing to overwrite {saved}")


def score_selling(name: str, env: SellingOnlyEnv, model: RecurrentPPO, eval_set) -> None:
    """Score the wrapper. Sunday is purchased by the wrapper, not by the agent."""
    frame, _actions = rollout(env, lambda: RecurrentPPOPolicy(model), eval_set, name)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
        summary = summarize_weeks(frame, n_boot=200)
    bought = frame["bought"].to_numpy()
    purchase_frequency = float((bought > 0).mean()) if bought.size else float("nan")
    sold = float(frame["sold"].to_numpy(dtype=np.float64).mean())
    spoiled = float(frame["spoiled"].to_numpy(dtype=np.float64).mean())
    print(
        f"RESULT name={name} profit={_format_float(summary['mean_profit_bells'], 1)} "
        f"ratio={_format_float(summary['mean_profit_ratio'])} "
        f"losing={_format_float(summary['losing_share'], 3)} "
        f"cvar={_format_float(summary['cvar5_bells'], 1)} "
        f"buy={_format_float(purchase_frequency, 3)} sunday=na "
        f"sold={_format_float(sold, 1)} spoiled={_format_float(spoiled, 1)}"
    )


def run_fresh_stage(
    *,
    name: str,
    model: RecurrentPPO,
    timesteps: int,
    checkpoints: Sequence[int],
    evaluate: Callable[[int, list[float], float], None],
    save_path: Path,
) -> StageCallback:
    """Train from step zero and save without touching an existing zip."""
    _require_absent(save_path)
    print(f"STAGE_START name={name} requested={timesteps} checkpoints={list(checkpoints)}")
    started = time.perf_counter()
    callback = StageCallback(checkpoints, evaluate, started=started)
    model.learn(total_timesteps=timesteps, callback=callback, progress_bar=False)
    wall = time.perf_counter() - started
    train_seconds = wall - callback.eval_seconds
    print(
        f"STAGE_END name={name} requested={timesteps} actual={int(model.num_timesteps)} "
        f"n_updates={int(model._n_updates)} train_seconds={train_seconds:.2f} "
        f"wall_seconds={wall:.2f} {_reward_text(callback.episode_rewards)}"
    )
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_recurrent_ppo(model, save_path)
    print(f"SAVED path={zip_path(save_path)}")
    return callback


def main() -> int:
    """Train direct Recurrent PPO and the two curriculum stages. Seed 42 only."""
    for path in (DIRECT_PATH, SELLER_PATH, CURRICULUM_PATH):
        _require_absent(path)

    eval_set = build_split_set("validation", level="L1", n_weeks=1, n_episodes=500)
    unrestricted_eval = make_train_env()
    selling_eval = make_selling_env()
    sunday_obs = _sunday_observations(unrestricted_eval, eval_set)
    print(eval_set.describe())
    print(
        "transfer: load restores actor, critic, both LSTMs, Adam, num_timesteps, "
        "and n_updates; the rollout buffer is new; prepare_continuation zeros "
        "the LSTM and sets episode_start before learn(reset_num_timesteps=False)"
    )
    print(
        "steps: each update collects 128 environment steps, so a requested "
        "budget ends on the first rollout boundary at or above that budget"
    )

    def unrestricted(name: str, model: RecurrentPPO) -> None:
        score_policy(
            name,
            unrestricted_eval,
            lambda: RecurrentPPOPolicy(model),
            eval_set,
            probabilities=sunday_probabilities(model, sunday_obs),
        )

    print("EVAL name=threshold")
    score_policy(
        "threshold_2.00",
        unrestricted_eval,
        lambda: ThresholdPolicy(theta=2.0),
        eval_set,
        probabilities=None,
    )

    direct = build_recurrent_ppo(make_train_env(), seed=42)
    print("EVAL name=direct steps=0")
    unrestricted("direct_0", direct)

    def direct_checkpoint(steps: int, rewards: list[float], train_seconds: float) -> None:
        print(f"EVAL name=direct steps={steps}")
        unrestricted(f"direct_{steps}", direct)
        print(f"  train_seconds={train_seconds:.2f} {_reward_text(rewards)}")

    run_fresh_stage(
        name="direct",
        model=direct,
        timesteps=DIRECT_STEPS,
        checkpoints=DIRECT_CHECKPOINTS,
        evaluate=direct_checkpoint,
        save_path=DIRECT_PATH,
    )

    seller = build_recurrent_ppo(make_selling_env(), seed=42)
    print("EVAL name=seller steps=0")
    score_selling("seller_0", selling_eval, seller, eval_set)
    _probe_sunday(seller, sunday_obs)

    def seller_checkpoint(steps: int, rewards: list[float], train_seconds: float) -> None:
        print(f"EVAL name=seller steps={steps}")
        score_selling(f"seller_{steps}", selling_eval, seller, eval_set)
        _probe_sunday(seller, sunday_obs)
        print(f"  train_seconds={train_seconds:.2f} {_reward_text(rewards)}")

    run_fresh_stage(
        name="seller",
        model=seller,
        timesteps=STAGE_STEPS,
        checkpoints=STAGE_CHECKPOINTS,
        evaluate=seller_checkpoint,
        save_path=SELLER_PATH,
    )

    loaded = load_for_transfer(SELLER_PATH, make_train_env())
    weights_match = policy_matches(loaded, seller)
    optim_match = optimizer_matches(loaded, seller)
    print(
        "TRANSFER "
        f"weights_match={weights_match} optimizer_match={optim_match} "
        f"loaded_steps={int(loaded.num_timesteps)} seller_steps={int(seller.num_timesteps)} "
        f"loaded_updates={int(loaded._n_updates)} seller_updates={int(seller._n_updates)} "
        f"lstm_zero_after_load={lstm_state_is_zero(loaded)} "
        f"rollout_pos={int(loaded.rollout_buffer.pos)} "
        f"last_obs_cleared={loaded._last_obs is None} "
        f"saved_episode_start={bool(np.asarray(loaded._last_episode_starts).reshape(-1)[0])}"
    )
    if not weights_match or not optim_match:
        print("BLOCKER transfer did not keep the networks or the optimizer")
        return 1
    if int(loaded.num_timesteps) != int(seller.num_timesteps):
        print("BLOCKER transfer did not keep the timestep counter")
        return 1
    if int(loaded._n_updates) != int(seller._n_updates):
        print("BLOCKER transfer did not keep the update counter")
        return 1

    prepare_continuation(loaded)
    print(
        "PREPARED "
        f"lstm_zero={lstm_state_is_zero(loaded)} "
        f"episode_start={bool(loaded._last_episode_starts.reshape(-1)[0])} "
        f"steps={int(loaded.num_timesteps)} updates={int(loaded._n_updates)}"
    )
    print("EVAL name=curriculum_before_finetune steps=0")
    unrestricted("curriculum_before_finetune", loaded)

    origin = int(loaded.num_timesteps)
    absolute_checkpoints = tuple(origin + target for target in STAGE_CHECKPOINTS)

    def finetune_checkpoint(steps: int, rewards: list[float], train_seconds: float) -> None:
        print(f"EVAL name=curriculum steps={steps} additional={steps - origin}")
        unrestricted(f"curriculum_{steps - origin}", loaded)
        print(f"  train_seconds={train_seconds:.2f} {_reward_text(rewards)}")

    print(
        f"STAGE_START name=finetune requested={STAGE_STEPS} origin={origin} "
        f"absolute_checkpoints={list(absolute_checkpoints)} reset_num_timesteps=False"
    )
    started = time.perf_counter()
    callback = StageCallback(absolute_checkpoints, finetune_checkpoint, started=started)
    loaded.learn(
        total_timesteps=STAGE_STEPS,
        callback=callback,
        progress_bar=False,
        reset_num_timesteps=False,
    )
    wall = time.perf_counter() - started
    train_seconds = wall - callback.eval_seconds
    print(
        f"STAGE_END name=finetune requested={STAGE_STEPS} "
        f"actual={int(loaded.num_timesteps)} additional={int(loaded.num_timesteps) - origin} "
        f"n_updates={int(loaded._n_updates)} train_seconds={train_seconds:.2f} "
        f"wall_seconds={wall:.2f} {_reward_text(callback.episode_rewards)}"
    )
    save_recurrent_ppo(loaded, CURRICULUM_PATH)
    print(f"SAVED path={zip_path(CURRICULUM_PATH)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
