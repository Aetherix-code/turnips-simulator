"""Minimal Recurrent PPO training and the evaluation adapter for L1.

The observation is the same ``min`` vector used by memoryless PPO: 17 features
on L1 and 18 on four-week L2. SB3-Contrib 2.9 ``RecurrentPPO`` with ``MlpLstmPolicy`` gives the actor
its own LSTM and, by default, a separate critic LSTM (``shared_lstm=False``,
``enable_critic_lstm=True``). ``predict`` returns only the actor state.
``episode_start`` zeros that state inside the LSTM step.

One-week validation episodes call ``reset`` before Sunday, so the Sunday
decision always starts from an empty memory. Memory can still affect later
sell decisions in the same episode. This smoke run does not measure whether
that memory helps.
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.callbacks import BaseCallback

from turnip.agents.hyperparams import RecurrentPPOHyperparams, apply_ent_coef
from turnip.agents.ppo import PPOPolicy, action_probabilities, make_train_env
from turnip.baselines.threshold import ThresholdPolicy
from turnip.env import TurnipEnv
from turnip.eval_sets import build_split_set
from turnip.metrics import summarize_weeks
from turnip.rollout import run_policy

SMOKE_TIMESTEPS = 10_000
SMOKE_SEED = 42
MODEL_PATH = Path("results/models/ppo_l1_recurrent_smoke")
SMOKE_PPO_PATH = Path("results/models/ppo_l1_min_smoke.zip")
REWARD_SCALE = 100_000


def build_recurrent_ppo(
    env: TurnipEnv,
    *,
    seed: int = SMOKE_SEED,
    ent_coef: float | None = None,
    hyperparams: RecurrentPPOHyperparams | Mapping[str, Any] | None = None,
) -> RecurrentPPO:
    """Recurrent PPO with one environment and separate actor and critic LSTMs.

    Defaults match the historical smoke configuration, including
    ``lstm_hidden_size=64`` rather than the library default of 256.
    ``ent_coef=None`` keeps the configuration value.
    """
    config = apply_ent_coef(
        RecurrentPPOHyperparams.from_mapping(hyperparams), ent_coef, hyperparams
    )
    if not isinstance(config, RecurrentPPOHyperparams):
        raise TypeError("expected a Recurrent PPO configuration")
    return RecurrentPPO(
        "MlpLstmPolicy",
        env,
        device="cpu",
        seed=seed,
        verbose=0,
        **config.ppo_kwargs(),
    )


def assert_predict_integrity(model: RecurrentPPO) -> None:
    """Reject an instance-level ``predict`` before save or evaluation.

    ``model.predict = model.predict`` stores a bound method on the instance.
    ``RecurrentPPO.save`` pickles that method together with the model it is
    bound to. ``load`` then installs the method on a new model. Later updates
    to ``model.policy`` do not reach the pickled copy.
    """
    if "predict" in model.__dict__:
        raise RuntimeError(
            "model.predict is stored on the instance and would be pickled as a second model"
        )
    bound = model.predict
    if getattr(bound, "__self__", None) is not model:
        raise RuntimeError("model.predict is bound to a different model")


def release_shadowed_predict(model: RecurrentPPO) -> bool:
    """Drop a deserialized ``predict`` override and bind inference to this model."""
    shadowed = "predict" in model.__dict__
    if shadowed:
        del model.__dict__["predict"]
    assert_predict_integrity(model)
    return shadowed


def predict_current_policy(
    model: RecurrentPPO,
    observation: np.ndarray,
    state: tuple[np.ndarray, ...] | None = None,
    episode_start: np.ndarray | None = None,
    *,
    deterministic: bool = True,
):
    """Call the class ``predict`` method, ignoring any instance override."""
    return type(model).predict(model, observation, state, episode_start, deterministic)


def save_recurrent_ppo(model: RecurrentPPO, path: Path) -> None:
    """Save only when ``predict`` is the class method bound to this model."""
    assert_predict_integrity(model)
    model.save(path)


def load_recurrent_ppo(path: Path, env: TurnipEnv | None = None) -> RecurrentPPO:
    """Load a Recurrent PPO zip and detach a pickled ``predict`` override."""
    model = RecurrentPPO.load(path, env=env, device="cpu")
    release_shadowed_predict(model)
    return model


def _copy_predict_state(state):
    if state is None:
        return None
    if isinstance(state, tuple):
        return tuple(_copy_predict_state(part) for part in state)
    if isinstance(state, np.ndarray):
        return np.array(state, copy=True)
    return state


class RecurrentPPOPolicy:
    """Evaluation wrapper. The LSTM state lasts for one episode and nothing else."""

    name = "ppo_recurrent"

    def __init__(self, model: RecurrentPPO, *, trace: list | None = None) -> None:
        assert_predict_integrity(model)
        self.model = model
        self._trace = trace
        self._state: tuple[np.ndarray, ...] | None = None
        self._episode_start = True

    def reset(self, info: Mapping[str, object]) -> None:
        """Drop the LSTM state. ``info`` is accepted and ignored.

        The next ``act`` sends ``episode_start=True``. Later decisions in the
        same episode, including a later week, do not.
        """
        del info
        self._state = None
        self._episode_start = True

    def act(self, obs: np.ndarray, info: Mapping[str, object]) -> int:
        """Deterministic action from the public observation and the carried state."""
        del info
        episode_start = np.array([self._episode_start], dtype=bool)
        in_state = self._state
        action, state = predict_current_policy(
            self.model,
            np.asarray(obs),
            state=in_state,
            episode_start=episode_start,
            deterministic=True,
        )
        if self._trace is not None:
            self._trace.append(
                {
                    "episode_start": np.array(episode_start, copy=True),
                    "in_state": _copy_predict_state(in_state),
                    "out_state": _copy_predict_state(state),
                }
            )
        self._state = state
        self._episode_start = False
        return int(np.asarray(action).reshape(-1)[0])


class TrainingTrace(BaseCallback):
    """Record episode rewards and sampled Sunday actions. Does not evaluate."""

    def __init__(self) -> None:
        super().__init__(verbose=0)
        self.episode_rewards: list[float] = []
        self.sunday = np.zeros(5, dtype=int)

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
        return True


def _format_float(value: float, digits: int = 4) -> str:
    if value != value:  # NaN
        return "nan"
    return f"{value:.{digits}f}"


def _counts(values: np.ndarray) -> str:
    return ",".join(str(int(count)) for count in values)


def _schedule_value(schedule, progress: float = 1.0) -> float:
    if callable(schedule):
        return float(schedule(progress))
    return float(schedule)


def sunday_probabilities(model: RecurrentPPO, observations: np.ndarray) -> np.ndarray:
    """Categorical probabilities at episode start. The actor LSTM state is zero."""
    tensor, _vectorized = model.policy.obs_to_tensor(np.asarray(observations))
    batch = int(tensor.shape[0])
    layers, _one, hidden = model.policy.lstm_hidden_state_shape
    zeros = torch.zeros((layers, batch, hidden), device=model.device)
    episode_starts = torch.ones(batch, device=model.device)
    with torch.no_grad():
        distribution, _states = model.policy.get_distribution(
            tensor,
            (zeros, torch.zeros_like(zeros)),
            episode_starts,
        )
        probabilities = distribution.distribution.probs
    return probabilities.detach().cpu().numpy()


def score_policy(name: str, env: TurnipEnv, factory, eval_set, *, probabilities: np.ndarray | None) -> None:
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
    print(
        f"RESULT name={name} profit={_format_float(summary['mean_profit_bells'], 1)} "
        f"ratio={_format_float(summary['mean_profit_ratio'])} "
        f"losing={_format_float(summary['losing_share'], 3)} "
        f"cvar={_format_float(summary['cvar5_bells'], 1)} "
        f"buy={_format_float(purchase_frequency, 3)} "
        f"sunday={_counts(np.bincount(sunday_actions, minlength=5))} "
        f"sold={_format_float(sold, 1)} spoiled={_format_float(spoiled, 1)}"
    )
    if probabilities is not None:
        mean_probabilities = probabilities.mean(axis=0)
        print(
            "  sunday_probs="
            + " ".join(_format_float(float(prob)) for prob in mean_probabilities)
        )


def _sunday_observations(env: TurnipEnv, eval_set) -> np.ndarray:
    observations: list[np.ndarray] = []
    for weeks in eval_set.episodes():
        obs, _info = env.reset(options={"weeks": weeks})
        observations.append(np.array(obs, copy=True))
    return np.stack(observations)


def _logged_metrics(model: RecurrentPPO) -> dict[str, float]:
    logger = getattr(model, "_logger", None)
    if logger is None:
        return {}
    recorded: dict[str, float] = {}
    for key, value in logger.name_to_value.items():
        if key.startswith(("train/", "rollout/")):
            recorded[key] = float(value)
    return recorded


def _episode_actions(env: TurnipEnv, model: RecurrentPPO, weeks) -> list[int]:
    """One episode from a reset LSTM state."""
    obs, info = env.reset(options={"weeks": weeks})
    policy = RecurrentPPOPolicy(model)
    policy.reset(info)
    actions: list[int] = []
    terminated = truncated = False
    while not (terminated or truncated):
        actions.append(policy.act(obs, info))
        obs, _reward, terminated, truncated, info = env.step(actions[-1])
    return actions


def main() -> int:
    """Train the L1 smoke Recurrent PPO and compare it on 500 validation weeks."""
    eval_env = make_train_env()
    train_env = make_train_env()
    obs_shape = tuple(train_env.observation_space.shape)
    action_n = int(train_env.action_space.n)
    print(f"env_obs_shape {obs_shape} env_action Discrete({action_n})")
    if obs_shape != (17,) or action_n != 5:
        print("BLOCKER observation or action space does not match the Recurrent PPO setup")
        return 1

    eval_set = build_split_set("validation", level="L1", n_weeks=1, n_episodes=500)
    model = build_recurrent_ppo(train_env, seed=SMOKE_SEED)
    model_shape = tuple(model.observation_space.shape)
    model_actions = int(model.action_space.n)
    critic = model.policy.lstm_critic
    print(f"model_obs_shape {model_shape} model_action Discrete({model_actions})")
    if model_shape != (17,) or model_actions != 5:
        print("BLOCKER Recurrent PPO did not adopt the environment spaces")
        return 1
    print(eval_set.describe())
    print(
        "recurrent_ppo: MlpLstmPolicy L1 min neutral liquidate=off "
        f"lr={_schedule_value(model.learning_rate)} gamma={model.gamma} "
        f"gae_lambda={model.gae_lambda} n_steps={model.n_steps} "
        f"batch_size={model.batch_size} n_epochs={model.n_epochs} "
        f"clip_range={_schedule_value(model.clip_range)} vf_coef={model.vf_coef} "
        f"ent_coef={model.ent_coef} net_arch={model.policy_kwargs.get('net_arch')} "
        f"n_envs={model.env.num_envs} seed={SMOKE_SEED} device={model.device}"
    )
    print(
        "recurrent: "
        f"actor_lstm=True actor_layers={model.policy.lstm_actor.num_layers} "
        f"actor_hidden={model.policy.lstm_actor.hidden_size} "
        f"critic_lstm={critic is not None} "
        f"critic_layers={None if critic is None else critic.num_layers} "
        f"critic_hidden={None if critic is None else critic.hidden_size} "
        f"shared_lstm={model.policy.shared_lstm} "
        f"enable_critic_lstm={model.policy.enable_critic_lstm} "
        f"activation={model.policy.activation_fn.__name__}"
    )
    print(
        "library defaults: "
        f"clip_range_vf={model.clip_range_vf} normalize_advantage={model.normalize_advantage} "
        f"max_grad_norm={model.max_grad_norm} use_sde={model.use_sde} "
        f"sde_sample_freq={model.sde_sample_freq} target_kl={model.target_kl} "
        f"ortho_init={model.policy.ortho_init}"
    )
    print(
        "library default overridden: lstm_hidden_size 256 -> 64; "
        "batch_size 128 -> 64; gamma 0.99 -> 1.0"
    )
    print("deterministic scores use predict(obs, state, episode_start, deterministic=True)")
    print("sunday_probs use a zero actor state and episode_start=True on each Sunday observation")

    sunday_obs = _sunday_observations(eval_env, eval_set)
    score_policy(
        "recurrent_untrained",
        eval_env,
        lambda: RecurrentPPOPolicy(model),
        eval_set,
        probabilities=sunday_probabilities(model, sunday_obs),
    )
    score_policy(
        "threshold_2.00",
        eval_env,
        lambda: ThresholdPolicy(theta=2.0),
        eval_set,
        probabilities=None,
    )
    if SMOKE_PPO_PATH.exists():
        from stable_baselines3 import PPO

        smoke = PPO.load(SMOKE_PPO_PATH, device="cpu")
        smoke_probs = action_probabilities(smoke, sunday_obs)
        score_policy(
            "ppo_smoke",
            eval_env,
            lambda: PPOPolicy(smoke),
            eval_set,
            probabilities=smoke_probs,
        )
        print(f"ppo_smoke_steps {int(smoke.num_timesteps)} path {SMOKE_PPO_PATH}")
    else:
        print(f"ppo_smoke_missing {SMOKE_PPO_PATH}")

    started = time.perf_counter()
    trace = TrainingTrace()
    model.learn(total_timesteps=SMOKE_TIMESTEPS, callback=trace, progress_bar=False)
    elapsed = time.perf_counter() - started
    actual = int(model.num_timesteps)
    rewards = trace.episode_rewards
    recent = rewards[-100:]
    mean_all = float(np.mean(rewards)) if rewards else float("nan")
    mean_recent = float(np.mean(recent)) if recent else float("nan")
    print(f"requested_timesteps {SMOKE_TIMESTEPS}")
    print(f"actual_timesteps {actual}")
    print(f"train_seconds {elapsed:.2f}")
    print(f"steps_per_second {actual / elapsed if elapsed else float('nan'):.1f}")
    print(f"completed_episodes {len(rewards)}")
    print(
        f"train_ep_rew_all={_format_float(mean_all)} "
        f"train_ep_rew_last100={_format_float(mean_recent)} "
        f"train_ep_profit_all={_format_float(mean_all * REWARD_SCALE, 1)} "
        f"train_ep_profit_last100={_format_float(mean_recent * REWARD_SCALE, 1)}"
    )
    print(f"train_sunday={_counts(trace.sunday)}")
    print(f"n_updates={int(model._n_updates)} exploration_not_applicable")
    metrics = _logged_metrics(model)
    if metrics:
        print(
            "  "
            + " ".join(f"{key}={_format_float(value, 6)}" for key, value in sorted(metrics.items()))
        )

    if zip_exists(MODEL_PATH):
        print(f"BLOCKER refusing to overwrite {MODEL_PATH}")
        return 1
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    save_recurrent_ppo(model, MODEL_PATH)
    loaded = load_recurrent_ppo(MODEL_PATH)
    weeks = next(iter(eval_set.episodes()))
    same = _episode_actions(eval_env, model, weeks) == _episode_actions(eval_env, loaded, weeks)
    print(f"save_load_match {same} path {MODEL_PATH}")
    if not same:
        return 1

    score_policy(
        "recurrent_trained",
        eval_env,
        lambda: RecurrentPPOPolicy(loaded),
        eval_set,
        probabilities=sunday_probabilities(loaded, sunday_obs),
    )
    return 0


def zip_exists(path: Path) -> bool:
    saved = path if path.suffix == ".zip" else path.with_suffix(".zip")
    return saved.exists()


if __name__ == "__main__":
    raise SystemExit(main())
