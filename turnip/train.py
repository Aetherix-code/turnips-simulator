"""Train one DQN, PPO, or Recurrent PPO policy for a report level.

The module is the single training entry point used by the Optuna search, the
multi-seed confirmation, and the ablation runs. Training is either direct
(one ``learn`` call) or, for L1, the curriculum used by the frozen project:
100k steps on the selling-only environment followed by 100k unrestricted
steps. Every run saves its configuration next to its results.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from turnip.agents.double_dqn import DoubleDQN
from turnip.agents.dqn import build_dqn
from turnip.agents.dqn_curriculum import reset_replay_buffer
from turnip.agents.hyperparams import (
    DQNHyperparams,
    PPOHyperparams,
    RecurrentPPOHyperparams,
)
from turnip.agents.ppo import build_ppo
from turnip.agents.ppo_recurrent import (
    assert_predict_integrity,
    build_recurrent_ppo,
    load_recurrent_ppo,
    save_recurrent_ppo,
)
from turnip.agents.ppo_recurrent_curriculum import prepare_continuation
from turnip.agents.trial_eval import preserve_training_state
from turnip.evaluate import (
    ALGORITHMS,
    LEVELS,
    build_eval_set,
    evaluate_model,
    make_env,
    score_frame,
)

LEVEL_KEYS: tuple[str, ...] = ("L0", "L1", "L2_4", "L2_12")
DEFAULT_STEPS: dict[str, int] = {
    "L0": 100_000,
    "L1": 200_000,
    "L2_4": 200_000,
    "L2_12": 200_000,
}
CURRICULUM_LEVELS = frozenset({"L0", "L1"})
DEFAULT_CURVE_EVERY = 20_000
DEFAULT_CURVE_EPISODES = 50
HYPERPARAM_CLASSES = {
    "dqn": DQNHyperparams,
    "ppo": PPOHyperparams,
    "ppo_recurrent": RecurrentPPOHyperparams,
}


def _hyperparams_object(algorithm: str, mapping: Mapping[str, Any] | None):
    if algorithm not in HYPERPARAM_CLASSES:
        raise ValueError(f"unknown algorithm {algorithm!r}")
    return HYPERPARAM_CLASSES[algorithm].from_mapping(mapping)


def read_hyperparams(path: str | Path, algorithm: str) -> dict[str, Any]:
    """Read a hyperparameter object from JSON/YAML.

    Accepts either a full effective dictionary, a partial mapping, or the
    ``best_config.json`` shape written by :mod:`turnip.tune`.
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    payload = json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)
    if not isinstance(payload, Mapping):
        raise ValueError(f"{path} must contain a mapping")
    for key in ("effective", "best_params", "params", "defaults"):
        candidate = payload.get(key)
        if isinstance(candidate, Mapping):
            payload = candidate
            break
    return _hyperparams_object(algorithm, payload).to_dict()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, default=str)
        handle.write("\n")


def build_model(algorithm: str, env, seed: int, hyperparams: Mapping[str, Any] | None):
    """Build the SB3 model for one algorithm."""
    params = _hyperparams_object(algorithm, hyperparams)
    if algorithm == "dqn":
        return build_dqn(env, seed=seed, hyperparams=params)
    if algorithm == "ppo":
        return build_ppo(env, seed=seed, hyperparams=params)
    if algorithm == "ppo_recurrent":
        return build_recurrent_ppo(env, seed=seed, hyperparams=params)
    raise ValueError(f"unknown algorithm {algorithm!r}")


def save_model(algorithm: str, model, path: Path) -> Path:
    """Save a model with the format its loader expects."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix != ".zip":
        path = path.with_suffix(".zip")
    if algorithm == "ppo_recurrent":
        assert_predict_integrity(model)
        save_recurrent_ppo(model, path)
        assert_predict_integrity(model)
    else:
        model.save(path)
    return path


def load_model(algorithm: str, path: Path, env):
    """Load a saved model onto ``env``."""
    path = Path(path)
    if algorithm == "dqn":
        return DoubleDQN.load(path, env=env, device="cpu")
    if algorithm == "ppo":
        return PPO.load(path, env=env, device="cpu")
    if algorithm == "ppo_recurrent":
        model = load_recurrent_ppo(path, env=env)
        assert_predict_integrity(model)
        return model
    raise ValueError(f"unknown algorithm {algorithm!r}")


def validation_metrics(
    model,
    *,
    algorithm: str,
    level_key: str,
    obs_mode: str,
    n_episodes: int,
    belief_settings: Mapping[str, Any] | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Score a model on a fixed validation slice without changing training state."""
    eval_set = build_eval_set(level_key, "validation", n_episodes=n_episodes)

    def _run() -> dict[str, Any]:
        frame = evaluate_model(
            model,
            algorithm,
            level_key,
            eval_set,
            obs_mode=obs_mode,
            policy_name=f"validation_{algorithm}",
            belief_settings=belief_settings,
            seed=seed,
        )
        _episodes, summary = score_frame(frame, level_key)
        return summary

    return preserve_training_state(model, _run)


class CurveCallback(BaseCallback):
    """Evaluate the current policy at fixed environment-step milestones."""

    def __init__(
        self,
        *,
        algorithm: str,
        level_key: str,
        obs_mode: str,
        n_episodes: int,
        every: int,
        offset: int = 0,
        next_milestone: int | None = None,
        belief_settings: Mapping[str, Any] | None = None,
        seed: int = 0,
    ) -> None:
        super().__init__(verbose=0)
        self.algorithm = algorithm
        self.level_key = level_key
        self.obs_mode = obs_mode
        self.n_episodes = int(n_episodes)
        self.every = int(every)
        self.offset = int(offset)
        self.belief_settings = belief_settings
        self.seed = int(seed)
        self.records: list[dict[str, Any]] = []
        self._next = self.every if next_milestone is None else int(next_milestone)
        self._last_step = -1

    def _record(self, step: int) -> None:
        if step == self._last_step:
            return
        started = time.perf_counter()
        summary = validation_metrics(
            self.model,
            algorithm=self.algorithm,
            level_key=self.level_key,
            obs_mode=self.obs_mode,
            n_episodes=self.n_episodes,
            belief_settings=self.belief_settings,
            seed=self.seed,
        )
        self.records.append(
            {
                "step": int(step),
                "seconds": time.perf_counter() - started,
                **summary,
            }
        )
        self._last_step = int(step)

    def _on_step(self) -> bool:
        step = self.offset + int(self.num_timesteps)
        while self._next <= step:
            self._record(step)
            self._next += self.every
        return True

    def _on_training_end(self) -> None:
        step = self.offset + int(self.num_timesteps)
        if step != self._last_step:
            self._record(step)


def _protocol_default(level_key: str) -> str:
    return "curriculum" if level_key in CURRICULUM_LEVELS else "direct"


def train_run(
    *,
    algorithm: str,
    level_key: str,
    seed: int,
    hyperparams: Mapping[str, Any] | None = None,
    steps: int | None = None,
    obs_mode: str | None = None,
    protocol: str | None = None,
    belief_settings: Mapping[str, Any] | None = None,
    curve_every: int = 0,
    curve_episodes: int = DEFAULT_CURVE_EPISODES,
    output_dir: Path | None = None,
    save: bool = True,
) -> dict[str, Any]:
    """Train one policy and return its model, final metrics, and learning curve.

    ``curve_every=0`` disables the validation callback (used by the Optuna
    search). ``protocol`` is normally ``curriculum`` for L1 and ``direct``
    elsewhere.
    """
    if algorithm not in ALGORITHMS:
        raise ValueError(f"algorithm must be one of {ALGORITHMS}, got {algorithm!r}")
    if level_key not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}, got {level_key!r}")
    total_steps = int(DEFAULT_STEPS[level_key] if steps is None else steps)
    if total_steps < 1:
        raise ValueError(f"steps must be positive, got {total_steps}")
    mode = (
        "pattern_known"
        if level_key == "L0" and obs_mode is None
        else (
            obs_mode
            if obs_mode is not None
            else (
                "hist"
                if algorithm == "dqn"
                else "min"
            )
        )
    )
    training_protocol = _protocol_default(level_key) if protocol is None else protocol
    if training_protocol not in {"direct", "curriculum"}:
        raise ValueError(f"protocol must be direct or curriculum, got {training_protocol!r}")
    if training_protocol == "curriculum" and level_key not in CURRICULUM_LEVELS:
        raise ValueError(
            f"the curriculum protocol is not defined for {level_key!r}"
        )

    started = time.perf_counter()
    torch.set_num_threads(1)
    extra_actual_steps = 0
    curve_records: list[dict[str, Any]] = []

    def callback_for(
        model, *, offset: int, next_milestone: int | None = None
    ) -> CurveCallback | None:
        if curve_every <= 0:
            return None
        callback = CurveCallback(
            algorithm=algorithm,
            level_key=level_key,
            obs_mode=mode,
            n_episodes=curve_episodes,
            every=curve_every,
            offset=offset,
            next_milestone=next_milestone,
            belief_settings=belief_settings,
            seed=seed,
        )
        return callback

    if training_protocol == "curriculum":
        stage1 = total_steps // 2
        stage2 = total_steps - stage1
        from turnip.selling_only import SellingOnlyEnv

        env1 = SellingOnlyEnv(
            make_env(
                level_key,
                algorithm,
                obs_mode=mode,
                seed=seed,
                belief_settings=belief_settings,
            )
        )
        model = build_model(algorithm, env1, seed, hyperparams)
        stage1_callback = callback_for(
            model, offset=0, next_milestone=curve_every
        )
        model.learn(
            total_timesteps=stage1,
            callback=stage1_callback,
            progress_bar=False,
            reset_num_timesteps=True,
        )
        if algorithm == "dqn":
            extra_actual_steps = int(model.num_timesteps)
        env2 = make_env(
            level_key,
            algorithm,
            obs_mode=mode,
            seed=seed + 1,
            belief_settings=belief_settings,
        )
        model.set_env(env2)
        offset = 0
        reset_clock = False
        callback = stage1_callback
        if algorithm == "dqn":
            reset_replay_buffer(model)
            reset_clock = True
            offset = stage1
            callback = callback_for(
                model,
                offset=offset,
                next_milestone=(
                    ((offset // curve_every) + 1) * curve_every
                    if curve_every > 0
                    else None
                ),
            )
        elif algorithm == "ppo_recurrent":
            prepare_continuation(model)
        model.learn(
            total_timesteps=stage2,
            callback=callback,
            progress_bar=False,
            reset_num_timesteps=reset_clock,
        )
        if algorithm == "dqn":
            curve_records = list(stage1_callback.records if stage1_callback else [])
            curve_records += list(callback.records if callback else [])
        else:
            curve_records = list(callback.records if callback else [])
    else:
        env = make_env(
            level_key,
            algorithm,
            obs_mode=mode,
            seed=seed,
            belief_settings=belief_settings,
        )
        model = build_model(algorithm, env, seed, hyperparams)
        callback = callback_for(model, offset=0)
        model.learn(
            total_timesteps=total_steps,
            callback=callback,
            progress_bar=False,
            reset_num_timesteps=True,
        )
        curve_records = list(callback.records if callback else [])

    final_metrics = validation_metrics(
        model,
        algorithm=algorithm,
        level_key=level_key,
        obs_mode=mode,
        n_episodes=(
            curve_episodes if curve_episodes > 0 else DEFAULT_CURVE_EPISODES
        ),
        belief_settings=belief_settings,
        seed=seed,
    )
    runtime = time.perf_counter() - started
    result: dict[str, Any] = {
        "model": model,
        "algorithm": algorithm,
        "level": level_key,
        "seed": seed,
        "obs_mode": mode,
        "protocol": training_protocol,
        "requested_steps": total_steps,
        "actual_steps": int(model.num_timesteps) + extra_actual_steps,
        "runtime_seconds": runtime,
        "hyperparams": _hyperparams_object(algorithm, hyperparams).to_dict(),
        "final_validation": final_metrics,
        "curve": curve_records,
        "belief_settings": belief_settings,
    }
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        if save:
            result["model_path"] = str(save_model(algorithm, model, output_dir / "model.zip"))
        result["output_dir"] = str(output_dir)
        write_json(output_dir / "config.json", {
            key: value for key, value in result.items()
            if key not in {"model", "curve"}
        })
        write_json(output_dir / "summary.json", {
            key: value for key, value in result.items() if key != "model"
        })
        if result["curve"]:
            pd.DataFrame(result["curve"]).to_csv(
                output_dir / "curves.csv", index=False
            )
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train one turnip RL policy.")
    parser.add_argument("--algorithm", required=True, choices=ALGORITHMS)
    parser.add_argument("--level", required=True, choices=LEVEL_KEYS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--obs-mode", default=None)
    parser.add_argument("--protocol", choices=("direct", "curriculum"), default=None)
    parser.add_argument("--hyperparams", type=Path, default=None)
    parser.add_argument("--curve-every", type=int, default=DEFAULT_CURVE_EVERY)
    parser.add_argument("--curve-episodes", type=int, default=DEFAULT_CURVE_EPISODES)
    parser.add_argument("--belief-trajectories", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    hyperparams = None
    if args.hyperparams is not None:
        hyperparams = read_hyperparams(args.hyperparams, args.algorithm)
    belief_settings = None
    if args.belief_trajectories is not None:
        belief_settings = {"n_trajectories": args.belief_trajectories}
    result = train_run(
        algorithm=args.algorithm,
        level_key=args.level,
        seed=args.seed,
        hyperparams=hyperparams,
        steps=args.steps,
        obs_mode=args.obs_mode,
        protocol=args.protocol,
        belief_settings=belief_settings,
        curve_every=args.curve_every,
        curve_episodes=args.curve_episodes,
        output_dir=args.output_dir,
    )
    primary = (
        result["final_validation"]["mean_weekly_trading_profit"]
        if args.level in {"L0", "L1"}
        else result["final_validation"]["mean_terminal_wealth"]
    )
    print(
        f"TRAINED {args.algorithm} {args.level} seed={args.seed} "
        f"steps={result['actual_steps']} primary={primary:.2f} "
        f"seconds={result['runtime_seconds']:.1f} -> {args.output_dir}"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
