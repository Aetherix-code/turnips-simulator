"""Direct-training trial runner.

One ``learn`` call receives the full requested horizon. Milestone decisions for
PPO run after that rollout's gradient update. DQN checkpoints record whether
a gradient update ran for the rollout that crossed the milestone.

``execute_learn`` is the only place that calls ``model.learn``. Tests replace it.
"""

from __future__ import annotations

import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.type_aliases import RolloutReturn

from turnip.agents.dqn import build_dqn
from turnip.agents.dqn import make_train_env as make_dqn_env
from turnip.agents.ppo import build_ppo, due_milestones
from turnip.agents.ppo import make_train_env as make_ppo_env
from turnip.agents.ppo_recurrent import (
    assert_predict_integrity,
    build_recurrent_ppo,
    save_recurrent_ppo,
)
from turnip.agents.trial_config import (
    TRIAL_STATUSES,
    TrialConfig,
    hyperparams_object,
    read_json,
    write_json,
)
from turnip.agents.trial_eval import evaluate_validation

PruneFn = Callable[[dict[str, Any]], bool]
LearnFn = Callable[[Any, int, BaseCallback], None]

ON_POLICY_TIMING = "after_rollout_gradient_update"
DQN_AFTER_UPDATE = "after_gradient_update"
DQN_NO_UPDATE = "no_gradient_update"


def execute_learn(model, total_timesteps: int, callback: BaseCallback) -> None:
    """One continuous call. The horizon is ``total_timesteps`` and is not extended."""
    model.learn(
        total_timesteps=total_timesteps,
        callback=callback,
        reset_num_timesteps=True,
        progress_bar=False,
    )


class MilestoneCallback(BaseCallback):
    """Score configured milestones without evaluating inside an unfinished update.

    On-policy algorithms call ``model.train`` after ``collect_rollouts``. This
    callback scores from a wrapper around ``train``, so the decision sees the
    updated weights. It does not score from ``_on_step`` or ``_on_rollout_end``.

    DQN calls ``callback.on_step`` before ``model.train``. Scoring still waits
    for ``model.train`` when Stable-Baselines3 runs that update. When the
    rollout is still inside ``learning_starts`` and ``train`` is skipped, the
    checkpoint is labeled ``no_gradient_update``.
    """

    def __init__(
        self,
        config: TrialConfig,
        eval_env,
        *,
        prune: PruneFn | None = None,
        evaluate: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(verbose=0)
        self.config = config
        self.eval_env = eval_env
        self.prune = prune
        self.evaluate = evaluate if evaluate is not None else evaluate_validation
        self.done: set[int] = set()
        self.stop_requested = False
        self.pruned_at: int | None = None
        self.checkpoints: list[dict[str, Any]] = []
        self.eval_seconds = 0.0
        self._installed = False
        self._original_train = None
        self._original_collect = None
        self._train_was_in_dict = False
        self._collect_was_in_dict = False
        self._awaiting_update = False

    def install(self, model) -> None:
        """Wrap ``train`` and ``collect_rollouts`` without leaving them saved later."""
        if self._installed:
            return
        self.model = model
        self._train_was_in_dict = "train" in model.__dict__
        self._collect_was_in_dict = "collect_rollouts" in model.__dict__
        self._original_train = model.train
        self._original_collect = model.collect_rollouts

        def train(*args, **kwargs):
            result = self._original_train(*args, **kwargs)
            self.after_gradient_update()
            return result

        def collect(*args, **kwargs):
            if self.stop_requested:
                return self._stopped_collection()
            return self._original_collect(*args, **kwargs)

        model.train = train
        model.collect_rollouts = collect
        self._installed = True

    def uninstall(self, model) -> None:
        """Remove wrappers so save does not pickle this callback."""
        if not self._installed:
            return
        self._restore(model, "train", self._original_train, self._train_was_in_dict)
        self._restore(
            model, "collect_rollouts", self._original_collect, self._collect_was_in_dict
        )
        self._installed = False

    @staticmethod
    def _restore(model, name: str, original, was_in_dict: bool) -> None:
        if was_in_dict:
            setattr(model, name, original)
        else:
            model.__dict__.pop(name, None)

    def _stopped_collection(self):
        if self.config.algorithm == "dqn":
            return RolloutReturn(0, 0, continue_training=False)
        return False

    def _on_step(self) -> bool:
        """Environment steps do not score and do not prune."""
        return not self.stop_requested

    def _on_rollout_end(self) -> None:
        """The rollout is complete. ``model.train`` has not run yet, so do not score."""
        if self.config.algorithm != "dqn":
            return
        steps = int(self.model.num_timesteps)
        due = due_milestones(steps, self.config.milestones, self.done)
        self._awaiting_update = bool(due)

    def _on_rollout_start(self) -> None:
        """DQN reached here without ``train`` only when that update was skipped."""
        if self.config.algorithm != "dqn":
            return
        if self._awaiting_update and int(self.model.num_timesteps) > 0:
            self._score_due(DQN_NO_UPDATE, gradient_update=False)
            self._awaiting_update = False

    def _on_training_end(self) -> None:
        if self.config.algorithm == "dqn" and self._awaiting_update:
            self._score_due(DQN_NO_UPDATE, gradient_update=False)
            self._awaiting_update = False

    def after_gradient_update(self) -> None:
        """Score milestones crossed by the rollout this update just consumed."""
        timing = DQN_AFTER_UPDATE if self.config.algorithm == "dqn" else ON_POLICY_TIMING
        self._score_due(timing, gradient_update=True)
        self._awaiting_update = False

    def _score_due(self, timing: str, *, gradient_update: bool) -> None:
        steps = int(self.model.num_timesteps)
        due = due_milestones(steps, self.config.milestones, self.done)
        if not due:
            return
        started = time.perf_counter()
        metrics = self.evaluate(
            self.model,
            self.eval_env,
            algorithm=self.config.algorithm,
            level=self.config.level,
            n_episodes=self.config.n_validation_episodes,
            offset=self.config.validation_offset,
        )
        self.eval_seconds += time.perf_counter() - started
        record = {
            "trial_id": self.config.trial_id,
            "milestones": list(due),
            "actual_timesteps": steps,
            "checkpoint_timing": timing,
            "gradient_update_applied": gradient_update,
            "declared_horizon": self.config.declared_horizon,
            "metrics": metrics,
        }
        if self.config.algorithm == "dqn":
            record["dqn_checkpoint_note"] = _dqn_timing_note(timing)
        else:
            record["on_policy_checkpoint_note"] = (
                "Scored after model.train consumed the rollout that crossed the milestone. "
                "The next rollout has not started."
            )
        for milestone in due:
            path = self.config.output_dir / "checkpoints" / (
                f"step_{steps:06d}_milestone_{milestone}.json"
            )
            write_json(path, {**record, "milestone": milestone})
            self.done.add(milestone)
            self.checkpoints.append({"milestone": milestone, "path": str(path), "timing": timing})
        if self.prune is not None and self.prune(metrics):
            self.stop_requested = True
            self.pruned_at = due[-1]


def _dqn_timing_note(timing: str) -> str:
    if timing == DQN_AFTER_UPDATE:
        return (
            "Stable-Baselines3 invokes callback.on_step before model.train. "
            "This checkpoint was written after model.train returned for the rollout "
            "that crossed the milestone."
        )
    return (
        "Stable-Baselines3 did not call model.train after the rollout that crossed "
        "the milestone, which happens while num_timesteps is still within learning_starts. "
        "This checkpoint uses the weights from before any gradient update for that rollout."
    )


class TrialRunner:
    """Create one trial directory, train at most once, and keep the artifacts."""

    def __init__(self, config: TrialConfig) -> None:
        self.config = config

    def run(self, *, learn: LearnFn = execute_learn, prune: PruneFn | None = None) -> dict[str, Any]:
        self._refuse_existing()
        output = self.config.output_dir
        output.mkdir(parents=True, exist_ok=True)
        (output / "checkpoints").mkdir(exist_ok=True)
        write_json(output / "config.json", self.config.to_dict())
        self._status("pending")
        model = None
        callback = None
        started = time.perf_counter()
        try:
            train_env = _make_env(self.config)
            eval_env = _make_env(self.config)
            if train_env is eval_env:
                raise RuntimeError("evaluation must use a separate environment")
            model = _build_model(self.config, train_env)
            write_json(output / "effective_config.json", _effective_record(self.config, model))
            self._status("running")
            callback = MilestoneCallback(self.config, eval_env, prune=prune)
            callback.install(model)
            learn(model, self.config.declared_horizon, callback)
            if callback is not None:
                callback.uninstall(model)
            status = "pruned" if callback.stop_requested else "completed"
            model_path = self._save(model)
            summary = self._summary(
                status=status,
                actual=int(model.num_timesteps),
                runtime=time.perf_counter() - started,
                model_path=model_path,
                callback=callback,
            )
            write_json(output / "summary.json", summary)
            self._status(
                status,
                actual_timesteps=summary["actual_timesteps"],
                model_path=str(model_path),
                pruned_at_milestone=callback.pruned_at,
            )
            return summary
        except Exception as exc:
            if callback is not None and model is not None:
                callback.uninstall(model)
            self._status(
                "failed",
                error=f"{type(exc).__name__}: {exc}",
                traceback=traceback.format_exc(),
            )
            raise

    def _refuse_existing(self) -> None:
        output = self.config.output_dir
        if not output.exists():
            return
        existing = [path for path in output.iterdir()]
        if not existing:
            return
        status_path = output / "trial_status.json"
        if status_path.exists():
            status = read_json(status_path).get("status")
            raise FileExistsError(
                f"trial {self.config.trial_id} already has status {status!r} "
                f"in {output}; interrupted trials are not restarted"
            )
        raise FileExistsError(f"trial directory is not empty: {output}")

    def _status(self, status: str, **extra: Any) -> None:
        if status not in TRIAL_STATUSES:
            raise ValueError(f"unknown trial status {status!r}")
        payload = {"trial_id": self.config.trial_id, "status": status, **extra}
        write_json(self.config.output_dir / "trial_status.json", payload)

    def _save(self, model) -> Path:
        path = self.config.output_dir / "model.zip"
        if self.config.algorithm == "ppo_recurrent":
            assert_predict_integrity(model)
            save_recurrent_ppo(model, path)
            assert_predict_integrity(model)
        else:
            model.save(path)
        if "predict" in model.__dict__:
            raise RuntimeError("model.predict was attached to the instance")
        return path

    def _summary(
        self,
        *,
        status: str,
        actual: int,
        runtime: float,
        model_path: Path,
        callback: MilestoneCallback,
    ) -> dict[str, Any]:
        return {
            "trial_id": self.config.trial_id,
            "status": status,
            "requested_timesteps": self.config.total_timesteps,
            "declared_horizon": self.config.declared_horizon,
            "learn_calls": 1,
            "reset_num_timesteps": True,
            "actual_timesteps": actual,
            "runtime_seconds": runtime,
            "eval_seconds": callback.eval_seconds,
            "model_path": str(model_path),
            "checkpoints": callback.checkpoints,
            "pruned_at_milestone": callback.pruned_at,
            "final_metrics": callback.checkpoints[-1] if callback.checkpoints else None,
        }


def _make_env(config: TrialConfig):
    if config.algorithm == "dqn":
        return make_dqn_env(config.level)
    return make_ppo_env(config.level)


def _build_model(config: TrialConfig, env):
    params = hyperparams_object(config.algorithm, config.hyperparams)
    if config.algorithm == "dqn":
        return build_dqn(env, seed=config.seed, hyperparams=params)
    if config.algorithm == "ppo":
        return build_ppo(env, seed=config.seed, hyperparams=params)
    return build_recurrent_ppo(env, seed=config.seed, hyperparams=params)


def _effective_record(config: TrialConfig, model) -> dict[str, Any]:
    record = config.to_dict()
    record["model_class"] = type(model).__name__
    record["observation_shape"] = list(model.observation_space.shape)
    record["action_size"] = int(model.action_space.n)
    record["n_envs_built"] = int(getattr(model, "n_envs", 1))
    record["device"] = str(model.device)
    record["gamma_built"] = float(model.gamma)
    return record
