"""Equal-budget comparison of direct PPO and the selling-only curriculum.

Direct training requests 200,000 unrestricted steps. Curriculum training
requests 100,000 selling-only steps and then 100,000 unrestricted steps.
Seed 42 curriculum artifacts are reused when their saved configuration matches
the earlier verified run. Other seeds are trained here. Final scores all use
the same 500 validation weeks.
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from turnip.agents.curriculum import load_pretrained
from turnip.agents.ppo import PPOPolicy, build_ppo, make_train_env
from turnip.agents.selling_only import make_selling_env, rollout
from turnip.baselines.threshold import ThresholdPolicy
from turnip.eval_sets import build_split_set
from turnip.metrics import summarize_weeks

DIRECT_STEPS = 200_000
STAGE_STEPS = 100_000
SEEDS = (42, 43, 44)
MODELS = Path("results/models")


class EpisodeCounter(BaseCallback):
    """Count completed training episodes without changing the update."""

    def __init__(self) -> None:
        super().__init__(verbose=0)
        self.episodes = 0

    def _on_step(self) -> bool:
        for info in self.locals.get("infos") or []:
            if info.get("episode") is not None:
                self.episodes += 1
        return True


def _config_matches(model) -> bool:
    net = model.policy_kwargs.get("net_arch")
    return (
        model.learning_rate == 3e-4
        and model.gamma == 1.0
        and model.gae_lambda == 0.95
        and model.n_steps == 128
        and model.batch_size == 64
        and model.n_epochs == 10
        and model.ent_coef == 0.0
        and list(net) == [64, 64]
        and tuple(model.observation_space.shape) == (17,)
        and model.action_space.n == 5
        and model.seed == 42
    )


def _stats_path(model_path: Path) -> Path:
    return model_path.with_name(model_path.name + ".stats.txt")


def _write_stats(model_path: Path, episodes: str, seconds: str) -> None:
    _stats_path(model_path).write_text(f"{episodes} {seconds}\n", encoding="utf-8")


def _read_stats(model_path: Path) -> tuple[str, str]:
    stats = _stats_path(model_path)
    if not stats.exists():
        return "na", "na"
    episodes, seconds = stats.read_text(encoding="utf-8").split()
    return episodes, seconds


def seed42_curriculum_is_reusable() -> bool:
    """The earlier seed-42 seller and its fine-tune have the expected counters."""
    seller_path = MODELS / "ppo_l1_sellonly_100k.zip"
    final_path = MODELS / "ppo_l1_curriculum_100k.zip"
    if not seller_path.exists() or not final_path.exists():
        return False
    seller = PPO.load(seller_path, device="cpu")
    final = PPO.load(final_path, device="cpu")
    return (
        _config_matches(seller)
        and _config_matches(final)
        and int(seller.num_timesteps) == 100_096
        and int(final.num_timesteps) == 200_192
        and int(seller._n_updates) == 7_820
        and int(final._n_updates) == 15_640
    )


def _train(env, seed: int, timesteps: int, *, reset_num_timesteps: bool = True):
    model = build_ppo(env, seed=seed, ent_coef=0.0)
    counter = EpisodeCounter()
    started = time.perf_counter()
    model.learn(
        total_timesteps=timesteps,
        callback=counter,
        progress_bar=False,
        reset_num_timesteps=reset_num_timesteps,
    )
    elapsed = time.perf_counter() - started
    return model, counter.episodes, elapsed


def ensure_direct(seed: int) -> tuple[Path, str, str]:
    path = MODELS / f"ppo_l1_direct_200k_seed{seed}.zip"
    if path.exists():
        episodes, seconds = _read_stats(path)
        print(f"REUSE direct seed={seed} episodes={episodes} seconds={seconds}")
        return path, episodes, seconds
    model, episodes, elapsed = _train(make_train_env(), seed, DIRECT_STEPS)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)
    episode_text, second_text = str(episodes), f"{elapsed:.2f}"
    _write_stats(path, episode_text, second_text)
    print(
        f"TRAINED direct seed={seed} steps={int(model.num_timesteps)} "
        f"episodes={episode_text} seconds={second_text}"
    )
    return path, episode_text, second_text


def ensure_curriculum(seed: int) -> tuple[Path, str, str]:
    if seed == 42 and seed42_curriculum_is_reusable():
        print(
            "REUSE curriculum seed=42 steps=200192 updates=15640 "
            "pretrain_seconds=94.52 finetune_seconds=93.35 "
            "pretrain_episodes=8341 finetune_episodes=7699 source=previous_log"
        )
        return MODELS / "ppo_l1_curriculum_100k.zip", "8341+7699", "94.52+93.35"
    seller_path = MODELS / f"ppo_l1_sellonly_100k_seed{seed}.zip"
    final_path = MODELS / f"ppo_l1_curriculum_100k_seed{seed}.zip"
    if final_path.exists() and seller_path.exists():
        episodes, seconds = _read_stats(final_path)
        print(f"REUSE curriculum seed={seed} episodes={episodes} seconds={seconds}")
        return final_path, episodes, seconds
    seller, seller_episodes, seller_seconds = _train(make_selling_env(), seed, STAGE_STEPS)
    seller_path.parent.mkdir(parents=True, exist_ok=True)
    seller.save(seller_path)
    print(
        f"TRAINED seller seed={seed} steps={int(seller.num_timesteps)} "
        f"episodes={seller_episodes} seconds={seller_seconds:.2f}"
    )
    model = load_pretrained(seller_path, make_train_env())
    if int(model.num_timesteps) != int(seller.num_timesteps) or model.seed != seed:
        raise RuntimeError(f"seed {seed} transfer did not keep the seller state")
    counter = EpisodeCounter()
    started = time.perf_counter()
    model.learn(
        total_timesteps=STAGE_STEPS,
        callback=counter,
        progress_bar=False,
        reset_num_timesteps=False,
    )
    finetune_seconds = time.perf_counter() - started
    model.save(final_path)
    episode_text = f"{seller_episodes}+{counter.episodes}"
    second_text = f"{seller_seconds:.2f}+{finetune_seconds:.2f}"
    _write_stats(final_path, episode_text, second_text)
    print(
        f"TRAINED curriculum seed={seed} steps={int(model.num_timesteps)} "
        f"seller_steps={int(seller.num_timesteps)} episodes={episode_text} "
        f"seconds={second_text}"
    )
    return final_path, episode_text, second_text


def _score(env, model, eval_set) -> dict[str, float]:
    frame, actions = rollout(env, lambda: PPOPolicy(model), eval_set, "ppo")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
        summary = summarize_weeks(frame, n_boot=200)
    sunday = np.bincount(actions[:, 0], minlength=5)
    bought = frame["bought"].to_numpy()
    return {
        "profit": float(summary["mean_profit_bells"]),
        "ratio": float(summary["mean_profit_ratio"]),
        "losing": float(summary["losing_share"]),
        "cvar": float(summary["cvar5_bells"]),
        "buy": float((bought > 0).mean()),
        "spoiled": float(frame["spoiled"].to_numpy(dtype=np.float64).mean()),
        "sold": float(frame["sold"].to_numpy(dtype=np.float64).mean()),
        "sunday": sunday,
        "week_profit": frame.sort_values("episode")["profit"].to_numpy(dtype=np.float64),
        "steps": float(model.num_timesteps),
    }


def _fmt(value: float, digits: int = 4) -> str:
    if value != value:
        return "nan"
    return f"{value:.{digits}f}"


def _print_score(approach: str, seed: int, score: dict, episodes: str, seconds: str) -> None:
    sunday = ",".join(str(int(count)) for count in score["sunday"])
    print(
        f"RESULT approach={approach} seed={seed} steps={int(score['steps'])} "
        f"episodes={episodes} seconds={seconds} "
        f"profit={_fmt(score['profit'], 1)} ratio={_fmt(score['ratio'])} "
        f"buy={_fmt(score['buy'], 3)} sunday={sunday} "
        f"losing={_fmt(score['losing'], 3)} cvar={_fmt(score['cvar'], 1)} "
        f"spoiled={_fmt(score['spoiled'], 1)} sold={_fmt(score['sold'], 1)}"
    )


def _aggregate(name: str, profits: list[float], threshold: float, buys: list[float], sold: list[float]) -> None:
    values = np.asarray(profits, dtype=np.float64)
    profitable = sum(profit > 0 and buy > 0 and units > 0 for profit, buy, units in zip(profits, buys, sold, strict=True))
    better = sum(profit > threshold for profit in profits)
    print(
        f"AGGREGATE approach={name} n={len(values)} mean={_fmt(float(values.mean()), 1)} "
        f"std={_fmt(float(values.std(ddof=1)), 1)} min={_fmt(float(values.min()), 1)} "
        f"max={_fmt(float(values.max()), 1)} profitable_seeds={profitable} "
        f"above_threshold={better}"
    )


def main() -> int:
    reusable = seed42_curriculum_is_reusable()
    print(f"seed42_curriculum_reusable {reusable}")
    paths: dict[tuple[str, int], Path] = {}
    meta: dict[tuple[str, int], tuple[str, str]] = {}
    for seed in SEEDS:
        direct_path, direct_episodes, direct_seconds = ensure_direct(seed)
        paths[("direct", seed)] = direct_path
        meta[("direct", seed)] = (direct_episodes, direct_seconds)
        curriculum_path, curriculum_episodes, curriculum_seconds = ensure_curriculum(seed)
        paths[("curriculum", seed)] = curriculum_path
        meta[("curriculum", seed)] = (curriculum_episodes, curriculum_seconds)

    env = make_train_env()
    eval_set = build_split_set("validation", level="L1", n_weeks=1, n_episodes=500)
    print(eval_set.describe())
    threshold_frame, threshold_actions = rollout(
        env, lambda: ThresholdPolicy(theta=2.0), eval_set, "threshold_2.00"
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
        threshold_summary = summarize_weeks(threshold_frame, n_boot=200)
    threshold_profit = float(threshold_summary["mean_profit_bells"])
    print(
        f"THRESHOLD profit={_fmt(threshold_profit, 1)} "
        f"ratio={_fmt(float(threshold_summary['mean_profit_ratio']))} "
        f"losing={_fmt(float(threshold_summary['losing_share']), 3)} "
        f"cvar={_fmt(float(threshold_summary['cvar5_bells']), 1)} "
        f"sunday={','.join(str(int(v)) for v in np.bincount(threshold_actions[:, 0], minlength=5))}"
    )

    scores: dict[tuple[str, int], dict] = {}
    for approach in ("direct", "curriculum"):
        for seed in SEEDS:
            model = PPO.load(paths[(approach, seed)], device="cpu")
            score = _score(env, model, eval_set)
            scores[(approach, seed)] = score
            episodes, seconds = meta[(approach, seed)]
            _print_score(approach, seed, score, episodes, seconds)

    for seed in SEEDS:
        paired = scores[("curriculum", seed)]["week_profit"] - scores[("direct", seed)]["week_profit"]
        print(
            f"PAIRED seed={seed} curriculum_minus_direct_mean={_fmt(float(paired.mean()), 1)} "
            f"week_sd={_fmt(float(paired.std(ddof=1)), 1)} n_weeks={paired.size}"
        )

    for approach in ("direct", "curriculum"):
        _aggregate(
            approach,
            [scores[(approach, seed)]["profit"] for seed in SEEDS],
            threshold_profit,
            [scores[(approach, seed)]["buy"] for seed in SEEDS],
            [scores[(approach, seed)]["sold"] for seed in SEEDS],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
