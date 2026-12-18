"""Behaviour cloning and DAgger from the Bayesian selling rule.

The lectures on learning from people describe imitation learning: when an
expert is available, supervised learning on the expert's choices is a fast
alternative to trial and error. Behaviour cloning trains on the states the
expert visits, so a small mistake can put the copy in a state the expert never
showed it (compounding errors). DAgger fixes that by letting the *student*
drive, asking the expert what it would have done in each visited state, and
training on the union of all the answers.

Here the expert is the Bayesian policy (B1). It reads the same public prices
as the student; it is not privileged. The student sees the ordinary ``hist``
observation that Double DQN uses, so any gap between the student and the
expert is a gap in what a network can learn from that observation, not a gap
in information. The student never sees the expert's belief.

The expert runs in lock step with the student: at every step it is shown the
same observation and info dict and its action is recorded; the environment is
advanced with the student's action (or the expert's, in the first round).
"""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np

from turnip.bayes.policy import BayesianPolicy
from turnip.eval_sets import EvalSet, build_split_set

N_ACTIONS = 5
HIDDEN = (128, 128)


def forward(weights: Mapping[str, np.ndarray], obs: np.ndarray) -> np.ndarray:
    """Logits of the student MLP for a batch or a single observation."""
    x = np.asarray(obs, dtype=np.float32)
    layers = len([k for k in weights if k.startswith("w")])
    for index in range(layers):
        x = x @ weights[f"w{index}"] + weights[f"b{index}"]
        if index < layers - 1:
            x = np.maximum(x, 0.0)
    return x


class StudentPolicy:
    """Greedy policy on the student's logits, with the shared Policy interface."""

    def __init__(self, weights: Mapping[str, np.ndarray], name: str = "student") -> None:
        self.weights = weights
        self.name = name

    def reset(self, info: Mapping[str, object]) -> None:
        return None

    def act(self, obs: np.ndarray, info: Mapping[str, object]) -> int:
        return int(np.argmax(forward(self.weights, obs)))


def _label_chunk(args: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run episodes and return (observations, expert actions, taken-by-student)."""
    from turnip.evaluate import make_env

    eval_set: EvalSet = build_split_set(
        "train",
        level=args["env_level"],
        n_episodes=args["n_pool"],
        n_weeks=args["n_weeks"],
    )
    env = make_env(args["level"], "dqn", obs_mode="hist")
    rng = np.random.default_rng(args["seed"])
    weights = args["weights"]
    beta = float(args["beta"])
    observations: list[np.ndarray] = []
    labels: list[int] = []
    by_student: list[bool] = []
    for index in range(args["start"], args["stop"]):
        obs, info = env.reset(options={"weeks": eval_set.episode(index)})
        expert = BayesianPolicy(
            kappa=args["kappa"], n_trajectories=512, seed=0, purchase_sizing=False
        )
        expert.reset(info)
        done = False
        while not done:
            expert_action = int(expert.act(obs, info))
            observations.append(np.asarray(obs, dtype=np.float32))
            labels.append(expert_action)
            use_expert = weights is None or rng.random() < beta
            by_student.append(not use_expert)
            action = (
                expert_action
                if use_expert
                else int(np.argmax(forward(weights, obs)))
            )
            obs, _reward, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
    return (
        np.stack(observations),
        np.asarray(labels, dtype=np.int64),
        np.asarray(by_student, dtype=bool),
    )


def label_episodes(
    *,
    level: str,
    env_level: str,
    n_weeks: int,
    n_pool: int,
    start: int,
    stop: int,
    kappa: float,
    weights: Mapping[str, np.ndarray] | None,
    beta: float,
    seed: int,
    workers: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect expert-labelled steps from train episodes ``start..stop``."""
    bounds = np.linspace(start, stop, max(1, min(workers * 2, stop - start)) + 1).astype(int)
    jobs = [
        {
            "level": level,
            "env_level": env_level,
            "n_weeks": n_weeks,
            "n_pool": n_pool,
            "start": int(a),
            "stop": int(b),
            "kappa": kappa,
            "weights": weights,
            "beta": beta,
            "seed": seed + index,
        }
        for index, (a, b) in enumerate(zip(bounds[:-1], bounds[1:], strict=True))
        if b > a
    ]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            parts = list(pool.map(_label_chunk, jobs))
    else:
        parts = [_label_chunk(job) for job in jobs]
    return (
        np.concatenate([p[0] for p in parts]),
        np.concatenate([p[1] for p in parts]),
        np.concatenate([p[2] for p in parts]),
    )


def train_student(
    observations: np.ndarray,
    labels: np.ndarray,
    *,
    init: Mapping[str, np.ndarray] | None = None,
    epochs: int = 30,
    seed: int = 0,
    lr: float = 1e-3,
    batch_size: int = 256,
) -> dict[str, np.ndarray]:
    """Cross-entropy training of the student MLP. Returns numpy weights."""
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    dims = (observations.shape[1], *HIDDEN, N_ACTIONS)
    layers: list[nn.Module] = []
    for index in range(len(dims) - 1):
        layers.append(nn.Linear(dims[index], dims[index + 1]))
        if index < len(dims) - 2:
            layers.append(nn.ReLU())
    net = nn.Sequential(*layers)
    linears = [m for m in net if isinstance(m, nn.Linear)]
    if init is not None:
        with torch.no_grad():
            for index, layer in enumerate(linears):
                layer.weight.copy_(torch.from_numpy(init[f"w{index}"].T.copy()))
                layer.bias.copy_(torch.from_numpy(init[f"b{index}"].copy()))
    optimiser = torch.optim.Adam(net.parameters(), lr=lr)
    x = torch.from_numpy(observations.astype(np.float32))
    y = torch.from_numpy(labels)
    generator = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        order = torch.randperm(len(x), generator=generator)
        for start in range(0, len(x), batch_size):
            batch = order[start : start + batch_size]
            loss = nn.functional.cross_entropy(net(x[batch]), y[batch])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
    weights: dict[str, np.ndarray] = {}
    for index, layer in enumerate(linears):
        weights[f"w{index}"] = layer.weight.detach().numpy().T.astype(np.float32).copy()
        weights[f"b{index}"] = layer.bias.detach().numpy().astype(np.float32).copy()
    return weights


@dataclass
class DAggerRound:
    """What one round contributed and how it scored on validation."""

    round: int
    n_examples: int
    student_share: float
    validation_primary: float | None = None
