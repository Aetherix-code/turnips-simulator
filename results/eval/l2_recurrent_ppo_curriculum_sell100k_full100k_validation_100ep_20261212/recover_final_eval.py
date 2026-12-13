"""Re-evaluate the fine-tuned policy without another training run.

Stage-2 evaluation called ``model.predict``. After the recurrent-state check,
that name was stored on the instance as a bound method. Saving the seller
pickled that bound method. Loading it for fine-tuning restored a second model
whose weights stay at the seller. ``learn`` updated ``model.policy``.
``model.predict`` kept calling the frozen seller. This script evaluates
``model.policy`` by removing that shadowed method. It does not call ``learn``.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sb3_contrib import RecurrentPPO

OUT = Path(__file__).resolve().parent
REFERENCES = {
    "threshold": 398_522.77,
    "dqn": 333_701.9,
    "dqn_curriculum": 349_364.85,
    "ppo": 115_000.0,
    "ppo_curriculum": 115_000.0,
    "ppo_recurrent": 461_622.41,
    "hindsight_full_buy": 1_542_151.18,
}


def _load_module():
    spec = importlib.util.spec_from_file_location("rec_curr", OUT / "run_train.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _use_trained_policy(model: RecurrentPPO) -> None:
    shadowed = model.__dict__.pop("predict", None)
    if shadowed is None:
        raise RuntimeError("saved model has no shadowed predict method")
    if model.predict.__self__ is not model:
        raise RuntimeError("class predict is not bound to the loaded model")


def main() -> None:
    module = _load_module()
    final_path = OUT / "ppo_l2_recurrent_curriculum_full_100k_seed42.zip"
    seller_path = OUT / "ppo_l2_recurrent_curriculum_seller_100k_seed42.zip"
    seller = RecurrentPPO.load(seller_path, device="cpu")
    model = RecurrentPPO.load(final_path, device="cpu")
    frozen = model.predict.__self__
    diagnosis = {
        "seller_bound_predict_matches_seller_policy": module.policy_matches(
            seller, seller.predict.__self__
        ),
        "final_policy_matches_seller": module.policy_matches(model, seller),
        "shadowed_predict_matches_seller": module.policy_matches(frozen, seller),
        "shadowed_predict_matches_final_policy": module.policy_matches(frozen, model),
        "final_num_timesteps": int(model.num_timesteps),
        "final_n_updates": int(model._n_updates),
        "shadowed_num_timesteps": int(frozen.num_timesteps),
        "shadowed_n_updates": int(frozen._n_updates),
        "cause": (
            "The recurrent-state check assigned the bound predict method onto the "
            "instance. Seller save pickled it. Transfer load restored that method "
            "bound to a seller-weight copy. Fine-tuning updated model.policy only."
        ),
    }
    _use_trained_policy(model)
    mismatches = {"n": 0, "sundays": 0}
    pending: dict[str, np.ndarray | bool] = {"on": False}
    original_probability = module._sunday_probability
    original_act = module.RecurrentPPOPolicy.act

    def probability(current, policy, obs):
        values = original_probability(current, policy, obs)
        pending["probs"] = values
        pending["on"] = True
        return values

    def act(policy, obs, info):
        action = original_act(policy, obs, info)
        if pending["on"]:
            mismatches["sundays"] += 1
            if int(np.argmax(pending["probs"])) != int(action):
                mismatches["n"] += 1
            pending["on"] = False
        return action

    module._sunday_probability = probability
    module.RecurrentPPOPolicy.act = act
    eval_set = module.build_split_set("validation", level="L2", n_weeks=4, n_episodes=100)
    env = module.make_train_env("L2")
    result = module._evaluate_full(
        model,
        env,
        eval_set,
        int(model.num_timesteps),
        after_update=True,
        milestones=[200_000],
        stage="full_corrected",
    )
    module._sunday_probability = original_probability
    module.RecurrentPPOPolicy.act = original_act
    diagnosis["sunday_probability_argmax_matches_action"] = mismatches["n"] == 0
    diagnosis["sunday_probability_mismatches"] = mismatches["n"]
    diagnosis["sunday_decisions_checked"] = mismatches["sundays"]

    reloaded = RecurrentPPO.load(final_path, device="cpu")
    _use_trained_policy(reloaded)
    reloaded_actions: list[int] = []
    for weeks in eval_set.episodes():
        obs, info = env.reset(options={"weeks": weeks})
        policy = module.RecurrentPPOPolicy(reloaded)
        policy.reset(info)
        terminated = truncated = False
        while not (terminated or truncated):
            action = int(policy.act(obs, info))
            reloaded_actions.append(action)
            obs, _reward, terminated, truncated, info = env.step(action)
    diagnosis["reloaded_actions_match"] = reloaded_actions == result["actions"]
    diagnosis["n_actions"] = len(result["actions"])
    if not diagnosis["reloaded_actions_match"]:
        raise RuntimeError("reloaded trained-policy actions do not match")
    if mismatches["sundays"] != 400:
        raise RuntimeError(f"expected 400 Sundays, found {mismatches['sundays']}")

    payload = result["payload"]
    mean_wealth = float(payload["metrics"]["mean_terminal_wealth"])
    payload["evaluation_target"] = "model.policy after removing the shadowed predict method"
    payload["invalidates_checkpoints"] = [
        "checkpoints/step_full_150144.json",
        "checkpoints/step_full_200192.json",
        "episodes_final.csv",
        "comparison.json",
    ]
    payload["still_valid"] = [
        "checkpoints/step_seller_000000.json",
        "checkpoints/step_seller_050048.json",
        "checkpoints/step_seller_100096.json",
        "checkpoints/step_full_before_finetune_100096.json",
    ]
    payload["baseline_gaps_curriculum_minus_baseline"] = {
        name: mean_wealth - reference for name, reference in REFERENCES.items()
    }
    episodes = result["episodes"]
    if not isinstance(episodes, pd.DataFrame):
        episodes = pd.DataFrame(episodes)
    episodes.to_csv(OUT / "episodes_corrected_final.csv", index=False)
    (OUT / "predict_shadow_diagnosis.json").write_text(
        json.dumps(diagnosis, indent=2) + "\n", encoding="utf-8"
    )
    (OUT / "corrected_final_evaluation.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "diagnosis": diagnosis,
                "metrics": payload["metrics"],
                "sunday": payload["sunday_actions"],
                "by_week": payload["sunday_actions_by_week"],
                "probs": payload["mean_sunday_action_probabilities_by_week"],
                "gaps": payload["baseline_gaps_curriculum_minus_baseline"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
