"""Classify saved Recurrent PPO zips. Does not train and does not overwrite models."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from sb3_contrib import RecurrentPPO

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
PATHS = [
    ROOT / "models" / "ppo_l1_recurrent_smoke.zip",
    ROOT / "models" / "ppo_l1_recurrent_direct_200k.zip",
    ROOT / "models" / "ppo_l1_recurrent_sellonly_100k.zip",
    ROOT / "models" / "_keep_first_run" / "ppo_l1_recurrent_direct_200k.zip",
    ROOT / "models" / "_keep_first_run" / "ppo_l1_recurrent_sellonly_100k.zip",
    ROOT / "models" / "_keep_first_run" / "ppo_l1_recurrent_curriculum_100k.zip",
    ROOT
    / "eval"
    / "l2_recurrent_ppo_direct_200k_validation_100ep_20261212"
    / "ppo_l2_recurrent_direct_200k_seed42.zip",
    ROOT
    / "eval"
    / "l2_recurrent_ppo_curriculum_sell100k_full100k_validation_100ep_20261212"
    / "ppo_l2_recurrent_curriculum_seller_100k_seed42.zip",
    ROOT
    / "eval"
    / "l2_recurrent_ppo_curriculum_sell100k_full100k_validation_100ep_20261212"
    / "ppo_l2_recurrent_curriculum_full_100k_seed42.zip",
]


def _same_weights(left, right) -> bool:
    left_state = left.state_dict()
    right_state = right.state_dict()
    if left_state.keys() != right_state.keys():
        return False
    return all(
        torch.equal(left_state[key].detach().cpu(), right_state[key].detach().cpu())
        for key in left_state
    )


def _inspect(path: Path) -> dict:
    model = RecurrentPPO.load(path, device="cpu")
    shadowed = "predict" in model.__dict__
    owner = getattr(model.predict, "__self__", None)
    record = {
        "path": str(path),
        "num_timesteps": int(model.num_timesteps),
        "n_updates": int(model._n_updates),
        "predict_in_instance_dict": shadowed,
        "predict_bound_to_loaded_model": owner is model,
    }
    if not shadowed:
        record["status"] = "clean"
        return record
    foreign = owner if owner is not model else None
    record["shadow_num_timesteps"] = int(getattr(foreign, "num_timesteps", -1))
    record["shadow_n_updates"] = int(getattr(foreign, "_n_updates", -1))
    same = _same_weights(model.policy, foreign.policy)
    record["shadow_policy_matches_loaded_policy"] = same
    record["status"] = "shadowed_consistent" if same else "shadowed_divergent"
    return record


def main() -> None:
    rows = [_inspect(path) for path in PATHS]
    payload = {"artifacts": rows}
    destination = OUT / "classification.json"
    destination.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    for row in rows:
        print(f"{row['status']}\t{row['num_timesteps']}\t{row['path']}")


if __name__ == "__main__":
    main()
