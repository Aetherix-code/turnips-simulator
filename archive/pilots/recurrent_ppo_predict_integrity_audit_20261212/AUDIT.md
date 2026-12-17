# Recurrent PPO predict-integrity audit

No model file was modified. No training was run. Classification is in `classification.json`.

## Valid artifacts

These zips have no instance-level `predict` method. `predict` is bound to the loaded model.

| Artifact | Steps | Updates |
|---|---:|---:|
| `results/models/ppo_l1_recurrent_smoke.zip` | 10,112 | 790 |
| `results/models/ppo_l1_recurrent_direct_200k.zip` | 200,064 | 15,630 |
| `results/models/ppo_l1_recurrent_sellonly_100k.zip` | 100,096 | 7,820 |
| `results/models/_keep_first_run/ppo_l1_recurrent_direct_200k.zip` | 200,064 | 15,630 |
| `results/models/_keep_first_run/ppo_l1_recurrent_sellonly_100k.zip` | 100,096 | 7,820 |
| `results/models/_keep_first_run/ppo_l1_recurrent_curriculum_100k.zip` | 200,192 | 15,640 |

Published L1 validation used the `_keep_first_run` direct and curriculum zips. Those results stay as reported: direct mean profit 0 bells on 500 weeks, curriculum mean profit 84,571.238 bells on 500 weeks.

## Affected artifacts

| Artifact | Status | What the shadow contains |
|---|---|---|
| `results/eval/l2_recurrent_ppo_direct_200k_validation_100ep_20261212/ppo_l2_recurrent_direct_200k_seed42.zip` | Shadowed, weights match | A second copy of the same 200,064-step policy |
| `results/eval/l2_recurrent_ppo_curriculum_sell100k_full100k_validation_100ep_20261212/ppo_l2_recurrent_curriculum_seller_100k_seed42.zip` | Shadowed, weights match | A second copy of the same 100,096-step seller |
| `results/eval/l2_recurrent_ppo_curriculum_sell100k_full100k_validation_100ep_20261212/ppo_l2_recurrent_curriculum_full_100k_seed42.zip` | Shadowed, weights differ | The seller at 100,096 steps and 7,820 updates. The loaded `model.policy` is the fine-tuned network at 200,192 steps and 15,640 updates. |

The direct and seller shadows match `model.policy` exactly, so their saved evaluations already score the trained weights. They were not run again.

The fine-tuned zip is the only divergent artifact. Its trained policy was already re-evaluated without another training run.

## Superseded evaluation files

These files score the frozen seller through the shadowed `predict` method. They are kept for traceability.

- `results/eval/l2_recurrent_ppo_curriculum_sell100k_full100k_validation_100ep_20261212/checkpoints/step_full_150144.json`
- `results/eval/l2_recurrent_ppo_curriculum_sell100k_full100k_validation_100ep_20261212/checkpoints/step_full_200192.json`
- `results/eval/l2_recurrent_ppo_curriculum_sell100k_full100k_validation_100ep_20261212/episodes_final.csv`
- `results/eval/l2_recurrent_ppo_curriculum_sell100k_full100k_validation_100ep_20261212/comparison.json`
- `results/eval/l2_recurrent_ppo_curriculum_sell100k_full100k_validation_100ep_20261212/save_load_check.json`

`step_full_150144.json` and `step_full_200192.json` both report mean terminal wealth 100,331.38. That is the seller's unrestricted behavior, repeated because fine-tuning did not update the shadowed copy.

## Corrected evaluation files

Authoritative result for the fine-tuned L2 curriculum Recurrent PPO, on the original 100 validation episodes:

- `results/eval/l2_recurrent_ppo_curriculum_sell100k_full100k_validation_100ep_20261212/corrected_final_evaluation.json`
- `results/eval/l2_recurrent_ppo_curriculum_sell100k_full100k_validation_100ep_20261212/episodes_corrected_final.csv`
- `results/eval/l2_recurrent_ppo_curriculum_sell100k_full100k_validation_100ep_20261212/checkpoints/step_full_corrected_200192.json`
- `results/eval/l2_recurrent_ppo_curriculum_sell100k_full100k_validation_100ep_20261212/predict_shadow_diagnosis.json`

Mean terminal wealth is 115,000 bells. Mean trading profit is 0. Every Sunday action is action 0.

These seller and pre-finetune files remain valid:

- `checkpoints/step_seller_000000.json`
- `checkpoints/step_seller_050048.json`
- `checkpoints/step_seller_100096.json`
- `checkpoints/step_full_before_finetune_100096.json`

The direct L2 Recurrent PPO result remains 461,622.41 bells mean terminal wealth.

## Unrecoverable intermediate results

The trained policy's weights at 150,144 steps were not saved. Its deterministic validation at that checkpoint cannot be reconstructed. The week-0 probability stored in `step_full_150144.json` was read from the trained network at a reset state, but the action counts in that file are the frozen seller. That file is not a corrected checkpoint.
