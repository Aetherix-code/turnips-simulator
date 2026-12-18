# Completion note

The recorded pipeline run completed the tuning wait, threshold sweep, final
training, Bayesian kappa tuning, validation references, and the final
evaluation of 132 policies. The final evaluation's six belief-ablation specs
(`ppo_belief` and `dqn_belief`, seeds 42–44) were stopped and excluded from the
full-test comparison: the belief provider made 10,000-episode evaluation
prohibitively slow, and the first provider pass returned the expected-maximum
feature in price units while the observation block expects a ratio. The two
belief ablations remain trained under `results/train/ablations/`, and the
limitation is disclosed in `README.md` and `report/report.pdf`.

After the belief specs were removed from `run_final_eval.py`, the remaining
stages (analysis, calibration, ABC, report figures, report, and slides) were
run to completion. The run is reproducible with `run_pipeline.sh`; a rerun
will skip the 132 completed policies and exclude the two belief ablations.
