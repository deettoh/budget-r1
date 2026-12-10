# Reproducing the training and evaluation runs

The [Reproducing](../README.md#reproducing) section of the README lists the
stages in order. This page gives the config edits each stage needs and the
command that builds the comparison table. Run every command from the
repository root.

## Build the SFT data and warm starts

The SFT data comes from a validation-only pass of the frozen Search-R1
checkpoint over the training questions. `build_sft_data.py` keeps the
trajectories that are correct under exact match.

1. Edit `eval_greedy.sh` for the trace pass:
   - drop the `lora.adapter_path` line, so the frozen checkpoint loads
   - set `budget_planner.enabled=false` and `cost_reward.enabled=false`
   - set `data.val_files=data/thesis_rl_control/train.parquet`
   - set `trainer.experiment_name=sft_traces_native`
   - raise `data.val_data_num` from 1024 to the number of training questions
     to trace, as a multiple of `data.val_batch_size`, because the loader
     drops a final partial batch
2. Run `sbatch eval_greedy.sh`, which writes
   `outputs/premise_eval_sft_traces_native.json`.
3. Run `build_sft_data.py` on that dump. By default it writes
   `data/sft_budgetfirst` for the Proposed condition and `data/sft_native`
   for the matched control.
4. For the Proposed warm start, run `sbatch train_sft.sh` as written.
5. For the control warm start, set `train_sft.sh` to read `data/sft_native`
   and save to `verl_checkpoints/sft_control`, then run it again.
   `train_grpo_control.sh` loads
   `verl_checkpoints/sft_control/global_step_86`.

## Evaluate each condition

For each condition, edit `eval_greedy.sh` to set `lora.adapter_path` to that
condition's `actor/best`, `data.val_files` to the matching parquet,
`budget_planner.enabled` to match the condition (with
`cost_reward.enabled=false` when the planner is off), and
`trainer.experiment_name` to a new name. To evaluate the frozen checkpoint,
drop `lora.adapter_path`.

## Train an ablation

To train an ablation, apply its overrides from the comment block in
`train_grpo_budget.sh`. The cost-only ablation also needs
`budget_planner.enabled=false`, `cost_reward.gamma=0`, `cost_reward.delta=0`,
the `data/thesis_rl_control` parquet, and the control warm start.

## Build the comparison table

Every evaluation writes per-question records to
`outputs/premise_eval_<experiment_name>.json`. By default
`scripts/analyze_baselines.py` drops the 256 checkpoint-selection records at
the start of each dump and prints the table over the 768 held-out questions.
To summarize the whole dump, pass `--selection_size 0`. Build the comparison
table from any number of dumps with

```bash
python3 scripts/analyze_baselines.py --per_source --runs \
    proposed=outputs/premise_eval_eval_budget_greedy.json \
    control=outputs/premise_eval_eval_control_greedy.json
```
