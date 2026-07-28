#!/bin/bash
#SBATCH --job-name=prep_data
#SBATCH --gres=gpu:1
#SBATCH --output=logs/output_%j.txt
#SBATCH --error=logs/error_%j.txt

# Builds both RL parquets from the same builder and seed, so the arms
# differ only in the prompt template.
#
# --budget_template also accepts think_first, minimal, reason_first and
# soft. --max_train_per_budget caps each gold-budget stratum.
#
# Needs no GPU, and `bash prepare_data.sh` runs it outside Slurm.

mkdir -p logs
mkdir -p data

# budget-aware arm declares <budget>k</budget> before reasoning
python scripts/data_process/thesis_qa.py \
    --mode rl \
    --require_budget \
    --budget_template budget_first \
    --local_dir data/thesis_rl_budgetfirst \
    --data_sources hotpotqa,2wikimultihopqa,musique \
    --max_train_per_budget 10000 \
    --seed 42

# control arm with the native Search-R1 prompt
python scripts/data_process/thesis_qa.py \
    --mode rl \
    --local_dir data/thesis_rl_control \
    --data_sources hotpotqa,2wikimultihopqa,musique \
    --max_train_per_budget 10000 \
    --seed 42

# exits nonzero when a data source has no gold_titles
python scripts/verify_gold_titles.py --parquet data/thesis_rl_budgetfirst/train.parquet

python scripts/verify_gold_titles.py --parquet data/thesis_rl_budgetfirst/test.parquet
