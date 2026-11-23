#!/bin/bash
#SBATCH --job-name=grpo_budget
#SBATCH --gres=gpu:1
#SBATCH --output=logs/output_%j.txt
#SBATCH --error=logs/error_%j.txt

# Trains the Proposed condition with the configuration behind the
# reported numbers. Coefficients and equations are in the README.
#
# Ablations are overrides of this script:
#   Budget-only without grounding
#     cost_reward.enabled=false cost_reward.cost_in_advantage=0
#   CE-off
#     actor_rollout_ref.actor.budget_ce_coeff=0
#   No-warm-start
#     drop lora.adapter_path
#
# The Cost-only ablation also needs gamma=0 delta=0 alongside
# budget_planner.enabled=false. Both terms are defined against a
# declared budget, and without a declaration they score against the
# k=5 fallback.
#
# Configure per run: adapter_path, experiment_name, default_local_dir.

mkdir -p logs
mkdir -p verl_checkpoints

python -m verl.trainer.main_ppo \
    data.train_files=data/thesis_rl_budgetfirst/train.parquet \
    data.val_files=data/thesis_rl_budgetfirst/test.parquet \
    data.train_batch_size=64 \
    data.val_batch_size=64 \
    data.val_data_num=256 \
    data.max_prompt_length=4096 \
    data.max_response_length=256 \
    data.max_start_length=2048 \
    data.max_obs_length=500 \
    data.shuffle_train_dataloader=True \
    algorithm.adv_estimator=grpo \
    algorithm.no_think_rl=false \
    actor_rollout_ref.model.path=models/sr1-3b-it \
    actor_rollout_ref.model.lora.enabled=true \
    actor_rollout_ref.model.lora.quant_4bit=true \
    actor_rollout_ref.model.lora.adapter_path=verl_checkpoints/sft_budgetfirst/global_step_86 \
    actor_rollout_ref.model.enable_gradient_checkpointing=true \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.optim.lr=5e-6 \
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.285 \
    actor_rollout_ref.actor.use_kl_loss=true \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.budget_entropy_coeff=0.01 \
    actor_rollout_ref.actor.kl_exclude_budget=true \
    actor_rollout_ref.actor.budget_ce_coeff=0.05 \
    actor_rollout_ref.actor.ppo_mini_batch_size=64 \
    actor_rollout_ref.actor.ppo_micro_batch_size=1 \
    actor_rollout_ref.actor.state_masking=true \
    actor_rollout_ref.actor.log_prob_chunk_size=512 \
    actor_rollout_ref.actor.fsdp_config.param_offload=false \
    actor_rollout_ref.actor.fsdp_config.grad_offload=false \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=true \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.temperature=1 \
    actor_rollout_ref.rollout.n_agent=5 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size=1 \
    actor_rollout_ref.ref.log_prob_micro_batch_size=1 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    retriever.url=local \
    retriever.faiss_gpu=False \
    retriever.topk=3 \
    retriever.index_path=retrieval_data/e5_IVF.index \
    retriever.corpus_path=retrieval_data/wiki-18.jsonl \
    retriever.model_path=intfloat/e5-base-v2 \
    budget_planner.enabled=true \
    budget_planner.max_budget=5 \
    budget_planner.forced_exec.enabled=false \
    cost_reward.enabled=true \
    cost_reward.gamma=0.02 \
    cost_reward.delta=0.06 \
    cost_reward.answer_metric=em \
    cost_reward.cost_in_advantage=0.5 \
    cost_reward.grounding.enabled=true \
    cost_reward.grounding.lam=0.5 \
    max_turns=8 \
    trainer.logger=['console','wandb'] \
    +trainer.val_only=false \
    +trainer.val_before_train=true \
    trainer.default_hdfs_dir=null \
    trainer.n_gpus_per_node=1 \
    trainer.nnodes=1 \
    trainer.save_freq=10 \
    trainer.test_freq=5 \
    trainer.project_name=FYP \
    trainer.experiment_name=treatment_budget \
    trainer.total_epochs=15 \
    trainer.total_training_steps=40 \
    trainer.default_local_dir=verl_checkpoints/treatment_budget
