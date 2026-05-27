#!/usr/bin/env bash
set -x

if [ -z "${WEBSHOP_RUN_SINGLE:-}" ]; then
    ENGINE=${1:-vllm}
    if [ "$#" -gt 0 ]; then
        shift
    fi

    WEBSHOP_RUN_SINGLE=1 WEBSHOP_WM_CLIP=0.4 CUDA_VISIBLE_DEVICES=0,1 \
        bash "$0" "$ENGINE" "$@"
    WEBSHOP_RUN_SINGLE=1 WEBSHOP_WM_CLIP=0.6 CUDA_VISIBLE_DEVICES=2,3 \
        bash "$0" "$ENGINE" "$@"
    WEBSHOP_RUN_SINGLE=1 WEBSHOP_WM_CLIP=0.8 CUDA_VISIBLE_DEVICES=4,5 \
        bash "$0" "$ENGINE" "$@"
    WEBSHOP_RUN_SINGLE=1 WEBSHOP_WM_CLIP=1.0 CUDA_VISIBLE_DEVICES=6,7 \
        bash "$0" "$ENGINE" "$@"
    exit 0
fi

ENGINE=${1:-vllm}
if [ "$#" -gt 0 ]; then
    shift
fi
ulimit -u 65536


# --- Logging setup: output to outputs/<project>/<run>/<timestamp>/ ---
PROJECT_NAME="verl_agent_webshop_qwen2.5_1.5b"
CLIP_RATIO=${WEBSHOP_WM_CLIP:?WEBSHOP_WM_CLIP must be set when WEBSHOP_RUN_SINGLE=1}
EXPERIMENT_NAME="grpo_std_WMv18_clipped${CLIP_RATIO}_MAE_coef1.0_entropyfilter0.75_groupscale"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTPUT_DIR="./outputs/${PROJECT_NAME}/${EXPERIMENT_NAME}/${TIMESTAMP}"
mkdir -p "$OUTPUT_DIR"
LOG_FILE="${OUTPUT_DIR}/train.log"

# If not already running in background via nohup, re-exec with nohup
if [ -z "${_NOHUP_LAUNCHED:-}" ]; then
    export _NOHUP_LAUNCHED=1
    echo "Launching clip ${CLIP_RATIO} on CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}, logging to: ${LOG_FILE}"
    nohup bash "$0" "$ENGINE" "$@" > "$LOG_FILE" 2>&1 &
    echo "PID: $!"
    echo "$!" > "${OUTPUT_DIR}/pid"
    exit 0
fi
export VLLM_ATTENTION_BACKEND=FLASH_ATTN

num_cpus_per_env_worker=0.1

train_data_size=16
val_data_size=128
group_size=8

DATA_HOME=./datasets
MODEL_HUB=${MODEL_HUB:-$HOME/models}
MODEL_PATH=$MODEL_HUB/Qwen2.5-1.5B-Instruct

# We only use data preparation to indicate the modality and the data size.
python3 -m examples.data_preprocess.prepare \
    --mode 'text' \
    --train_data_size $train_data_size \
    --val_data_size $((val_data_size * 3)) \
    --local_dir $DATA_HOME/data/verl-agent/


# WMv18 + group-scaled clipped MAE:
#   - Clipped MAE: per-token loss = (1 - p) * I[p <= margin_prob]
#     (world_model_loss_type=mae + margin_prob=CLIP_RATIO; margin_mean_fix=False)
#   - world_model_coef_group_scale=True scales the WM coefficient by group.
#   - world_model_entropy_filter=True keeps the top 0.75 ratio of samples.
#   - world_model_loss_dedup=True deduplicates WM supervision within a batch.
#   - base coef = 1.0
python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=$DATA_HOME/data/verl-agent/text/train.parquet \
    data.val_files=$DATA_HOME/data/verl-agent/text/test.parquet \
    data.train_batch_size=$train_data_size \
    data.val_batch_size=$val_data_size \
    data.max_prompt_length=4096 \
    data.max_response_length=512 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path=$MODEL_PATH \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=64 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.name=$ENGINE \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
    +actor_rollout_ref.actor.use_world_model_loss=True \
    +actor_rollout_ref.actor.world_model_loss_coef=1.0 \
    +actor_rollout_ref.actor.world_model_margin_prob=$CLIP_RATIO \
    +actor_rollout_ref.actor.world_model_loss_type=mae \
    +actor_rollout_ref.actor.world_model_margin_mean_fix=False \
    +actor_rollout_ref.actor.world_model_obs_mode=llm_predict \
    +actor_rollout_ref.actor.world_model_coef_group_scale=True \
    +actor_rollout_ref.actor.world_model_entropy_filter=True \
    +actor_rollout_ref.actor.world_model_entropy_filter_ratio=0.75 \
    +actor_rollout_ref.actor.world_model_loss_dedup=True \
    algorithm.use_kl_in_reward=False \
    algorithm.norm_adv_by_std_in_grpo=True \
    env.env_name=Webshop \
    env.seed=0 \
    env.max_steps=15 \
    env.rollout.n=$group_size \
    env.resources_per_worker.num_cpus=$num_cpus_per_env_worker \
    +env.resources_per_worker.runtime_env.conda=verl-agent-webshop \
    trainer.critic_warmup=0 \
    trainer.logger=['console','wandb'] \
    trainer.project_name=$PROJECT_NAME \
    trainer.experiment_name=$EXPERIMENT_NAME \
    trainer.n_gpus_per_node=2 \
    trainer.nnodes=1 \
    trainer.save_freq=10 \
    trainer.max_actor_ckpt_to_keep=3 \
    trainer.test_freq=10 \
    trainer.total_epochs=160 \
    trainer.val_before_train=False "$@"
