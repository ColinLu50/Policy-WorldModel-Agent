set -x

ENGINE=${1:-vllm}

train_data_size=256
val_data_size=512
group_size=5

# --- Logging setup: output to outputs/<project>/<run>/<timestamp>/ ---
PROJECT_NAME="verl_agent_search_qwen2.5_3b"
EXPERIMENT_NAME="gigpo_WMv14_clippedMAE_nofixmean_coef1_advscale"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTPUT_DIR="./outputs/${PROJECT_NAME}/${EXPERIMENT_NAME}/${TIMESTAMP}"
mkdir -p "$OUTPUT_DIR"
LOG_FILE="${OUTPUT_DIR}/train.log"


export VLLM_ATTENTION_BACKEND=FLASH_ATTN


# GiGPO config
mode="mean_std_norm" # "mean_norm" or "mean_std_norm"
enable_similarity=True # enable similarity-based GiGPO
similarity_thresh=0.9 # similarity threshold for GiGPO


MODEL_HUB=${MODEL_HUB:-$HOME/models}
MODEL_PATH=$MODEL_HUB/Qwen2.5-3B-Instruct



TRAIN_DATA="data/searchR1_processed_direct/train.parquet"
VAL_DATA="data/searchR1_processed_direct/test.parquet"

# If not already running in background via nohup, re-exec with nohup
if [ -z "$_NOHUP_LAUNCHED" ]; then
    export _NOHUP_LAUNCHED=1
    echo "Launching in background, logging to: ${LOG_FILE}"
    nohup bash "$0" "$@" > "$LOG_FILE" 2>&1 &
    echo "PID: $!"
    echo "$!" > "${OUTPUT_DIR}/pid"
    exit 0
fi

# WMv14 + dynamic advantage scaling:
#   - Clipped MAE: per-token loss = (1 - p) * I[p <= margin_prob]
#     (world_model_loss_type=mae + margin_prob=0.2; margin_mean_fix defaults to True)
#   - world_model_coef_adv_scale=True → effective_coef = base_coef * mean(|advantages|)
#     computed on the full batch after compute_advantage (mutually exclusive with decay).
#   - base coef = 0.1 (scaled down since adv_scale multiplies by mean(|adv|))
CUDA_VISIBLE_DEVICES=0,1,2,3 python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=gigpo \
    data.train_files=$TRAIN_DATA \
    data.val_files=$VAL_DATA \
    data.train_batch_size=$train_data_size \
    data.val_batch_size=$val_data_size \
    data.max_prompt_length=4096 \
    data.max_response_length=512 \
    data.filter_overlong_prompts=True \
    data.truncation='left' \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path=$MODEL_PATH \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.1 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=512 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=$ENGINE \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.01 \
    +actor_rollout_ref.actor.use_world_model_loss=True \
    +actor_rollout_ref.actor.world_model_loss_coef=1.0 \
    +actor_rollout_ref.actor.world_model_margin_prob=0.2 \
    +actor_rollout_ref.actor.world_model_loss_type=mae \
    +actor_rollout_ref.actor.world_model_obs_mode=llm_predict \
    +actor_rollout_ref.actor.world_model_coef_adv_scale=True \
    +actor_rollout_ref.actor.world_model_margin_mean_fix=False \
    algorithm.use_kl_in_reward=False \
    algorithm.gamma=0.95 \
    algorithm.gigpo.step_advantage_w=1.0 \
    algorithm.gigpo.mode=$mode \
    algorithm.gigpo.enable_similarity=$enable_similarity \
    algorithm.gigpo.similarity_thresh=$similarity_thresh \
    env.env_name=search \
    env.seed=0 \
    env.max_steps=4 \
    env.rollout.n=$group_size \
    env.history_length=4 \
    env.search.search_url='http://127.0.0.1:5050/retrieve' \
    trainer.critic_warmup=0 \
    trainer.logger=['console','wandb'] \
    trainer.project_name=$PROJECT_NAME \
    trainer.experiment_name=$EXPERIMENT_NAME \
    trainer.n_gpus_per_node=4 \
    trainer.nnodes=1 \
    trainer.save_freq=50 \
    trainer.test_freq=50 \
    trainer.total_epochs=1 \
    trainer.val_before_train=False $@
