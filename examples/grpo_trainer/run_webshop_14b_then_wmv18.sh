#!/usr/bin/env bash
# NOTE: intentionally NOT using `set -e` so that if baseline fails,
# wmv18 still runs. We keep -u (undefined vars) and pipefail.
set -uo pipefail
set -x

ORIGINAL_ARGS=("$@")
ENGINE=${1:-vllm}
if [ "$#" -gt 0 ]; then
    shift
fi
EXTRA_ARGS=("$@")

ulimit -u 65536

# --- Logging setup: output to outputs/<project>/<sequence>/<timestamp>/ ---
PROJECT_NAME="verl_agent_webshop_qwen2.5_14b_GRPO"
SEQUENCE_NAME="grpo_std_bsz8_then_WMv18_clipped0.2_MAE_coef1.0_entropyfilter0.75_groupscale"
TIMESTAMP=${WEBSHOP_14B_SEQUENCE_TIMESTAMP:-$(date +%Y%m%d_%H%M%S)}
export WEBSHOP_14B_SEQUENCE_TIMESTAMP="$TIMESTAMP"
SEQUENCE_DIR="./outputs/${PROJECT_NAME}/${SEQUENCE_NAME}/${TIMESTAMP}"
mkdir -p "$SEQUENCE_DIR"
LAUNCHER_LOG="${SEQUENCE_DIR}/launcher.log"

# If not already running in background via nohup, re-exec with nohup.
if [ -z "${_NOHUP_LAUNCHED:-}" ]; then
    export _NOHUP_LAUNCHED=1
    echo "Launching sequential 14B WebShop runs in background, logging launcher to: ${LAUNCHER_LOG}"
    nohup bash "$0" "${ORIGINAL_ARGS[@]}" > "$LAUNCHER_LOG" 2>&1 &
    echo "PID: $!"
    echo "$!" > "${SEQUENCE_DIR}/launcher.pid"
    exit 0
fi

export VLLM_ATTENTION_BACKEND=FLASH_ATTN

num_cpus_per_env_worker=0.1
train_data_size=8
val_data_size=128
group_size=8

DATA_HOME=./datasets
MODEL_HUB=${MODEL_HUB:-$HOME/models}
MODEL_PATH=$MODEL_HUB/Qwen2.5-14B-Instruct
CUDA_DEVICES=${CUDA_DEVICES:-0,1,2,3,4,5,6,7}

# We only use data preparation to indicate the modality and the data size.
python3 -m examples.data_preprocess.prepare \
    --mode 'text' \
    --train_data_size $train_data_size \
    --val_data_size $((val_data_size * 3)) \
    --local_dir $DATA_HOME/data/verl-agent/

run_grpo_baseline() {
    local run_name="grpo_std_bsz8"
    local output_dir="${SEQUENCE_DIR}/${run_name}"
    local log_file="${output_dir}/train.log"
    mkdir -p "$output_dir"

    echo "Starting ${run_name} on CUDA_VISIBLE_DEVICES=${CUDA_DEVICES}; log=${log_file}"
    (
        CUDA_VISIBLE_DEVICES=${CUDA_DEVICES} python3 -m verl.trainer.main_ppo \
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
            actor_rollout_ref.actor.kl_loss_coef=0.0001 \
            actor_rollout_ref.actor.kl_loss_type=low_var_kl \
            actor_rollout_ref.model.enable_gradient_checkpointing=True \
            actor_rollout_ref.actor.fsdp_config.param_offload=False \
            actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
            actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16 \
            actor_rollout_ref.rollout.tensor_model_parallel_size=4 \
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
            algorithm.use_kl_in_reward=False \
            algorithm.norm_adv_by_std_in_grpo=True \
            env.env_name=Webshop \
            env.seed=0 \
            env.max_steps=15 \
            env.rollout.n=$group_size \
            env.resources_per_worker.num_cpus=$num_cpus_per_env_worker \
            +env.resources_per_worker.runtime_env.conda=verl-agent-webshop \
            trainer.critic_warmup=0 \
            "trainer.logger=['console','wandb']" \
            trainer.project_name=$PROJECT_NAME \
            trainer.experiment_name=$run_name \
            trainer.n_gpus_per_node=8 \
            trainer.nnodes=1 \
            trainer.save_freq=20 \
            trainer.test_freq=10 \
            trainer.max_actor_ckpt_to_keep=5 \
            trainer.total_epochs=240 \
            trainer.val_before_train=True "${EXTRA_ARGS[@]}"
    ) > "$log_file" 2>&1
    echo "Finished ${run_name}"
}

run_wmv18() {
    local run_name="grpo_std_bsz8_WMv18_clipped0.2_MAE_coef1.0_entropyfilter0.75_groupscale"
    local output_dir="${SEQUENCE_DIR}/${run_name}"
    local log_file="${output_dir}/train.log"
    mkdir -p "$output_dir"

    echo "Starting ${run_name} on CUDA_VISIBLE_DEVICES=${CUDA_DEVICES}; log=${log_file}"
    (
        CUDA_VISIBLE_DEVICES=${CUDA_DEVICES} python3 -m verl.trainer.main_ppo \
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
            actor_rollout_ref.actor.kl_loss_coef=0.0001 \
            actor_rollout_ref.actor.kl_loss_type=low_var_kl \
            actor_rollout_ref.model.enable_gradient_checkpointing=True \
            actor_rollout_ref.actor.fsdp_config.param_offload=False \
            actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
            actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16 \
            actor_rollout_ref.rollout.tensor_model_parallel_size=4 \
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
            +actor_rollout_ref.actor.world_model_margin_prob=0.2 \
            +actor_rollout_ref.actor.world_model_loss_type=mae \
            +actor_rollout_ref.actor.world_model_margin_mean_fix=False \
            +actor_rollout_ref.actor.world_model_obs_mode=llm_predict \
            +actor_rollout_ref.actor.world_model_coef_group_scale=True \
            +actor_rollout_ref.actor.world_model_entropy_filter=True \
            +actor_rollout_ref.actor.world_model_entropy_filter_ratio=0.5 \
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
            "trainer.logger=['console','wandb']" \
            trainer.project_name=$PROJECT_NAME \
            trainer.experiment_name=$run_name \
            trainer.n_gpus_per_node=8 \
            trainer.nnodes=1 \
            trainer.save_freq=20 \
            trainer.test_freq=10 \
            trainer.max_actor_ckpt_to_keep=5 \
            trainer.total_epochs=240 \
            trainer.val_before_train=True "${EXTRA_ARGS[@]}"
    ) > "$log_file" 2>&1
    echo "Finished ${run_name}"
}

cleanup_ray() {
    local context="${1:-unknown}"
    echo "[cleanup] Stopping any lingering Ray cluster after ${context}..."
    ray stop --force >/dev/null 2>&1 || true
    # Best-effort: also kill any stray training processes that may still hold GPUs.
    pkill -9 -f 'verl.trainer.main_ppo' >/dev/null 2>&1 || true
    pkill -9 -f 'raylet'                >/dev/null 2>&1 || true
    sleep 5
    echo "[cleanup] Done."
}

run_grpo_baseline || echo "[WARN] run_grpo_baseline exited non-zero (rc=$?); continuing to run_wmv18"
cleanup_ray "run_grpo_baseline"
run_wmv18 || echo "[WARN] run_wmv18 exited non-zero (rc=$?)"
cleanup_ray "run_wmv18"

echo "All sequential 14B WebShop runs finished. Logs are under ${SEQUENCE_DIR}"
