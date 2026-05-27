set -x
ENGINE=${1:-vllm}
ulimit -u 65536

export VLLM_ATTENTION_BACKEND=FLASH_ATTN

num_cpus_per_env_worker=0.1 # The CPU resource allocated for each environment worker.

train_data_size=16
val_data_size=128
val_batch_size=128 # Evaluate 128 validation samples per run.
group_size=8

DATA_HOME=./datasets/eval_seed
MODEL_HUB=${MODEL_HUB:-$HOME/models}
MODEL_PATH=$MODEL_HUB/Qwen2.5-1.5B-Instruct

# We only use data preparation to indicate the modality and the data size.
python3 -m examples.data_preprocess.prepare \
    --mode 'text' \
    --train_data_size $train_data_size \
    --val_data_size $val_data_size \
    --local_dir $DATA_HOME/data/verl-agent/

echo "start eval"

PROJECT_NAME="verl_agent_webshop_qwen2.5_1.5b"
EXPERIMENT_NAME="grpo_std_WMv18_clipped0.2_MAE_coef1.0_entropyfilter0.75_groupscale"
VAL_CKPT_STEP=${VAL_CKPT_STEP:-150}

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="./eval_logs/${PROJECT_NAME}/${EXPERIMENT_NAME}/${TIMESTAMP}"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/eval.log"
VAL_ROLLOUT_DUMP_DIR="$LOG_DIR/val_rollouts"
VAL_SUMMARY_PATH="$LOG_DIR/summary.txt"
VAL_CKPT_STEP=${VAL_CKPT_STEP:-null}

if [ -z "$WANDB_API_KEY" ]; then
    echo "WANDB_API_KEY is not set; wandb logging may fail unless the environment is already logged in."
fi

CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-2,3} python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=$DATA_HOME/data/verl-agent/text/train.parquet \
    data.val_files=$DATA_HOME/data/verl-agent/text/test.parquet \
    data.train_batch_size=$train_data_size \
    data.val_batch_size=$val_batch_size \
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
    +actor_rollout_ref.actor.world_model_margin_prob=0.2 \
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
    trainer.val_before_train=True \
    trainer.val_only=True \
    trainer.val_summary_path=$VAL_SUMMARY_PATH \
    trainer.val_ckpt_step=$VAL_CKPT_STEP \
    +trainer.val_rollout_dump_dir=$VAL_ROLLOUT_DUMP_DIR \
    trainer.val_seeds=[0,1,2] $@ 2>&1 | tee "$LOG_FILE"
