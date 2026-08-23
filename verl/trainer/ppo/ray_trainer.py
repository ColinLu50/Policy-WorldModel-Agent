# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
FSDP PPO Trainer with Ray-based single controller.
This trainer supports model-agonistic model initialization with huggingface
"""

import hashlib
import json
import os
import uuid
from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from pprint import pprint
from typing import Dict, Optional, Type

import numpy as np
import ray
import torch
from codetiming import Timer
from omegaconf import OmegaConf, open_dict
from torch.utils.data import Dataset, Sampler
from torchdata.stateful_dataloader import StatefulDataLoader
from tqdm import tqdm

from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.base import Worker
from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
from verl.single_controller.ray.base import create_colocated_worker_cls
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.core_algos import agg_loss
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    process_validation_metrics,
)
from verl.trainer.ppo.reward import compute_reward, compute_reward_async
from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path
from verl.utils.metric import (
    reduce_metrics,
)
from verl.utils.seqlen_balancing import get_seqlen_balanced_partitions, log_seqlen_unbalance
from verl.utils.torch_functional import masked_mean
from verl.utils.tracking import ValidationGenerationsLogger
from verl.workers.rollout.async_server import AsyncLLMServerManager
from gigpo import core_gigpo

from agent_system.multi_turn_rollout import TrajectoryCollector, adjust_batch

WorkerType = Type[Worker]


# Max episode reward per env. Used by PaW reward coefficient.
# Source: agent_system/environments/env_package/<env>/envs.py (terminal reward).
# Key is lowercased env.env_name. Extend as new environments are added.
# Step R_max is assumed equal to ep R_max: GiGPO step_rewards are discounted
# returns R_t = r_t + γ R_{t+1}; in sparse-reward envs (webshop/alfworld/
# appworld/search) max(step return) = ep R_max × γ^0 = ep R_max.
ENV_MAX_REWARDS = {
    "webshop":                  10.0,
    "alfworld/alfredtwenv":     10.0,
    "alfworld/alfredthorenv":   10.0,
    "appworld":                 10.0,
    "search":                    1.0,
    "sokoban":                   1.0,
    "gym_cards/numberline-v0":  10.0,
    "gym_cards/ezpoints-v0":    10.0,
    "gym_cards/points24-v0":    10.0,
    "gym_cards/blackjack-v0":    1.5,
}


def _lookup_env_rmax(env_name: str) -> float:
    """Look up the episode R_max for a given env_name (case-insensitive).

    Raises KeyError with a clear message if the env is not registered — the
    caller should either add the env to ENV_MAX_REWARDS or disable the
    PaW reward-adaptive coefficient.
    """
    key = env_name.lower()
    if key in ENV_MAX_REWARDS:
        return ENV_MAX_REWARDS[key]
    raise KeyError(
        f"env_name {env_name!r} has no registered R_max for the PaW reward coefficient; "
        f"add to ENV_MAX_REWARDS (verl/trainer/ppo/ray_trainer.py) or disable "
        f"paw.reward_adaptive."
    )


class Role(Enum):
    """
    To create more roles dynamically, you can subclass Role and add new members
    """

    Actor = 0
    Rollout = 1
    ActorRollout = 2
    Critic = 3
    RefPolicy = 4
    RewardModel = 5
    ActorRolloutRef = 6


class AdvantageEstimator(str, Enum):
    """
    Using an enumeration class to avoid spelling errors in adv_estimator
    """

    GAE = "gae"
    GRPO = "grpo"
    REINFORCE_PLUS_PLUS = "reinforce_plus_plus"
    REINFORCE_PLUS_PLUS_BASELINE = "reinforce_plus_plus_baseline"
    REMAX = "remax"
    RLOO = "rloo"
    GRPO_PASSK = "grpo_passk"
    GiGPO = 'gigpo'


@dataclass
class ResourcePoolManager:
    """
    Define a resource pool specification. Resource pool will be initialized first.
    """

    resource_pool_spec: dict[str, list[int]]
    mapping: dict[Role, str]
    resource_pool_dict: dict[str, RayResourcePool] = field(default_factory=dict)

    def create_resource_pool(self):
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            # max_colocate_count means the number of WorkerGroups (i.e. processes) in each RayResourcePool
            # For FSDP backend, we recommend using max_colocate_count=1 that merge all WorkerGroups into one.
            # For Megatron backend, we recommend using max_colocate_count>1
            # that can utilize different WorkerGroup for differnt models
            resource_pool = RayResourcePool(process_on_nodes=process_on_nodes, use_gpu=True, max_colocate_count=1, name_prefix=resource_pool_name)
            self.resource_pool_dict[resource_pool_name] = resource_pool

        self._check_resource_available()

    def get_resource_pool(self, role: Role) -> RayResourcePool:
        """Get the resource pool of the worker_cls"""
        return self.resource_pool_dict[self.mapping[role]]

    def get_n_gpus(self) -> int:
        """Get the number of gpus in this cluster."""
        return sum([n_gpus for process_on_nodes in self.resource_pool_spec.values() for n_gpus in process_on_nodes])

    def _check_resource_available(self):
        """Check if the resource pool can be satisfied in this ray cluster."""
        node_available_resources = ray.state.available_resources_per_node()
        node_available_gpus = {node: node_info.get("GPU", 0) if "GPU" in node_info else node_info.get("NPU", 0) for node, node_info in node_available_resources.items()}

        # check total required gpus can be satisfied
        total_available_gpus = sum(node_available_gpus.values())
        total_required_gpus = sum([n_gpus for process_on_nodes in self.resource_pool_spec.values() for n_gpus in process_on_nodes])
        if total_available_gpus < total_required_gpus:
            raise ValueError(f"Total available GPUs {total_available_gpus} is less than total desired GPUs {total_required_gpus}")

        # check each resource pool can be satisfied, O(#resource_pools * #nodes)
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            num_gpus, num_nodes = process_on_nodes[0], len(process_on_nodes)
            for node, available_gpus in node_available_gpus.items():
                if available_gpus >= num_gpus:
                    node_available_gpus[node] -= num_gpus
                    num_nodes -= 1
                    if num_nodes == 0:
                        break
            if num_nodes > 0:
                raise ValueError(f"Resource pool {resource_pool_name}: {num_gpus}*{num_nodes}" + "cannot be satisfied in this ray cluster")


def apply_kl_penalty(data: DataProto, kl_ctrl: core_algos.AdaptiveKLController, kl_penalty="kl", multi_turn=False):
    """Apply KL penalty to the token-level rewards.

    This function computes the KL divergence between the reference policy and current policy,
    then applies a penalty to the token-level rewards based on this divergence.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.
        kl_ctrl (core_algos.AdaptiveKLController): Controller for adaptive KL penalty.
        kl_penalty (str, optional): Type of KL penalty to apply. Defaults to "kl".
        multi_turn (bool, optional): Whether the data is from a multi-turn conversation. Defaults to False.

    Returns:
        tuple: A tuple containing:
            - The updated data with token-level rewards adjusted by KL penalty
            - A dictionary of metrics related to the KL penalty
    """
    responses = data.batch["responses"]
    response_length = responses.size(1)
    token_level_scores = data.batch["token_level_scores"]
    batch_size = data.batch.batch_size[0]

    if multi_turn:
        loss_mask = data.batch["loss_mask"]
        response_mask = loss_mask[:, -response_length:]
    elif "response_mask" in data.batch:
        response_mask = data.batch["response_mask"]
    else:
        attention_mask = data.batch["attention_mask"]
        response_mask = attention_mask[:, -response_length:]

    # compute kl between ref_policy and current policy
    # When apply_kl_penalty, algorithm.use_kl_in_reward=True, so the reference model has been enabled.
    kld = core_algos.kl_penalty(data.batch["old_log_probs"], data.batch["ref_log_prob"], kl_penalty=kl_penalty)  # (batch_size, response_length)
    kld = kld * response_mask
    beta = kl_ctrl.value

    token_level_rewards = token_level_scores - beta * kld

    current_kl = masked_mean(kld, mask=response_mask, axis=-1)  # average over sequence
    current_kl = torch.mean(current_kl, dim=0).item()

    # according to https://github.com/huggingface/trl/blob/951ca1841f29114b969b57b26c7d3e80a39f75a0/trl/trainer/ppo_trainer.py#L837
    kl_ctrl.update(current_kl=current_kl, n_steps=batch_size)
    data.batch["token_level_rewards"] = token_level_rewards

    metrics = {"actor/reward_kl_penalty": current_kl, "actor/reward_kl_penalty_coeff": beta}

    return data, metrics

def apply_invalid_action_penalty(data: DataProto, invalid_action_penalty_coef=float):
    reward_tensor = data.batch['token_level_scores']
    if 'step_rewards' in data.batch.keys():
        step_rewards = data.batch['step_rewards']
    for i in range(len(data)):
        data_item = data[i]  # DataProtoItem

        prompt_ids = data_item.batch['prompts']

        prompt_length = prompt_ids.shape[-1]

        if 'response_mask' in data_item.batch.keys() and data_item.batch['response_mask'].sum().item() > 0:
            reward_pos = int(data_item.batch['response_mask'].nonzero(as_tuple=True)[0][-1].item())
        else:
            valid_response_length = data_item.batch['attention_mask'][prompt_length:].sum()
            reward_pos = int(valid_response_length.item()) - 1

        action_valids = data_item.non_tensor_batch['is_action_valid'].astype(np.float32)
        action_invalids = torch.tensor(1 - action_valids, dtype=torch.float32, device=prompt_ids.device).squeeze(0)
        # invalid action penalty
        # assert reward_tensor[i, valid_response_length - 1] != 0.0, f'i={i}'
        reward_tensor[i, reward_pos] -= invalid_action_penalty_coef * action_invalids

        if 'step_rewards' in data.batch.keys():
            step_rewards[i] -= invalid_action_penalty_coef * action_invalids
    
    valid_action_ratio = np.mean(data.non_tensor_batch['is_action_valid'].astype(np.float32)).item()
    metrics = {'episode/valid_action_ratio': valid_action_ratio}
    return data, metrics

def compute_response_mask(data: DataProto):
    """Compute the attention mask for the response part of the sequence.

    This function extracts the portion of the attention mask that corresponds to the model's response,
    which is used for masking computations that should only apply to response tokens.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.

    Returns:
        torch.Tensor: The attention mask for the response tokens.
    """
    responses = data.batch["responses"]
    response_length = responses.size(1)
    attention_mask = data.batch["attention_mask"]
    return attention_mask[:, -response_length:]


def move_scores_to_response_mask_end(token_scores: torch.Tensor, response_mask: torch.Tensor) -> torch.Tensor:
    """Move per-row scores to the last valid response token in response_mask."""
    if token_scores.shape != response_mask.shape:
        return token_scores
    moved = torch.zeros_like(token_scores)
    valid = response_mask.sum(-1) > 0
    if valid.any():
        last_idx = response_mask.size(-1) - 1 - response_mask.flip(-1).bool().int().argmax(dim=-1)
        rows = torch.arange(token_scores.size(0), device=token_scores.device)
        moved[rows[valid], last_idx[valid]] = token_scores.sum(-1)[valid]
    return moved


def _strip_wm_for_logprob(batch: DataProto, strip_rows: torch.Tensor = None):
    """Zero attention_mask on WM-appended response tokens so varlen flash-attn
    drops them from the forward pass. Returns the saved attention_mask for
    later restoration via :func:`_restore_attention` (or ``None`` when there
    is nothing to strip).

    The first WM token of each row stays attended on purpose: verl's varlen
    pipeline rolls labels by -1 across the packed sequence, so the LAST
    attended token in a row picks up the FIRST attended token of the next
    row as its log_prob label. If we stripped every WM token, the action's
    last token would receive a cross-row label and its old/ref log_prob
    would be wrong. Keeping WM[0] attended keeps that contamination inside
    the WM region, which downstream PPO/KL/entropy masks already exclude.

    The action-region log_probs returned by ``compute_log_prob`` /
    ``compute_ref_log_prob`` are bit-exact equivalent to running the full
    forward (verified on Qwen2.5-1.5B with bf16 + flash-attn varlen).
    """
    if "wm_obs_mask_resp" not in batch.batch:
        return None
    saved = batch.batch["attention_mask"]
    wm_mask = batch.batch["wm_obs_mask_resp"].float()
    bs, resp_len = wm_mask.shape
    if strip_rows is not None:
        strip_rows = strip_rows.to(device=wm_mask.device, dtype=torch.bool)
        if strip_rows.numel() != bs:
            raise ValueError(f"strip_rows has {strip_rows.numel()} rows, expected {bs}")
        strip = torch.zeros_like(wm_mask)
        strip[strip_rows] = wm_mask[strip_rows]
    else:
        strip = wm_mask.clone()
    has_wm = wm_mask.sum(dim=1) > 0
    if strip_rows is not None:
        has_wm = has_wm & strip_rows
    if has_wm.any():
        first_idx = wm_mask.argmax(dim=1)  # (bs,) first 1-position per row
        rows = torch.arange(bs, device=wm_mask.device)[has_wm]
        strip[rows, first_idx[has_wm]] = 0.0  # keep WM[0] attended
    new_attn = saved.clone()
    new_attn[:, -resp_len:] = saved[:, -resp_len:] * (1 - strip.long())
    batch.batch["attention_mask"] = new_attn
    return saved


def _restore_attention(batch: DataProto, saved):
    if saved is not None:
        batch.batch["attention_mask"] = saved


def compute_advantage(data: DataProto, adv_estimator, gamma=1.0, lam=1.0, num_repeat=1, multi_turn=False, norm_adv_by_std_in_grpo=True, step_advantage_w=1.0, gigpo_mode="mean_std_norm", gigpo_enable_similarity=False, gigpo_similarity_thresh=0.95, **kwargs):
    """Compute advantage estimates for policy optimization.

    This function computes advantage estimates using various estimators like GAE, GRPO, REINFORCE++, etc.
    The advantage estimates are used to guide policy optimization in RL algorithms.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.
        adv_estimator: The advantage estimator to use (e.g., GAE, GRPO, REINFORCE++).
        gamma (float, optional): Discount factor for future rewards. Defaults to 1.0.
        lam (float, optional): Lambda parameter for GAE. Defaults to 1.0.
        num_repeat (int, optional): Number of times to repeat the computation. Defaults to 1.
        multi_turn (bool, optional): Whether the data is from a multi-turn conversation. Defaults to False.
        norm_adv_by_std_in_grpo (bool, optional): Whether to normalize advantages by standard deviation in GRPO. Defaults to True.

    Returns:
        DataProto: The updated data with computed advantages and returns.
    """
    # Back-compatible with trainers that do not compute response mask in fit
    if "response_mask" not in data.batch:
        data.batch["response_mask"] = compute_response_mask(data)
    # prepare response group
    # TODO: add other ways to estimate advantages
    if adv_estimator == AdvantageEstimator.GAE:
        advantages, returns = core_algos.compute_gae_advantage_return(
            token_level_rewards=data.batch["token_level_rewards"],
            values=data.batch["values"],
            response_mask=data.batch["response_mask"],
            gamma=gamma,
            lam=lam,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
        if kwargs.get("paw_reward_adaptive", False):
            batch_mean = core_algos.compute_batch_reward_mean(data.batch["token_level_rewards"])
            data.batch["wm_ep_group_mean"] = batch_mean.to(advantages.device)
        if kwargs.get("use_pf_ppo", False):
            data = core_algos.compute_pf_ppo_reweight_data(
                data,
                kwargs.get("pf_ppo_reweight_method", "pow"),
                kwargs.get("pf_ppo_weight_pow", 2.0),
            )
    elif adv_estimator == AdvantageEstimator.GRPO:
        # TODO: test on more adv estimator type
        grpo_calculation_mask = data.batch["response_mask"]
        if multi_turn:
            # If multi-turn, replace the mask with the relevant part of loss_mask
            response_length = grpo_calculation_mask.size(1)  # Get length from the initial response mask
            grpo_calculation_mask = data.batch["loss_mask"][:, -response_length:]  # This mask is the one intended for GRPO
        # Call compute_grpo_outcome_advantage with parameters matching its definition
        advantages, returns, ep_mean_vec = core_algos.compute_grpo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=grpo_calculation_mask,
            index=data.non_tensor_batch["uid"],
            traj_index=data.non_tensor_batch['traj_uid'],
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
        # PaW reward coefficient: per-row ep group mean; step mean unavailable for GRPO.
        data.batch["wm_ep_group_mean"] = ep_mean_vec.to(advantages.device)
    elif adv_estimator == AdvantageEstimator.GRPO_PASSK:
        advantages, returns = core_algos.compute_grpo_passk_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
            traj_index=data.non_tensor_batch['traj_uid'],
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.REINFORCE_PLUS_PLUS_BASELINE:
        advantages, returns = core_algos.compute_reinforce_plus_plus_baseline_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
            traj_index=data.non_tensor_batch['traj_uid'],
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.REINFORCE_PLUS_PLUS:
        advantages, returns = core_algos.compute_reinforce_plus_plus_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            gamma=gamma,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.REMAX:
        advantages, returns = core_algos.compute_remax_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            reward_baselines=data.batch["reward_baselines"],
            response_mask=data.batch["response_mask"],
        )

        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.RLOO:
        advantages, returns, ep_mean_vec = core_algos.compute_rloo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
            traj_index=data.non_tensor_batch['traj_uid'],
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
        # PaW reward coefficient: RLOO can use the same prompt-level group mean
        # reward as GRPO; the leave-one-out baseline remains only for advantage.
        data.batch["wm_ep_group_mean"] = ep_mean_vec.to(advantages.device)
    elif adv_estimator == AdvantageEstimator.GiGPO:
        advantages, returns, ep_mean_vec = core_gigpo.compute_gigpo_outcome_advantage(
            token_level_rewards=data.batch['token_level_rewards'], # for episode advantage computing
            step_rewards=data.batch['step_rewards'], # for step group reward computing
            response_mask=data.batch['response_mask'],
            anchor_obs=data.non_tensor_batch['anchor_obs'],
            index=data.non_tensor_batch['uid'],
            traj_index=data.non_tensor_batch['traj_uid'],
            episode_rewards=data.non_tensor_batch.get('episode_rewards', None),
            step_advantage_w=step_advantage_w,
            mode=gigpo_mode,
            enable_similarity=gigpo_enable_similarity,
            similarity_thresh=gigpo_similarity_thresh,
            )
        data.batch['advantages'] = advantages
        data.batch['returns'] = returns
        # PaW reward coefficient: per-row traj-level ep group mean (no step term).
        data.batch["wm_ep_group_mean"] = ep_mean_vec.to(advantages.device)
    else:
        raise NotImplementedError
    return data


@contextmanager
def _timer(name: str, timing_raw: Dict[str, float]):
    """Context manager for timing code execution.

    This utility function measures the execution time of code within its context
    and accumulates the timing information in the provided dictionary.

    Args:
        name (str): The name/identifier for this timing measurement.
        timing_raw (Dict[str, float]): Dictionary to store timing information.

    Yields:
        None: This is a context manager that yields control back to the code block.
    """
    with Timer(name=name, logger=None) as timer:
        yield
    if name not in timing_raw:
        timing_raw[name] = 0
    timing_raw[name] += timer.last


class RayPPOTrainer:
    """
    Note that this trainer runs on the driver process on a single CPU/GPU node.
    """

    # TODO: support each role have individual ray_worker_group_cls,
    # i.e., support different backend of different role
    def __init__(
        self,
        config,
        tokenizer,
        role_worker_mapping: dict[Role, WorkerType],
        resource_pool_manager: ResourcePoolManager,
        ray_worker_group_cls: RayWorkerGroup = RayWorkerGroup,
        processor=None,
        reward_fn=None,
        val_reward_fn=None,
        train_dataset: Optional[Dataset] = None,
        val_dataset: Optional[Dataset] = None,
        collate_fn=None,
        train_sampler: Optional[Sampler] = None,
        device_name="cuda",
        traj_collector: TrajectoryCollector = None,
        envs=None,
        val_envs=None,
    ):
        """Initialize distributed PPO trainer with Ray backend."""

        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config
        self.reward_fn = reward_fn
        self.val_reward_fn = val_reward_fn
        self.envs = envs
        self.val_envs = val_envs
        self.traj_collector = traj_collector

        self.hybrid_engine = config.actor_rollout_ref.hybrid_engine
        assert self.hybrid_engine, "Currently, only support hybrid engine"

        if self.hybrid_engine:
            assert Role.ActorRollout in role_worker_mapping, f"{role_worker_mapping.keys()=}"

        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.use_reference_policy = Role.RefPolicy in role_worker_mapping
        self.use_rm = Role.RewardModel in role_worker_mapping
        self.ray_worker_group_cls = ray_worker_group_cls
        self.device_name = device_name
        self.validation_generations_logger = ValidationGenerationsLogger()

        # if ref_in_actor is True, the reference policy will be actor without lora applied
        self.ref_in_actor = config.actor_rollout_ref.model.get('lora_rank', 0) > 0

        # define in-reward KL control
        # kl loss control currently not suppoorted
        if config.algorithm.use_kl_in_reward:
            self.kl_ctrl_in_reward = core_algos.get_kl_controller(config.algorithm.kl_ctrl)

        if self.config.algorithm.adv_estimator == AdvantageEstimator.GAE:
            self.use_critic = True
        elif self.config.algorithm.adv_estimator in [
            AdvantageEstimator.GRPO,
            AdvantageEstimator.GRPO_PASSK,
            AdvantageEstimator.REINFORCE_PLUS_PLUS,
            AdvantageEstimator.REMAX,
            AdvantageEstimator.RLOO,
            AdvantageEstimator.REINFORCE_PLUS_PLUS_BASELINE,
            AdvantageEstimator.GiGPO
        ]:
            self.use_critic = False
        else:
            raise NotImplementedError

        self._validate_config()
        self._create_dataloader(train_dataset, val_dataset, collate_fn, train_sampler)

    def _validate_config(self):
        config = self.config
        paw_config = config.actor_rollout_ref.actor.get("paw", {})
        if paw_config.get("enabled", False):
            selection_ratio = float(paw_config.get("selection_ratio", 0.75))
            cmae_threshold = float(paw_config.get("cmae_threshold", 0.2))
            loss_coefficient = float(paw_config.get("loss_coefficient", 1.0))
            loss_type = paw_config.get("loss_type", "cmae")
            if not 0.0 < selection_ratio <= 1.0:
                raise ValueError("paw.selection_ratio must be in (0, 1].")
            if loss_type not in {"cmae", "ce"}:
                raise ValueError("paw.loss_type must be 'cmae' or 'ce'.")
            if not 0.0 <= cmae_threshold <= 1.0:
                raise ValueError("paw.cmae_threshold must be in [0, 1].")
            if loss_coefficient < 0.0:
                raise ValueError("paw.loss_coefficient must be non-negative.")

        # number of GPUs total
        n_gpus = config.trainer.n_gpus_per_node * config.trainer.nnodes

        # 1. Check total batch size for data correctness
        real_train_batch_size = config.data.train_batch_size * config.actor_rollout_ref.rollout.n
        assert real_train_batch_size % n_gpus == 0, f"real_train_batch_size ({real_train_batch_size}) must be divisible by total n_gpus ({n_gpus})."

        # A helper function to check "micro_batch_size" vs "micro_batch_size_per_gpu"
        # We throw an error if the user sets both. The new convention is "..._micro_batch_size_per_gpu".
        def check_mutually_exclusive(mbs, mbs_per_gpu, name: str):
            settings = {
                "actor_rollout_ref.actor": "micro_batch_size",
                "critic": "micro_batch_size",
                "reward_model": "micro_batch_size",
                "actor_rollout_ref.ref": "log_prob_micro_batch_size",
                "actor_rollout_ref.rollout": "log_prob_micro_batch_size",
            }

            if name in settings:
                param = settings[name]
                param_per_gpu = f"{param}_per_gpu"

                if mbs is None and mbs_per_gpu is None:
                    raise ValueError(f"[{name}] Please set at least one of '{name}.{param}' or '{name}.{param_per_gpu}'.")

                if mbs is not None and mbs_per_gpu is not None:
                    raise ValueError(f"[{name}] You have set both '{name}.{param}' AND '{name}.{param_per_gpu}'. Please remove '{name}.{param}' because only '*_{param_per_gpu}'" + "is supported (the former is deprecated).")

        if not config.actor_rollout_ref.actor.use_dynamic_bsz:
            # actor: ppo_micro_batch_size vs. ppo_micro_batch_size_per_gpu
            check_mutually_exclusive(
                config.actor_rollout_ref.actor.ppo_micro_batch_size,
                config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu,
                "actor_rollout_ref.actor",
            )

            if self.use_reference_policy:
                # reference: log_prob_micro_batch_size vs. log_prob_micro_batch_size_per_gpu
                check_mutually_exclusive(
                    config.actor_rollout_ref.ref.log_prob_micro_batch_size,
                    config.actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu,
                    "actor_rollout_ref.ref",
                )

            #  The rollout section also has log_prob_micro_batch_size vs. log_prob_micro_batch_size_per_gpu
            check_mutually_exclusive(
                config.actor_rollout_ref.rollout.log_prob_micro_batch_size,
                config.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu,
                "actor_rollout_ref.rollout",
            )

        if self.use_critic and not config.critic.use_dynamic_bsz:
            # Check for critic micro-batch size conflicts
            check_mutually_exclusive(config.critic.ppo_micro_batch_size, config.critic.ppo_micro_batch_size_per_gpu, "critic")

        # Check for reward model micro-batch size conflicts
        if config.reward_model.enable and not config.reward_model.use_dynamic_bsz:
            check_mutually_exclusive(config.reward_model.micro_batch_size, config.reward_model.micro_batch_size_per_gpu, "reward_model")

        # Actor
        # check if train_batch_size is larger than ppo_mini_batch_size
        # if NOT dynamic_bsz, we must ensure:
        #    ppo_mini_batch_size is divisible by ppo_micro_batch_size
        #    ppo_micro_batch_size * sequence_parallel_size >= n_gpus
        if not config.actor_rollout_ref.actor.use_dynamic_bsz:
            # assert config.data.train_batch_size >= config.actor_rollout_ref.actor.ppo_mini_batch_size
            sp_size = config.actor_rollout_ref.actor.get("ulysses_sequence_parallel_size", 1)
            if config.actor_rollout_ref.actor.ppo_micro_batch_size is not None:
                assert config.actor_rollout_ref.actor.ppo_mini_batch_size % config.actor_rollout_ref.actor.ppo_micro_batch_size == 0
                assert config.actor_rollout_ref.actor.ppo_micro_batch_size * sp_size >= n_gpus

        assert config.actor_rollout_ref.actor.loss_agg_mode in [
            "token-mean",
            "seq-mean-token-sum",
            "seq-mean-token-mean",
            "seq-mean-token-sum-norm",
        ], f"Invalid loss_agg_mode: {config.actor_rollout_ref.actor.loss_agg_mode}"

        if config.algorithm.use_kl_in_reward and config.actor_rollout_ref.actor.use_kl_loss:
            print("NOTICE: You have both enabled in-reward kl and kl loss.")

        # critic
        if self.use_critic and not config.critic.use_dynamic_bsz:
            # assert config.data.train_batch_size >= config.critic.ppo_mini_batch_size
            sp_size = config.critic.get("ulysses_sequence_parallel_size", 1)
            if config.critic.ppo_micro_batch_size is not None:
                assert config.critic.ppo_mini_batch_size % config.critic.ppo_micro_batch_size == 0
                assert config.critic.ppo_micro_batch_size * sp_size >= n_gpus

        # Check if use_remove_padding is enabled when using sequence parallelism for fsdp
        if config.actor_rollout_ref.actor.strategy == "fsdp" and (config.actor_rollout_ref.actor.get("ulysses_sequence_parallel_size", 1) > 1 or config.actor_rollout_ref.ref.get("ulysses_sequence_parallel_size", 1) > 1):
            assert config.actor_rollout_ref.model.use_remove_padding, "When using sequence parallelism for actor/ref policy, you must enable `use_remove_padding`."

        if self.use_critic and config.critic.strategy == "fsdp":
            if config.critic.get("ulysses_sequence_parallel_size", 1) > 1:
                assert config.critic.model.use_remove_padding, "When using sequence parallelism for critic, you must enable `use_remove_padding`."

        if config.data.get("val_batch_size", None) is not None:
            print("WARNING: val_batch_size is deprecated." + " Validation datasets are sent to inference engines as a whole batch," + " which will schedule the memory themselves.")

        # check eval config
        if config.actor_rollout_ref.rollout.val_kwargs.do_sample:
            assert config.actor_rollout_ref.rollout.temperature > 0, "validation gen temperature should be greater than 0 when enabling do_sample"

        # check multi_turn with tool config
        if config.actor_rollout_ref.rollout.multi_turn.enable:
            assert config.actor_rollout_ref.rollout.multi_turn.tool_config_path is not None, "tool_config_path must be set when enabling multi_turn with tool, due to no role-playing support"
            assert config.algorithm.adv_estimator in [AdvantageEstimator.GRPO], "only GRPO is tested for multi-turn with tool"

        print("[validate_config] All configuration checks passed successfully!")

    def _create_dataloader(self, train_dataset, val_dataset, collate_fn, train_sampler):
        """
        Creates the train and validation dataloaders.
        """
        # TODO: we have to make sure the batch size is divisible by the dp size
        from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler

        if train_dataset is None:
            train_dataset = create_rl_dataset(self.config.data.train_files, self.config.data, self.tokenizer, self.processor)
        if val_dataset is None:
            val_dataset = create_rl_dataset(self.config.data.val_files, self.config.data, self.tokenizer, self.processor)
        self.train_dataset, self.val_dataset = train_dataset, val_dataset

        if train_sampler is None:
            train_sampler = create_rl_sampler(self.config.data, self.train_dataset)
        if collate_fn is None:
            from verl.utils.dataset.rl_dataset import collate_fn as default_collate_fn

            collate_fn = default_collate_fn

        self.train_dataloader = StatefulDataLoader(
            dataset=self.train_dataset,
            batch_size=self.config.data.get("gen_batch_size", self.config.data.train_batch_size),
            num_workers=self.config.data.get("dataloader_num_workers", 8),
            drop_last=True,
            collate_fn=collate_fn,
            sampler=train_sampler,
        )

        val_batch_size = self.config.data.val_batch_size  # Prefer config value if set
        if val_batch_size is None:
            val_batch_size = len(self.val_dataset)

        self.val_dataloader = StatefulDataLoader(
            dataset=self.val_dataset,
            batch_size=val_batch_size,
            num_workers=self.config.data.get("dataloader_num_workers", 8),
            shuffle=False,
            drop_last=False,
            collate_fn=collate_fn,
        )

        assert len(self.train_dataloader) >= 1, "Train dataloader is empty!"
        assert len(self.val_dataloader) >= 1, "Validation dataloader is empty!"

        print(f"Size of train dataloader: {len(self.train_dataloader)}, Size of val dataloader: {len(self.val_dataloader)}")

        total_training_steps = len(self.train_dataloader) * self.config.trainer.total_epochs

        if self.config.trainer.total_training_steps is not None:
            total_training_steps = self.config.trainer.total_training_steps

        self.total_training_steps = total_training_steps
        print(f"Total training steps: {self.total_training_steps}")

        try:
            OmegaConf.set_struct(self.config, True)
            with open_dict(self.config):
                if OmegaConf.select(self.config, "actor_rollout_ref.actor.optim"):
                    self.config.actor_rollout_ref.actor.optim.total_training_steps = total_training_steps
                if OmegaConf.select(self.config, "critic.optim"):
                    self.config.critic.optim.total_training_steps = total_training_steps
        except Exception as e:
            print(f"Warning: Could not set total_training_steps in config. Structure missing? Error: {e}")

    def _dump_generations(self, inputs, outputs, scores, reward_extra_infos_dict, dump_path):
        """Dump rollout/validation samples as JSONL."""
        os.makedirs(dump_path, exist_ok=True)
        filename = os.path.join(dump_path, f"{self.global_steps}.jsonl")

        n = len(inputs)
        base_data = {
            "input": inputs,
            "output": outputs,
            "score": scores,
            "step": [self.global_steps] * n,
        }

        for k, v in reward_extra_infos_dict.items():
            if len(v) == n:
                base_data[k] = v

        with open(filename, "w") as f:
            for i in range(n):
                entry = {k: v[i] for k, v in base_data.items()}
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

        print(f"Dumped generations to {filename}")

    def _maybe_log_val_generations(self, inputs, outputs, scores):
        """Log a table of validation samples to the configured logger (wandb or swanlab)"""

        generations_to_log = self.config.trainer.log_val_generations

        if generations_to_log == 0:
            return

        import numpy as np

        # Create tuples of (input, output, score) and sort by input text
        samples = list(zip(inputs, outputs, scores))
        samples.sort(key=lambda x: x[0])  # Sort by input text

        # Use fixed random seed for deterministic shuffling
        rng = np.random.RandomState(42)
        rng.shuffle(samples)

        # Take first N samples after shuffling
        samples = samples[:generations_to_log]

        # Log to each configured logger
        self.validation_generations_logger.log(self.config.trainer.logger, samples, self.global_steps)

    # ------------------------------------------------------------------
    # Validation rollout dump helpers save per-sample raw artifacts so we
    # can reconstruct & visualize val behavior offline without re-running
    # rollout.
    def _append_val_dump_rows(
        self,
        rows: list,
        test_output_gen_batch,
        reward_tensor,
        scores: list,
    ) -> None:
        """Append one row per sample to ``rows`` for the current val mini-batch.

        We keep this self-contained and fail-soft: any exception here should
        not break validation. Model inputs/outputs are stored as token ids;
        environment observations are stored as text. Do not use the validation
        table accumulators here: in multi-turn environments one dataloader
        prompt expands into multiple step rows, so global list slices are not
        row-aligned with rollout steps.
        """
        try:
            bs = test_output_gen_batch.batch['input_ids'].size(0)
            input_ids = test_output_gen_batch.batch['input_ids']
            responses = test_output_gen_batch.batch['responses']
            attn = test_output_gen_batch.batch['attention_mask']
            non_tensor = test_output_gen_batch.non_tensor_batch

            prompts = test_output_gen_batch.batch.get('prompts', None)
            resp_len = responses.size(1)
            if prompts is not None:
                prompt_len = prompts.size(1)
                prompt_ids = prompts
                prompt_attn = attn[:, :prompt_len] if attn.size(1) >= prompt_len else None
            else:
                prompt_len = max(input_ids.size(1) - resp_len, 0)
                prompt_ids = input_ids[:, :prompt_len]
                prompt_attn = attn[:, :prompt_len] if prompt_len > 0 else None
            response_attn = attn[:, -resp_len:] if attn.size(1) >= resp_len else None

            def _ids_to_list(ids, mask=None):
                try:
                    if mask is not None:
                        ids = ids[mask.bool()]
                    return [int(x) for x in ids.detach().cpu().tolist()]
                except Exception:
                    return []

            def _nt_get(key):
                arr = non_tensor.get(key, None)
                return arr if arr is not None else [None] * bs

            task_ids = _nt_get('task_id')
            uids = _nt_get('uid')
            traj_uids = _nt_get('traj_uid')
            step_idxs = _nt_get('step_idx')
            data_sources = _nt_get('data_source')
            tool_calls = _nt_get('tool_callings')
            # obs text per step (set in preprocess_single_sample; may be
            # numpy arrays for image obs — stringify defensively)
            anchor_obs_arr = _nt_get('anchor_obs')
            next_obs_arr = _nt_get('next_obs_text')
            next_anchor_obs_arr = _nt_get('next_anchor_obs')
            dones = _nt_get('done')

            def _obs_to_jsonable(o):
                if o is None:
                    return None
                if isinstance(o, str):
                    return o
                # numpy scalar / array / anything else → string repr
                try:
                    import numpy as _np
                    if isinstance(o, _np.ndarray):
                        # skip large image arrays; just record shape/dtype
                        if o.dtype.kind in ('U', 'S', 'O'):
                            return o.tolist() if o.ndim == 0 else [str(x) for x in o.tolist()]
                        return f"<ndarray shape={o.shape} dtype={o.dtype}>"
                except Exception:
                    pass
                return str(o)

            for i in range(bs):
                next_env_obs = next_anchor_obs_arr[i] if next_anchor_obs_arr[i] is not None else next_obs_arr[i]
                row = {
                    'global_step': getattr(self, 'global_steps', -1),
                    'task_id': None if task_ids[i] is None else str(task_ids[i]),
                    'uid': None if uids[i] is None else str(uids[i]),
                    'traj_uid': None if traj_uids[i] is None else str(traj_uids[i]),
                    'step_idx': int(step_idxs[i]) if step_idxs[i] is not None else None,
                    'data_source': None if data_sources[i] is None else str(data_sources[i]),
                    'tool_callings': None if tool_calls[i] is None else (int(tool_calls[i]) if hasattr(tool_calls[i], '__int__') else str(tool_calls[i])),
                    'reward': float(reward_tensor[i].sum().item()),
                    'score': float(scores[i]),
                    'done': bool(dones[i]) if dones[i] is not None else None,
                    'input_ids': _ids_to_list(prompt_ids[i], prompt_attn[i] if prompt_attn is not None else None),
                    'output_ids': _ids_to_list(responses[i], response_attn[i] if response_attn is not None else None),
                    'env_obs': _obs_to_jsonable(anchor_obs_arr[i]),
                    'env_next_obs': _obs_to_jsonable(next_env_obs),
                }
                rows.append(row)
        except Exception as e:
            # fail-soft: never let dump break training/validation
            print(f"[val_rollout_dump] WARN: append row failed: {type(e).__name__}: {e}")

    def _flush_val_dump_rows(self, dump_dir: str, rows: list) -> None:
        """Write accumulated val rollout rows to parquet, with a torch fallback."""
        try:
            os.makedirs(dump_dir, exist_ok=True)
            step = getattr(self, 'global_steps', 0)
            path = os.path.join(dump_dir, f"val_rollout_step{int(step):05d}.parquet")
            try:
                import pandas as pd
                pd.DataFrame(rows).to_parquet(path, index=False)
            except Exception as parquet_e:
                path = os.path.join(dump_dir, f"val_rollout_step{int(step):05d}.pt")
                torch.save(rows, path)
                print(
                    f"[val_rollout_dump] WARN: parquet write failed "
                    f"({type(parquet_e).__name__}: {parquet_e}); wrote torch data instead."
                )
            try:
                kb = os.path.getsize(path) / 1024.0
                print(f"[val_rollout_dump] wrote {len(rows)} rows → {path} ({kb:.1f} KB)")
            except OSError:
                print(f"[val_rollout_dump] wrote {len(rows)} rows → {path}")
        except Exception as e:
            print(f"[val_rollout_dump] WARN: flush failed: {type(e).__name__}: {e}")

    def _validate(self):
        val_seeds = self.config.trainer.get("val_seeds", None)
        val_env_items = list(self.val_envs.items()) if isinstance(self.val_envs, dict) else [(None, self.val_envs)]

        if val_seeds is None:
            metrics = {}
            base_dump_dir = self.config.trainer.get('val_rollout_dump_dir', '')
            for split_name, val_envs in val_env_items:
                metric_prefix = f"val/{split_name}" if split_name else "val"
                val_dump_dir = os.path.join(base_dump_dir, split_name) if base_dump_dir and split_name else base_dump_dir
                metrics.update(self._validate_once(val_envs=val_envs, metric_prefix=metric_prefix, val_dump_dir=val_dump_dir))
            self._write_val_summary(metrics)
            return metrics

        seeds = [int(seed) for seed in val_seeds]
        if len(seeds) == 0:
            metrics = {}
            base_dump_dir = self.config.trainer.get('val_rollout_dump_dir', '')
            for split_name, val_envs in val_env_items:
                metric_prefix = f"val/{split_name}" if split_name else "val"
                val_dump_dir = os.path.join(base_dump_dir, split_name) if base_dump_dir and split_name else base_dump_dir
                metrics.update(self._validate_once(val_envs=val_envs, metric_prefix=metric_prefix, val_dump_dir=val_dump_dir))
            self._write_val_summary(metrics)
            return metrics

        all_metrics = {}
        metric_values = defaultdict(list)
        base_dump_dir = self.config.trainer.get('val_rollout_dump_dir', '')

        for split_name, val_envs in val_env_items:
            split_prefix = f"val/{split_name}" if split_name else "val"
            for seed in seeds:
                val_env_seed = seed + 1000
                split_msg = f" split={split_name}" if split_name else ""
                print(f"[validation] running{split_msg} seed={seed} (val_env_seed={val_env_seed})")
                if hasattr(val_envs, "reseed"):
                    val_envs.reseed(val_env_seed)
                else:
                    print(f"[validation] WARN: val_envs does not support reseed; seed={seed} may reuse the initial validation env")

                if base_dump_dir:
                    val_dump_dir = os.path.join(base_dump_dir, split_name, f"seed_{seed}") if split_name else os.path.join(base_dump_dir, f"seed_{seed}")
                else:
                    val_dump_dir = None
                seed_prefix = f"{split_prefix}/seed_{seed}"
                seed_metrics = self._validate_once(
                    val_envs=val_envs,
                    metric_prefix=seed_prefix,
                    val_dump_dir=val_dump_dir,
                )
                all_metrics.update(seed_metrics)

                for key, value in seed_metrics.items():
                    if isinstance(value, (int, float, np.number)) and key.startswith(seed_prefix + "/"):
                        base_key = f"{split_prefix}/" + key[len(seed_prefix) + 1:]
                        metric_values[base_key].append(float(value))

        for key, values in metric_values.items():
            mean_value = float(np.mean(values))
            std_value = float(np.std(values))
            all_metrics[key] = mean_value
            all_metrics[f"{key}/mean"] = mean_value
            all_metrics[f"{key}/std"] = std_value

        self._write_val_summary(all_metrics, seeds=seeds)
        return all_metrics

    def _write_val_summary(self, metrics, seeds=None):
        summary_path = self.config.trainer.get("val_summary_path", None)
        if not summary_path:
            return

        summary_path = os.path.abspath(summary_path)
        os.makedirs(os.path.dirname(summary_path), exist_ok=True)

        seed_lines = []
        summary_lines = []
        for key in sorted(metrics):
            value = metrics[key]
            if not isinstance(value, (int, float, np.number)):
                continue
            line = f"{key}\t{float(value):.10f}"
            if "/seed_" in key:
                seed_lines.append(line)
            else:
                summary_lines.append(line)

        with open(summary_path, "w") as f:
            f.write("Validation Summary\n")
            f.write(f"global_step\t{getattr(self, 'global_steps', 0)}\n")
            if seeds is not None:
                f.write(f"seeds\t{','.join(str(seed) for seed in seeds)}\n")
            f.write("\n[seed_metrics]\n")
            f.write("\n".join(seed_lines))
            f.write("\n\n[summary_metrics]\n")
            f.write("\n".join(summary_lines))
            f.write("\n")

        print(f"[validation] wrote summary to {summary_path}")

    def _validate_once(self, val_envs=None, metric_prefix="val", val_dump_dir=None):
        if val_envs is None:
            val_envs = self.val_envs

        reward_tensor_lst = []
        data_source_lst = []
        tool_calling_list = []
        traj_uid_list = []
        success_rate_dict = {}

        # Lists to collect samples for the table
        sample_inputs = []
        sample_outputs = []
        sample_scores = []

        # Optional validation rollout dump (model token ids + environment text)
        if val_dump_dir is None:
            val_dump_dir = self.config.trainer.get('val_rollout_dump_dir', '')
        val_dump_rows = [] if val_dump_dir else None

        for test_data in self.val_dataloader:
            test_batch = DataProto.from_single_dict(test_data)

            # repeat test batch
            test_batch = test_batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.val_kwargs.n, interleave=True)

            # we only do validation on rule-based rm
            if self.config.reward_model.enable and test_batch[0].non_tensor_batch["reward_model"]["style"] == "model":
                return {}

            # Store original inputs
            input_ids = test_batch.batch["input_ids"]
            # TODO: Can we keep special tokens except for padding tokens?
            input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in input_ids]
            sample_inputs.extend(input_texts)

            batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
            non_tensor_batch_keys_to_pop = ["raw_prompt_ids", "data_source"]
            if "multi_modal_data" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("multi_modal_data")
            if "raw_prompt" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("raw_prompt")
            if "tools_kwargs" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("tools_kwargs")
            if "env_kwargs" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("env_kwargs")
            test_gen_batch = test_batch.pop(
                batch_keys=batch_keys_to_pop,
                non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
            )

            test_gen_batch.meta_info = {
                "eos_token_id": self.tokenizer.eos_token_id,
                "pad_token_id": self.tokenizer.pad_token_id,
                "recompute_log_prob": False,
                "do_sample": self.config.actor_rollout_ref.rollout.val_kwargs.do_sample,
                "validate": True,
            }
            print(f"test_gen_batch meta info: {test_gen_batch.meta_info}")

            # # pad to be divisible by dp_size
            # test_gen_batch_padded, pad_size = pad_dataproto_to_divisor(test_gen_batch, self.actor_rollout_wg.world_size)
            # test_output_gen_batch_padded = self.actor_rollout_wg.generate_sequences(test_gen_batch_padded)

            # # unpad
            # test_output_gen_batch = unpad_dataproto(test_output_gen_batch_padded, pad_size=pad_size)

            ################ agent-environment loop ###############
            test_output_gen_batch = self.traj_collector.multi_turn_loop(
                                                    gen_batch=test_gen_batch,
                                                    actor_rollout_wg=self.actor_rollout_wg,
                                                    envs=val_envs,
                                                    is_train=False,
                                                    )
            print('validation generation end')
            del test_batch
            test_batch = test_output_gen_batch
            # Store generated outputs
            output_ids = test_output_gen_batch.batch["responses"]
            output_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in output_ids]
            sample_outputs.extend(output_texts)

            # test_batch = test_batch.union(test_output_gen_batch)

            # evaluate using reward_function
            result = self.val_reward_fn(test_batch, return_dict=True)
            reward_tensor = result["reward_tensor"]
            scores = reward_tensor.sum(-1).cpu().tolist()
            sample_scores.extend(scores)

            # Optionally accumulate per-sample raw rollout artifacts
            if val_dump_rows is not None:
                self._append_val_dump_rows(
                    val_dump_rows,
                    test_output_gen_batch,
                    reward_tensor,
                    scores,
                )

            reward_tensor_lst.append(reward_tensor)
            data_source_lst.append(test_batch.non_tensor_batch.get('data_source', ['unknown'] * reward_tensor.shape[0]))
            tool_calling_list.append(test_output_gen_batch.non_tensor_batch['tool_callings'])
            traj_uid_list.append(test_output_gen_batch.non_tensor_batch['traj_uid'])
            # success rate
            for k in test_batch.non_tensor_batch.keys():
                if 'success_rate' in k:
                    if k not in success_rate_dict:
                        success_rate_dict[k] = []
                    success_rate_dict[k].append(test_batch.non_tensor_batch[k][0])
                    # all success_rate should be the same
                    for i in range(1, len(test_batch.non_tensor_batch[k])):
                        assert test_batch.non_tensor_batch[k][0] == test_batch.non_tensor_batch[k][i], f'not all success_rate are the same, 0: {test_batch.non_tensor_batch[k][0]}, {i}: {test_batch.non_tensor_batch[k][i]}'

        self._maybe_log_val_generations(inputs=sample_inputs, outputs=sample_outputs, scores=sample_scores)

        # Flush one rollout dump per validation call
        if val_dump_rows is not None and val_dump_rows:
            self._flush_val_dump_rows(val_dump_dir, val_dump_rows)

        reward_tensor = torch.cat(reward_tensor_lst, dim=0).sum(-1).cpu()  # (batch_size,)
        data_sources = np.concatenate(data_source_lst, axis=0)
        tool_callings = np.concatenate(tool_calling_list, axis=0)
        traj_uids = np.concatenate(traj_uid_list, axis=0)
        success_rate = {k: np.mean(v) for k, v in success_rate_dict.items()}

        # evaluate test_score based on data source
        data_source_reward = {}
        for i in range(reward_tensor.shape[0]):
            data_source = data_sources[i]
            if data_source not in data_source_reward:
                data_source_reward[data_source] = []
            data_source_reward[data_source].append(reward_tensor[i].item())

        # evaluate tool call based on data source
        # the values in tool_callings represent the tool call count for each trajectory; however, since the batch is expanded by step, we only need to take one value for each unique trajectories.
        data_source_tool_calling = {}
        unique_traj_uid, unique_idx = np.unique(traj_uids, return_index=True)
        unique_data_sources = data_sources[unique_idx]
        unique_tool_callings = tool_callings[unique_idx]

        for i in range(unique_tool_callings.shape[0]):
            data_source = unique_data_sources[i]
            if data_source not in data_source_tool_calling:
                data_source_tool_calling[data_source] = []
            data_source_tool_calling[data_source].append(unique_tool_callings[i].item())

        metric_dict = {}
        for data_source, rewards in data_source_reward.items():
            metric_dict[f'{metric_prefix}/{data_source}/test_score'] = np.mean(rewards)

        for data_source, tool_calls in data_source_tool_calling.items():
            metric_dict[f'{metric_prefix}/{data_source}/tool_call_count/mean'] = np.mean(tool_calls)
            # metric_dict[f'{metric_prefix}/{data_source}/tool_call_count/max'] = np.max(tool_calls)
            # metric_dict[f'{metric_prefix}/{data_source}/tool_call_count/min'] = np.min(tool_calls)

        for k, v in success_rate.items():
            metric_dict[f'{metric_prefix}/{k}'] = v

        return metric_dict

    def init_workers(self):
        """Initialize distributed training workers using Ray backend.

        Creates:
        1. Ray resource pools from configuration
        2. Worker groups for each role (actor, critic, etc.)
        """
        self.resource_pool_manager.create_resource_pool()

        self.resource_pool_to_cls = {pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()}

        # create actor and rollout
        if self.hybrid_engine:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRollout)
            actor_rollout_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.ActorRollout],
                config=self.config.actor_rollout_ref,
                role="actor_rollout",
            )
            self.resource_pool_to_cls[resource_pool]["actor_rollout"] = actor_rollout_cls
        else:
            raise NotImplementedError

        # create critic
        if self.use_critic:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.Critic)
            critic_cls = RayClassWithInitArgs(cls=self.role_worker_mapping[Role.Critic], config=self.config.critic)
            self.resource_pool_to_cls[resource_pool]["critic"] = critic_cls

        # create reference policy if needed
        if self.use_reference_policy:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RefPolicy)
            ref_policy_cls = RayClassWithInitArgs(self.role_worker_mapping[Role.RefPolicy], config=self.config.actor_rollout_ref, role="ref")
            self.resource_pool_to_cls[resource_pool]["ref"] = ref_policy_cls

        # create a reward model if reward_fn is None
        if self.use_rm:
            # we create a RM here
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RewardModel)
            rm_cls = RayClassWithInitArgs(self.role_worker_mapping[Role.RewardModel], config=self.config.reward_model)
            self.resource_pool_to_cls[resource_pool]["rm"] = rm_cls

        # initialize WorkerGroup
        # NOTE: if you want to use a different resource pool for each role, which can support different parallel size,
        # you should not use `create_colocated_worker_cls`.
        # Instead, directly pass different resource pool to different worker groups.
        # See https://github.com/volcengine/verl/blob/master/examples/ray/tutorial.ipynb for more information.
        all_wg = {}
        wg_kwargs = {}  # Setting up kwargs for RayWorkerGroup
        if OmegaConf.select(self.config.trainer, "ray_wait_register_center_timeout") is not None:
            wg_kwargs["ray_wait_register_center_timeout"] = self.config.trainer.ray_wait_register_center_timeout

        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = self.ray_worker_group_cls(resource_pool=resource_pool, ray_cls_with_init=worker_dict_cls, device_name=self.device_name, **wg_kwargs)
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)

        if self.use_critic:
            self.critic_wg = all_wg["critic"]
            self.critic_wg.init_model()

        if self.use_reference_policy and not self.ref_in_actor:
            self.ref_policy_wg = all_wg["ref"]
            self.ref_policy_wg.init_model()

        if self.use_rm:
            self.rm_wg = all_wg["rm"]
            self.rm_wg.init_model()

        # we should create rollout at the end so that vllm can have a better estimation of kv cache memory
        self.actor_rollout_wg = all_wg["actor_rollout"]
        self.actor_rollout_wg.init_model()

        # create async rollout manager and request scheduler
        self.async_rollout_mode = False
        if self.config.actor_rollout_ref.rollout.mode == "async":
            self.async_rollout_mode = True
            self.async_rollout_manager = AsyncLLMServerManager(
                config=self.config.actor_rollout_ref,
                worker_group=self.actor_rollout_wg,
            )

    def _save_checkpoint(self):
        # path: given_path + `/global_step_{global_steps}` + `/actor`
        local_global_step_folder = os.path.join(self.config.trainer.default_local_dir, f"global_step_{self.global_steps}")

        print(f"local_global_step_folder: {local_global_step_folder}")
        actor_local_path = os.path.join(local_global_step_folder, "actor")

        actor_remote_path = None if self.config.trainer.default_hdfs_dir is None else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "actor")

        remove_previous_ckpt_in_save = self.config.trainer.get("remove_previous_ckpt_in_save", False)
        if remove_previous_ckpt_in_save:
            print("Warning: remove_previous_ckpt_in_save is deprecated," + " set max_actor_ckpt_to_keep=1 and max_critic_ckpt_to_keep=1 instead")
        max_actor_ckpt_to_keep = self.config.trainer.get("max_actor_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        max_critic_ckpt_to_keep = self.config.trainer.get("max_critic_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1

        self.actor_rollout_wg.save_checkpoint(actor_local_path, actor_remote_path, self.global_steps, max_ckpt_to_keep=max_actor_ckpt_to_keep)

        if self.use_critic:
            critic_local_path = os.path.join(local_global_step_folder, "critic")
            critic_remote_path = None if self.config.trainer.default_hdfs_dir is None else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "critic")
            self.critic_wg.save_checkpoint(critic_local_path, critic_remote_path, self.global_steps, max_ckpt_to_keep=max_critic_ckpt_to_keep)

        # save dataloader
        dataloader_local_path = os.path.join(local_global_step_folder, "data.pt")
        dataloader_state_dict = self.train_dataloader.state_dict()
        torch.save(dataloader_state_dict, dataloader_local_path)

        # latest checkpointed iteration tracker (for atomic usage)
        local_latest_checkpointed_iteration = os.path.join(self.config.trainer.default_local_dir, "latest_checkpointed_iteration.txt")
        with open(local_latest_checkpointed_iteration, "w") as f:
            f.write(str(self.global_steps))

    def _load_checkpoint(self):
        val_ckpt_step = self.config.trainer.get("val_ckpt_step", None)
        use_val_ckpt_step = self.config.trainer.get("val_only", False) and val_ckpt_step is not None

        if self.config.trainer.resume_mode == "disable" and not use_val_ckpt_step:
            return 0

        # load from hdfs
        if self.config.trainer.default_hdfs_dir is not None:
            raise NotImplementedError("load from hdfs is not implemented yet")
        else:
            checkpoint_folder = self.config.trainer.default_local_dir  # TODO: check path
            if not os.path.isabs(checkpoint_folder):
                working_dir = os.getcwd()
                checkpoint_folder = os.path.join(working_dir, checkpoint_folder)
            if use_val_ckpt_step:
                global_step_folder = os.path.join(checkpoint_folder, f"global_step_{int(val_ckpt_step)}")
                assert os.path.isdir(global_step_folder), f"val ckpt step not found: {global_step_folder}"
            else:
                global_step_folder = find_latest_ckpt_path(checkpoint_folder)  # None if no latest

        # find global_step_folder
        if use_val_ckpt_step:
            pass
        elif self.config.trainer.resume_mode == "auto":
            if global_step_folder is None:
                print("Training from scratch")
                return 0
        else:
            if self.config.trainer.resume_mode == "resume_path":
                assert isinstance(self.config.trainer.resume_from_path, str), "resume ckpt must be str type"
                assert "global_step_" in self.config.trainer.resume_from_path, "resume ckpt must specify the global_steps"
                global_step_folder = self.config.trainer.resume_from_path
                if not os.path.isabs(global_step_folder):
                    working_dir = os.getcwd()
                    global_step_folder = os.path.join(working_dir, global_step_folder)
        print(f"Load from checkpoint folder: {global_step_folder}")
        # set global step
        self.global_steps = int(global_step_folder.split("global_step_")[-1])

        print(f"Setting global step to {self.global_steps}")
        print(f"Resuming from {global_step_folder}")

        actor_path = os.path.join(global_step_folder, "actor")
        critic_path = os.path.join(global_step_folder, "critic")
        # load actor
        self.actor_rollout_wg.load_checkpoint(actor_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load)
        # load critic
        if self.use_critic:
            self.critic_wg.load_checkpoint(critic_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load)

        # load dataloader,
        # TODO: from remote not implemented yet
        dataloader_local_path = os.path.join(global_step_folder, "data.pt")
        if os.path.exists(dataloader_local_path):
            dataloader_state_dict = torch.load(dataloader_local_path, weights_only=False)
            self.train_dataloader.load_state_dict(dataloader_state_dict)
        else:
            print(f"Warning: No dataloader state found at {dataloader_local_path}, will start from scratch")

    def _balance_batch(self, batch: DataProto, metrics, logging_prefix="global_seqlen"):
        """Reorder the data on single controller such that each dp rank gets similar total tokens"""
        attention_mask = batch.batch["attention_mask"]
        batch_size = attention_mask.shape[0]
        global_seqlen_lst = batch.batch["attention_mask"].view(batch_size, -1).sum(-1).tolist()  # (train_batch_size,)
        world_size = self.actor_rollout_wg.world_size
        global_partition_lst = get_seqlen_balanced_partitions(global_seqlen_lst, k_partitions=world_size, equal_size=True)
        # reorder based on index. The data will be automatically equally partitioned by dispatch function
        global_idx = torch.tensor([j for partition in global_partition_lst for j in partition])
        batch.reorder(global_idx)
        global_balance_stats = log_seqlen_unbalance(seqlen_list=global_seqlen_lst, partitions=global_partition_lst, prefix=logging_prefix)
        metrics.update(global_balance_stats)

    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC
        to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        from omegaconf import OmegaConf

        from verl.utils.tracking import Tracking

        tracking_project_name = self.config.trainer.project_name
        if self.config.trainer.get("val_only", False) and not tracking_project_name.endswith("_eval"):
            tracking_project_name = f"{tracking_project_name}_eval"

        logger = Tracking(
            project_name=tracking_project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0

        paw_config = self.config.actor_rollout_ref.actor.get("paw", {})
        self._wm_ep_rmax = None
        if paw_config.get("enabled", False) and paw_config.get("reward_adaptive", True):
            self._wm_ep_rmax = _lookup_env_rmax(self.config.env.env_name)
        # load checkpoint before doing anything
        self._load_checkpoint()

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        # add tqdm
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        # we start from step 1
        self.global_steps += 1
        last_val_metrics = None

        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                metrics = {}
                timing_raw = {}
                batch: DataProto = DataProto.from_single_dict(batch_dict)

                # pop those keys for generation
                batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
                non_tensor_batch_keys_to_pop = ["raw_prompt_ids", "data_source"]
                if "multi_modal_data" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("multi_modal_data")
                if "raw_prompt" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("raw_prompt")
                if "tools_kwargs" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("tools_kwargs")
                if "env_kwargs" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("env_kwargs")
                gen_batch = batch.pop(
                    batch_keys=batch_keys_to_pop,
                    non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
                )

                is_last_step = self.global_steps >= self.total_training_steps

                with _timer("step", timing_raw):
                    # generate a batch
                    with _timer("gen", timing_raw):
                        # if not self.async_rollout_mode:
                        #     gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch)
                        # else:
                        #     self.async_rollout_manager.wake_up()
                        #     gen_batch_output = self.async_rollout_manager.generate_sequences(gen_batch)
                        #     self.async_rollout_manager.sleep()

                        ################ agent-environment loop ###############
                        gen_batch_output = self.traj_collector.multi_turn_loop(
                                                                gen_batch=gen_batch,
                                                                actor_rollout_wg=self.actor_rollout_wg,
                                                                envs=self.envs,
                                                                is_train=True,
                                                                )
                    if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                        with _timer("gen_max", timing_raw):
                            gen_baseline_batch = deepcopy(gen_batch)
                            gen_baseline_batch.meta_info["do_sample"] = False
                            gen_baseline_output = self.actor_rollout_wg.generate_sequences(gen_baseline_batch)

                            batch = batch.union(gen_baseline_output)
                            reward_baseline_tensor = self.reward_fn(batch)
                            reward_baseline_tensor = reward_baseline_tensor.sum(dim=-1)

                            batch.pop(batch_keys=list(gen_baseline_output.batch.keys()))

                            batch.batch["reward_baselines"] = reward_baseline_tensor

                            del gen_baseline_batch, gen_baseline_output

                    # batch.non_tensor_batch["uid"] = np.array([str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object)
                    # # repeat to align with repeated responses in rollout
                    # batch = batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                    # batch = batch.union(gen_batch_output)
                    del batch
                    batch = gen_batch_output

                    if self.config.algorithm.adv_estimator == AdvantageEstimator.GiGPO:
                        step_rewards_tensor = core_gigpo.compute_step_discounted_returns(
                            batch=batch,
                            gamma=self.config.algorithm.gamma
                        )
                        batch.batch['step_rewards'] = step_rewards_tensor
                    
                    batch = adjust_batch(self.config, batch)

                    batch.batch["response_mask"] = compute_response_mask(batch)

                    paw_config = self.config.actor_rollout_ref.actor.get("paw", {})
                    paw_enabled = bool(paw_config.get("enabled", False))
                    if paw_enabled:
                        responses = batch.batch["responses"]
                        response_length = responses.size(1)
                        if "wm_loss_mask_resp" not in batch.batch or "wm_obs_mask_resp" not in batch.batch:
                            raise KeyError("PaW rollout is missing prediction masks.")

                        wm_for_loss = batch.batch["wm_loss_mask_resp"]
                        prompt_len = batch.batch["input_ids"].size(1) - response_length
                        prompt_zeros = torch.zeros(
                            wm_for_loss.shape[0],
                            prompt_len,
                            dtype=wm_for_loss.dtype,
                            device=wm_for_loss.device,
                        )
                        world_model_mask = torch.cat([prompt_zeros, wm_for_loss], dim=1)

                        input_ids = batch.batch["input_ids"]
                        attention_mask = batch.batch["attention_mask"]
                        batch_size = input_ids.size(0)
                        prefiltered = float(
                            batch.non_tensor_batch.get(
                                "wm_dedup_filter_filtered", np.zeros(batch_size, dtype=bool)
                            ).astype(bool).sum()
                        )
                        candidate_rows = world_model_mask.sum(dim=1) > 0
                        seen = set()
                        duplicate_rows = []
                        for i in range(batch_size):
                            if not candidate_rows[i].item():
                                continue
                            token_bytes = input_ids[i][attention_mask[i] > 0].cpu().numpy().tobytes()
                            token_hash = hashlib.sha1(token_bytes).digest()
                            if token_hash in seen:
                                duplicate_rows.append(i)
                            else:
                                seen.add(token_hash)
                        if duplicate_rows:
                            world_model_mask[duplicate_rows] = 0.0
                        metrics["paw_filter/dedup_rows"] = prefiltered + len(duplicate_rows)
                        metrics["paw_filter/dedup_ratio"] = (
                            prefiltered + len(duplicate_rows)
                        ) / max(batch_size, 1)

                        if "wm_selector_kept" not in batch.non_tensor_batch:
                            raise KeyError("PaW rollout is missing the selector decision.")
                        kept_np = batch.non_tensor_batch["wm_selector_kept"].astype(bool)
                        eligible_np = batch.non_tensor_batch["wm_selector_eligible"].astype(bool)
                        score_np = batch.non_tensor_batch["wm_selector_score"].astype(np.float32)
                        threshold_np = batch.non_tensor_batch["wm_selector_threshold"].astype(np.float32)
                        kept_mask = torch.tensor(kept_np, dtype=torch.bool, device=world_model_mask.device)
                        world_model_mask[~kept_mask] = 0.0
                        selector_count = int((kept_np & eligible_np).sum())
                        eligible_count = int(eligible_np.sum())
                        metrics["paw_filter/selector_kept"] = selector_count
                        metrics["paw_filter/selector_ratio"] = selector_count / max(eligible_count, 1)
                        finite_scores = np.isfinite(score_np)
                        if finite_scores.any():
                            metrics["paw_filter/selector_threshold"] = float(threshold_np[finite_scores][0])
                            metrics["paw_filter/selector_score_mean"] = float(np.nanmean(score_np))
                        batch.batch["world_model_mask"] = world_model_mask
                    is_ppo_wm = (
                        self.config.algorithm.adv_estimator == AdvantageEstimator.GAE
                        and paw_enabled
                        and "wm_obs_mask_resp" in batch.batch
                    )
                    if is_ppo_wm:
                        batch.batch["response_mask"] = (
                            batch.batch["response_mask"].float()
                            * (1.0 - batch.batch["wm_obs_mask_resp"])
                        )

                    # balance the number of valid tokens on each dp rank.
                    # Note that this breaks the order of data inside the batch.
                    # Please take care when you implement group based adv computation such as GRPO and rloo
                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)

                    # compute global_valid tokens
                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

                    with _timer("reward", timing_raw):
                        # compute reward model score
                        if self.use_rm:
                            reward_tensor = self.rm_wg.compute_rm_score(batch)
                            batch = batch.union(reward_tensor)

                        if self.config.reward_model.launch_reward_fn_async:
                            future_reward = compute_reward_async.remote(batch, self.config, self.tokenizer)
                        else:
                            reward_tensor, reward_extra_infos_dict = compute_reward(batch, self.reward_fn)

                    # recompute old_log_probs
                    with _timer("old_log_prob", timing_raw):
                        # Strip WM-appended tokens from forward via attention_mask=0
                        # so varlen flash-attn skips them. Action-token log_probs are
                        # bit-exact equivalent to the full-forward path; see
                        # _strip_wm_for_logprob() docstring for details.
                        saved_attn_for_oldlp = _strip_wm_for_logprob(batch)
                        old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                        _restore_attention(batch, saved_attn_for_oldlp)
                        entropys = old_log_prob.batch["entropys"]
                        response_masks = batch.batch["response_mask"]
                        loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode

                        # When WM loss is on, exclude obs tokens from entropy metric (action only).
                        # NOTE: actor/wm_obs_entropy was removed because WM-token entropies are no
                        # longer computed in this forward (their attention_mask was zeroed above).
                        # If you need that metric, re-enable it in update_policy's full forward.
                        if paw_enabled and "wm_obs_mask_resp" in batch.batch:
                            # action entropy: exclude entire appended WM turn (ask + answer) so
                            # that template/ask tokens don't dilute the action-side entropy signal
                            action_masks = response_masks.float() * (1.0 - batch.batch["wm_obs_mask_resp"])
                            entropy_loss = agg_loss(loss_mat=entropys, loss_mask=action_masks, loss_agg_mode=loss_agg_mode)
                            old_log_prob_metrics = {
                                "actor/entropy_loss": entropy_loss.detach().item(),
                            }
                        else:
                            entropy_loss = agg_loss(loss_mat=entropys, loss_mask=response_masks, loss_agg_mode=loss_agg_mode)
                            old_log_prob_metrics = {"actor/entropy_loss": entropy_loss.detach().item()}

                        metrics.update(old_log_prob_metrics)
                        old_log_prob.batch.pop("entropys")
                        batch = batch.union(old_log_prob)

                        if "rollout_log_probs" in batch.batch.keys():
                            # TODO: we may want to add diff of probs too.
                            rollout_old_log_probs = batch.batch["rollout_log_probs"]
                            actor_old_log_probs = batch.batch["old_log_probs"]
                            attention_mask = batch.batch["attention_mask"]
                            responses = batch.batch["responses"]
                            response_length = responses.size(1)
                            response_mask = attention_mask[:, -response_length:]
                            # Exclude WM-appended tokens from this metric: actor old_log_probs
                            # are 0 there (varlen dropped them) while rollout_log_probs has the
                            # default -1.0 fill, which would manufacture a fake huge diff.
                            if "wm_obs_mask_resp" in batch.batch:
                                response_mask = response_mask.float() * (1.0 - batch.batch["wm_obs_mask_resp"])

                            rollout_probs = torch.exp(rollout_old_log_probs)
                            actor_probs = torch.exp(actor_old_log_probs)
                            rollout_probs_diff = torch.abs(rollout_probs - actor_probs)
                            rollout_probs_diff = torch.masked_select(rollout_probs_diff, response_mask.bool())
                            rollout_probs_diff_max = torch.max(rollout_probs_diff)
                            rollout_probs_diff_mean = torch.mean(rollout_probs_diff)
                            rollout_probs_diff_std = torch.std(rollout_probs_diff)
                            metrics.update(
                                {
                                    "training/rollout_probs_diff_max": rollout_probs_diff_max.detach().item(),
                                    "training/rollout_probs_diff_mean": rollout_probs_diff_mean.detach().item(),
                                    "training/rollout_probs_diff_std": rollout_probs_diff_std.detach().item(),
                                }
                            )

                    if self.use_reference_policy:
                        # compute reference log_prob
                        with _timer("ref", timing_raw):
                            saved_attn_for_ref = _strip_wm_for_logprob(batch)
                            if not self.ref_in_actor:
                                ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                            else:
                                ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob(batch)
                            _restore_attention(batch, saved_attn_for_ref)
                            batch = batch.union(ref_log_prob)

                    # compute values
                    if self.use_critic:
                        with _timer("values", timing_raw):
                            values = self.critic_wg.compute_values(batch)
                            batch = batch.union(values)

                    with _timer("adv", timing_raw):
                        # we combine with rule-based rm
                        reward_extra_infos_dict: dict[str, list]
                        if self.config.reward_model.launch_reward_fn_async:
                            reward_tensor, reward_extra_infos_dict = ray.get(future_reward)
                        if is_ppo_wm:
                            reward_tensor = move_scores_to_response_mask_end(
                                reward_tensor,
                                batch.batch["response_mask"],
                            )
                        batch.batch["token_level_scores"] = reward_tensor

                        print(f"{list(reward_extra_infos_dict.keys())=}")
                        if reward_extra_infos_dict:
                            batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})

                        # compute rewards. apply_invalid_action_penalty if available
                        if self.config.actor_rollout_ref.actor.get('use_invalid_action_penalty', True):
                            batch, invalid_metrics = apply_invalid_action_penalty(batch,
                                                                                  invalid_action_penalty_coef=self.config.actor_rollout_ref.actor.invalid_action_penalty_coef,
                                                                                  )
                            metrics.update(invalid_metrics)

                        # compute rewards. apply_kl_penalty if available
                        if self.config.algorithm.use_kl_in_reward:
                            batch, kl_metrics = apply_kl_penalty(batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty)
                            metrics.update(kl_metrics)
                        else:
                            batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                        # compute advantages, executed on the driver process

                        norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)  # GRPO adv normalization factor

                        batch = compute_advantage(
                            batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=self.config.actor_rollout_ref.rollout.n,
                            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                            multi_turn=self.config.actor_rollout_ref.rollout.multi_turn.enable,
                            use_pf_ppo=self.config.algorithm.use_pf_ppo,
                            pf_ppo_reweight_method=self.config.algorithm.pf_ppo.reweight_method,
                            pf_ppo_weight_pow=self.config.algorithm.pf_ppo.weight_pow,
                            paw_reward_adaptive=paw_enabled and paw_config.get("reward_adaptive", True),
                            step_advantage_w=self.config.algorithm.gigpo.step_advantage_w,
                            gigpo_mode=self.config.algorithm.gigpo.mode,
                            gigpo_enable_similarity= self.config.algorithm.gigpo.enable_similarity,
                            gigpo_similarity_thresh=self.config.algorithm.gigpo.similarity_thresh,
                        )

                    # update critic
                    if self.use_critic:
                        with _timer("update_critic", timing_raw):
                            critic_output = self.critic_wg.update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        metrics.update(critic_output_metrics)

                    # implement critic warmup
                    if self.config.trainer.critic_warmup <= self.global_steps:
                        # update actor
                        with _timer("update_actor", timing_raw):
                            batch.meta_info["multi_turn"] = self.config.actor_rollout_ref.rollout.multi_turn.enable
                            if self._wm_ep_rmax is not None:
                                batch.meta_info["wm_ep_rmax"] = float(self._wm_ep_rmax)

                            zero_wm_coef_rows = None
                            if self._wm_ep_rmax is not None and "wm_ep_group_mean" in batch.batch:
                                group_mean = batch.batch["wm_ep_group_mean"]
                                zero_wm_coef_rows = group_mean >= (float(self._wm_ep_rmax) - 1e-6)

                            saved_attn_for_actor = None
                            if zero_wm_coef_rows is not None and zero_wm_coef_rows.any():
                                zero_wm_coef_rows = zero_wm_coef_rows.to(
                                    device=batch.batch["attention_mask"].device,
                                    dtype=torch.bool,
                                )
                                if "world_model_mask" in batch.batch:
                                    batch.batch["world_model_mask"][zero_wm_coef_rows] = 0.0
                                saved_attn_for_actor = _strip_wm_for_logprob(
                                    batch, strip_rows=zero_wm_coef_rows
                                )
                                metrics["paw_filter/reward_zero_rows"] = int(zero_wm_coef_rows.sum().item())
                            try:
                                actor_output = self.actor_rollout_wg.update_actor(batch)
                            finally:
                                _restore_attention(batch, saved_attn_for_actor)
                        actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                        metrics.update(actor_output_metrics)

                    # Log rollout generations if enabled
                    rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                    if rollout_data_dir:
                        with _timer("dump_rollout_generations", timing_raw):
                            print(batch.batch.keys())
                            inputs = self.tokenizer.batch_decode(batch.batch["prompts"], skip_special_tokens=True)
                            outputs = self.tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=True)
                            scores = batch.batch["token_level_scores"].sum(-1).cpu().tolist()
                            self._dump_generations(
                                inputs=inputs,
                                outputs=outputs,
                                scores=scores,
                                reward_extra_infos_dict=reward_extra_infos_dict,
                                dump_path=rollout_data_dir,
                            )

                    # validate
                    if self.val_reward_fn is not None and self.config.trainer.test_freq > 0 and (is_last_step or self.global_steps % self.config.trainer.test_freq == 0):
                        with _timer("testing", timing_raw):
                            val_metrics: dict = self._validate()
                            if is_last_step:
                                last_val_metrics = val_metrics
                        metrics.update(val_metrics)

                    if self.config.trainer.save_freq > 0 and (is_last_step or self.global_steps % self.config.trainer.save_freq == 0):
                        with _timer("save_checkpoint", timing_raw):
                            self._save_checkpoint()

                # training metrics
                metrics.update(
                    {
                        "training/global_step": self.global_steps,
                        "training/epoch": epoch,
                    }
                )
                # collect metrics
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                # TODO: implement actual tflpo and theoretical tflpo
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))

                # TODO: make a canonical logger that supports various backend
                logger.log(data=metrics, step=self.global_steps)

                progress_bar.update(1)
                self.global_steps += 1
                if is_last_step:
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return
