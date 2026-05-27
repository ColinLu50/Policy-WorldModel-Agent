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
Single Process Actor
"""

import itertools
import logging
import os
from typing import Tuple

import torch
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

import verl.utils.torch_functional as verl_F
from verl import DataProto
from verl.trainer.ppo.core_algos import agg_loss, compute_policy_loss, compute_policy_loss_gspo, kl_penalty
from verl.utils.debug import GPUMemoryLogger
from verl.utils.device import get_device_name, get_torch_device, is_cuda_available, is_npu_available
from verl.utils.fsdp_utils import FSDPModule, fsdp2_clip_grad_norm_
from verl.utils.py_functional import append_to_dict
from verl.utils.seqlen_balancing import get_reverse_idx, rearrange_micro_batches
from verl.utils.torch_functional import logprobs_from_logits
from verl.utils.ulysses import gather_outpus_and_unpad, ulysses_pad, ulysses_pad_and_slice_inputs
from verl.workers.actor import BasePPOActor

if is_cuda_available:
    from flash_attn.bert_padding import index_first_axis, pad_input, rearrange, unpad_input
elif is_npu_available:
    from transformers.integrations.npu_flash_attention import index_first_axis, pad_input, rearrange, unpad_input


__all__ = ["DataParallelPPOActor"]

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class DataParallelPPOActor(BasePPOActor):
    def __init__(self, config, actor_module: nn.Module, actor_optimizer: torch.optim.Optimizer = None):
        """When optimizer is None, it is Reference Policy"""
        super().__init__(config)
        self.actor_module = actor_module
        self.actor_optimizer = actor_optimizer

        self.use_remove_padding = self.config.get("use_remove_padding", False)
        print(f"Actor use_remove_padding={self.use_remove_padding}")
        self.use_fused_kernels = self.config.get("use_fused_kernels", False)
        print(f"Actor use_fused_kernels={self.use_fused_kernels}")

        self.ulysses_sequence_parallel_size = self.config.ulysses_sequence_parallel_size
        self.use_ulysses_sp = self.ulysses_sequence_parallel_size > 1

        self.compute_entropy_from_logits = (
            torch.compile(verl_F.entropy_from_logits, dynamic=True)
            if self.config.get("use_torch_compile", True)  #  use torch compile by default
            else verl_F.entropy_from_logits
        )
        self.device_name = get_device_name()

    def _forward_micro_batch(self, micro_batch, temperature, calculate_entropy=False, return_full_log_probs=False) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            entropy: # (bs, response_len)
            log_probs: # (bs, response_len)
            full_log_probs (optional): # (bs, seqlen) if return_full_log_probs=True
        """
        response_length = micro_batch["responses"].size(-1)
        multi_modal_inputs = {}
        if "multi_modal_inputs" in micro_batch:
            for key in micro_batch["multi_modal_inputs"][0].keys():
                multi_modal_inputs[key] = torch.cat([inputs[key] for inputs in micro_batch["multi_modal_inputs"]], dim=0)

        with torch.autocast(device_type=self.device_name, dtype=torch.bfloat16):
            input_ids = micro_batch["input_ids"]
            batch_size, seqlen = input_ids.shape
            attention_mask = micro_batch["attention_mask"]
            position_ids = micro_batch["position_ids"]
            entropy = None
            full_log_probs_out = None
            if position_ids.dim() == 3:  # qwen2vl mrope
                position_ids = position_ids.transpose(0, 1)  # (bsz, 4, seqlen) -> (4, bsz, seqlen)

            if self.use_remove_padding:
                input_ids_rmpad, indices, *_ = unpad_input(input_ids.unsqueeze(-1), attention_mask)  # input_ids_rmpad (total_nnz, ...)
                input_ids_rmpad = input_ids_rmpad.transpose(0, 1)  # (1, total_nnz)

                # unpad the position_ids to align the rotary
                if position_ids.dim() == 3:
                    position_ids_rmpad = index_first_axis(rearrange(position_ids, "c b s ... -> (b s) c ..."), indices).transpose(0, 1).unsqueeze(1)  # (4, bsz, seqlen) -> (4, 1, bsz * seqlen)
                else:
                    position_ids_rmpad = index_first_axis(rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices).transpose(0, 1)

                # for compute the log_prob
                input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=1)  # (1, total_nnz)

                # pad and slice the inputs if sp > 1
                if self.use_ulysses_sp:
                    is_vlm_model = "multi_modal_inputs" in micro_batch
                    if is_vlm_model:
                        # vlm model's inputs will be sliced after embedding
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    else:
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    input_ids_rmpad_rolled, _, _ = ulysses_pad_and_slice_inputs(
                        input_ids_rmpad_rolled,
                        position_ids_rmpad=None,
                        sp_size=self.ulysses_sequence_parallel_size,
                    )

                input_ids_rmpad_rolled = input_ids_rmpad_rolled.squeeze(0)  # ((total_nnz / sp) + pad)

                # only pass input_ids and position_ids to enable flash_attn_varlen
                extra_args = {}
                if self.use_fused_kernels:
                    extra_args["temperature"] = temperature
                    extra_args["return_dict"] = True

                output = self.actor_module(
                    input_ids=input_ids_rmpad,
                    attention_mask=None,
                    position_ids=position_ids_rmpad,
                    **multi_modal_inputs,
                    use_cache=False,
                    **extra_args,
                )  # prevent model thinks we are generating

                if self.use_fused_kernels:
                    log_probs = output.log_probs.squeeze(0)  # (total_nnz,)
                    entropy_rmpad = output.entropy.squeeze(0)  # (total_nnz,)
                else:
                    logits_rmpad = output.logits.squeeze(0)  # (total_nnz, vocab_size)
                    logits_rmpad.div_(temperature)

                    # if use_sp: ((total_nnz / sp) + pad) ; if not use_sp: (batch, seqlen)
                    inplace_backward = True
                    if calculate_entropy or return_full_log_probs:
                        inplace_backward = False
                    log_probs = logprobs_from_logits(
                        logits=logits_rmpad,
                        labels=input_ids_rmpad_rolled,
                        inplace_backward=inplace_backward,
                    )

                    # compute entropy
                    if calculate_entropy:
                        entropy_rmpad = self.compute_entropy_from_logits(logits_rmpad)  # ((total_nnz / sp) + pad)

                # gather log_prob if sp > 1
                if self.use_ulysses_sp:
                    # gather and unpad for the ulysses sp
                    log_probs = gather_outpus_and_unpad(
                        log_probs,
                        gather_dim=0,
                        unpad_dim=0,
                        padding_size=pad_size,
                    )
                    if calculate_entropy:
                        entropy_rmpad = gather_outpus_and_unpad(
                            entropy_rmpad,
                            gather_dim=0,
                            unpad_dim=0,
                            padding_size=pad_size,
                        )
                # pad back to (bsz, seqlen)
                if calculate_entropy:
                    full_entropy = pad_input(
                        hidden_states=entropy_rmpad.unsqueeze(-1),
                        indices=indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )
                full_log_probs = pad_input(
                    hidden_states=log_probs.unsqueeze(-1),
                    indices=indices,
                    batch=batch_size,
                    seqlen=seqlen,
                )
                # only return response part:
                if calculate_entropy:
                    entropy = full_entropy.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)
                if return_full_log_probs:
                    full_log_probs_out = full_log_probs.squeeze(-1)  # (bsz, seqlen)
                log_probs = full_log_probs.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)

            else:  # not using rmpad and no ulysses sp
                extra_args = {}
                if self.use_fused_kernels:
                    extra_args["temperature"] = temperature
                output = self.actor_module(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    **multi_modal_inputs,
                    use_cache=False,
                    **extra_args,
                )  # prevent model thinks we are generating

                if self.use_fused_kernels:
                    log_probs = output.log_probs[:, -response_length - 1 : -1]
                    entropy = output.entropy[:, -response_length - 1 : -1]  # (bsz, response_length)
                    if return_full_log_probs:
                        full_log_probs_out = output.log_probs  # (bsz, seqlen)

                else:
                    logits = output.logits
                    logits.div_(temperature)
                    if return_full_log_probs:
                        # Compute full sequence log_probs before slicing
                        input_ids_rolled = torch.roll(input_ids, shifts=-1, dims=1)
                        full_log_probs_out = logprobs_from_logits(logits, input_ids_rolled)  # (bsz, seqlen)
                    logits = logits[:, -response_length - 1 : -1, :]  # (bsz, response_length, vocab_size)
                    log_probs = logprobs_from_logits(logits, micro_batch["responses"])
                    if calculate_entropy:
                        entropy = verl_F.entropy_from_logits(logits)  # (bsz, response_length)

            if return_full_log_probs:
                return entropy, log_probs, full_log_probs_out
            else:
                return entropy, log_probs

    def _optimizer_step(self):
        assert self.config.grad_clip is not None

        if isinstance(self.actor_module, FSDP):
            grad_norm = self.actor_module.clip_grad_norm_(max_norm=self.config.grad_clip)
        elif isinstance(self.actor_module, FSDPModule):
            grad_norm = fsdp2_clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)

        # if grad_norm is not finite, skip the update
        if not torch.isfinite(grad_norm):
            print(f"WARN: rank {torch.distributed.get_rank()} grad_norm is not finite: {grad_norm}")
            self.actor_optimizer.zero_grad()
        else:
            self.actor_optimizer.step()
        return grad_norm

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def compute_log_prob(self, data: DataProto, calculate_entropy=False) -> torch.Tensor:
        """Compute the log probability of the responses given input_ids, attention_mask and position_ids

        Args:
            data (DataProto): a DataProto containing keys

                ``input_ids``: tensor of shape [batch_size, sequence_length]. torch.int64. Note that input_ids is the
                concatenation of prompt and response. Note that ``sequence_length = prompt_length + response_length``.

                ``attention_mask``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``position_ids``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``responses``:  tensor of shape [batch_size, response_length]. torch.int64.

        Returns:
            torch.Tensor: the log_prob tensor
        """
        # set to eval
        self.actor_module.eval()

        micro_batch_size = data.meta_info["micro_batch_size"]
        temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid silent error
        use_dynamic_bsz = data.meta_info["use_dynamic_bsz"]

        select_keys = ["responses", "input_ids", "attention_mask", "position_ids"]
        batch = data.select(batch_keys=select_keys).batch
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()

        if has_multi_modal_inputs:
            num_micro_batches = data.batch.batch_size[0] // micro_batch_size
            non_tensor_select_keys = ["multi_modal_inputs"]
            micro_batches = data.select(select_keys, non_tensor_select_keys).chunk(num_micro_batches)
        elif use_dynamic_bsz:
            # split using dynamic bsz
            max_token_len = data.meta_info["max_token_len"] * self.ulysses_sequence_parallel_size
            micro_batches, indices = rearrange_micro_batches(batch=batch, max_token_len=max_token_len)
        else:
            micro_batches = batch.split(micro_batch_size)

        log_probs_lst = []
        entropy_lst = []
        for micro_batch in micro_batches:
            if isinstance(micro_batch, DataProto):
                micro_batch = {**micro_batch.batch, **micro_batch.non_tensor_batch}
            with torch.no_grad():
                entropy, log_probs = self._forward_micro_batch(micro_batch, temperature=temperature, calculate_entropy=calculate_entropy)
            log_probs_lst.append(log_probs)
            if calculate_entropy:
                entropy_lst.append(entropy)

        log_probs = torch.concat(log_probs_lst, dim=0)
        entropys = None
        if calculate_entropy:
            entropys = torch.concat(entropy_lst, dim=0)
        if use_dynamic_bsz:
            indices = list(itertools.chain.from_iterable(indices))
            assert len(indices) == log_probs.size(0), f"{len(indices)} vs. {log_probs.size()}"
            revert_indices = torch.tensor(get_reverse_idx(indices), dtype=torch.long)
            log_probs = log_probs[revert_indices]

        return log_probs, entropys

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def update_policy(self, data: DataProto):
        # make sure we are in training mode
        self.actor_module.train()

        temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid silent error
        multi_turn = data.meta_info.get("multi_turn", False)
        # V16: step-based schedule inputs (injected by ray_trainer). When absent
        # (e.g., unit tests, older ray_trainer), decay is disabled and behaves like V14.
        global_step = data.meta_info.get("global_step", 0)
        total_training_steps = data.meta_info.get("total_training_steps", 0)
        # Dynamic WM coef scaling by advantage magnitude (batch-level mean(|adv|)).
        # Computed in ray_trainer after compute_advantage; 0.0 when unavailable.
        adv_abs_mean = float(data.meta_info.get("adv_abs_mean", 0.0))
        # WM coef group_scale: per-env R_max injected by ray_trainer.
        # Default 0.0 when feature is disabled (dp_actor falls back to
        # batch-level adv_scale or vanilla coef).
        wm_ep_rmax = float(data.meta_info.get("wm_ep_rmax", 0.0))
        # wm_use_norm: mirrors the algorithm's own normalization choice.
        #   True  → algorithm divides advantages by std (GRPO norm_adv_by_std=True,
        #           GiGPO mode=mean_std_norm) → WM coef also normalizes to [0,1]
        #           via /R_max so it stays scale-free.
        #   False → algorithm keeps raw scale → WM coef keeps raw (R_max - mean).
        wm_use_norm = bool(data.meta_info.get("wm_use_norm", False))

        select_keys = ["responses", "input_ids", "attention_mask", "position_ids", "old_log_probs", "advantages"]
        if multi_turn:
            select_keys.append("loss_mask")
        if self.config.use_kl_loss:
            select_keys.append("ref_log_prob")
        # 添加world model mask
        if self.config.get('use_world_model_loss', False):
            select_keys.append("world_model_mask")
            select_keys.append("wm_obs_mask_resp")
            # Per-row ep group mean for WM coef group_scale (no step term).
            if self.config.get("world_model_coef_group_scale", False):
                if "wm_ep_group_mean" in data.batch.keys():
                    select_keys.append("wm_ep_group_mean")
            # Per-row precomputed coef for WM coef adaptive_scale.
            if self.config.get("world_model_coef_adaptive_scale", False):
                if "wm_adaptive_coef" in data.batch.keys():
                    select_keys.append("wm_adaptive_coef")
        batch = data.select(batch_keys=select_keys).batch
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()

        # Split to make minibatch iterator for updating the actor
        # See PPO paper for details. https://arxiv.org/abs/1707.06347
        if has_multi_modal_inputs:
            num_mini_batches = data.batch.batch_size[0] // self.config.ppo_mini_batch_size
            non_tensor_select_keys = ["multi_modal_inputs"]
            dataloader = data.select(select_keys, non_tensor_select_keys).chunk(num_mini_batches)
        else:
            dataloader = batch.split(self.config.ppo_mini_batch_size)

        metrics = {}
        for epoch in range(self.config.ppo_epochs):
            for batch_idx, data in enumerate(dataloader):
                # split batch into micro_batches
                mini_batch = data
                if has_multi_modal_inputs:
                    self.gradient_accumulation = self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    num_micro_batches = mini_batch.batch.batch_size[0] // self.config.ppo_micro_batch_size_per_gpu
                    micro_batches = data.select(select_keys, non_tensor_select_keys).chunk(num_micro_batches)
                elif self.config.use_dynamic_bsz:
                    max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                    micro_batches, _ = rearrange_micro_batches(batch=mini_batch, max_token_len=max_token_len)
                else:
                    self.gradient_accumulation = self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    # split batch into micro_batches
                    micro_batches = mini_batch.split(self.config.ppo_micro_batch_size_per_gpu)

                self.actor_optimizer.zero_grad()

                # --- Debug grad config ---
                # Single flag controlling parameter-level g_p / g_wm decomposition.
                # Active only when use_world_model_loss is on and on every
                # debug_grad_interval-th outer global step (default interval=2).
                use_world_model_loss_cfg = self.config.get('use_world_model_loss', False)
                debug_grad_flag = bool(self.config.get('debug_grad', False))
                debug_grad_interval = int(self.config.get('debug_grad_interval', 2))
                if debug_grad_interval < 1:
                    debug_grad_interval = 1
                debug_grad = (
                    debug_grad_flag
                    and use_world_model_loss_cfg
                    and (global_step % debug_grad_interval == 0)
                )
                if debug_grad:
                    # Loop A computes g_p from pg_loss only. For the decomposition
                    # g_wm = (g_total - g_p) / coef to be exact, total_loss in Loop B
                    # must equal pg_loss + coef * wm_loss with no entropy bonus or KL term.
                    assert self.config.entropy_coeff == 0 and not self.config.use_kl_loss, (
                        "debug_grad requires entropy_coeff == 0 and use_kl_loss == False "
                        "(otherwise g_p != grad of pg_loss and the cosine metric is meaningless). "
                        f"Got entropy_coeff={self.config.entropy_coeff}, use_kl_loss={self.config.use_kl_loss}."
                    )

                # --- Debug grad: extra loop to compute g_p (heavy) ---
                if debug_grad:
                    from verl.utils.debug_grad import compute_param_grad_stats
                    trainable_params = [p for p in self.actor_module.parameters() if p.requires_grad]

                    # Loop A: pg_loss only → accumulate g_p across micro_batches
                    for data in micro_batches:
                        if isinstance(data, DataProto):
                            data = {**data.batch.to(get_torch_device().current_device()), **data.non_tensor_batch}
                        else:
                            data = data.to(get_torch_device().current_device())
                        responses = data["responses"]
                        response_length = responses.size(1)
                        attention_mask = data["attention_mask"]
                        if multi_turn:
                            response_mask = data["loss_mask"][:, -response_length:]
                        else:
                            response_mask = attention_mask[:, -response_length:]
                        if self.config.get('use_world_model_loss', False) and "wm_obs_mask_resp" in data:
                            response_mask = response_mask.float() * (1.0 - data["wm_obs_mask_resp"])
                        old_log_prob = data["old_log_probs"]
                        advantages = data["advantages"]
                        clip_ratio = self.config.clip_ratio
                        clip_ratio_low = self.config.clip_ratio_low if self.config.clip_ratio_low is not None else clip_ratio
                        clip_ratio_high = self.config.clip_ratio_high if self.config.clip_ratio_high is not None else clip_ratio
                        clip_ratio_c = self.config.get("clip_ratio_c", 3.0)
                        loss_agg_mode = self.config.loss_agg_mode
                        if self.config.use_dynamic_bsz:
                            scale = len(data) / self.config.ppo_mini_batch_size
                        else:
                            scale = 1.0 / self.gradient_accumulation
                        loss_mode = self.config.policy_loss.get("loss_mode", "vanilla")
                        if loss_mode == "vanilla":
                            policy_loss_fn = compute_policy_loss
                        elif loss_mode == "gspo":
                            policy_loss_fn = compute_policy_loss_gspo
                        else:
                            raise ValueError(f"Unsupported loss_mode: {loss_mode}")

                        _, log_prob_dbg = self._forward_micro_batch(micro_batch=data, temperature=temperature, calculate_entropy=False)
                        pg_loss_dbg, _, _, _ = policy_loss_fn(old_log_prob=old_log_prob, log_prob=log_prob_dbg, advantages=advantages, response_mask=response_mask, cliprange=clip_ratio, cliprange_low=clip_ratio_low, cliprange_high=clip_ratio_high, clip_ratio_c=clip_ratio_c, loss_agg_mode=loss_agg_mode)
                        (pg_loss_dbg * scale).backward()

                    # g_p accumulated across all micro_batches
                    g_p_list = [p.grad.clone() for p in trainable_params]
                    self.actor_optimizer.zero_grad()

                # --- Normal training loop (completely untouched) ---
                for data in micro_batches:
                    # Support all hardwares
                    if isinstance(data, DataProto):
                        data = {**data.batch.to(get_torch_device().current_device()), **data.non_tensor_batch}
                    else:
                        data = data.to(get_torch_device().current_device())  # actor device is cpu when using offload
                    responses = data["responses"]
                    response_length = responses.size(1)
                    attention_mask = data["attention_mask"]
                    if multi_turn:
                        response_mask = data["loss_mask"][:, -response_length:]
                    else:
                        response_mask = attention_mask[:, -response_length:]

                    # V6: exclude obs tokens from policy loss (response part only)
                    if self.config.get('use_world_model_loss', False) and "wm_obs_mask_resp" in data:
                        response_mask = response_mask.float() * (1.0 - data["wm_obs_mask_resp"])

                    old_log_prob = data["old_log_probs"]
                    advantages = data["advantages"]

                    clip_ratio = self.config.clip_ratio
                    clip_ratio_low = self.config.clip_ratio_low if self.config.clip_ratio_low is not None else clip_ratio
                    clip_ratio_high = self.config.clip_ratio_high if self.config.clip_ratio_high is not None else clip_ratio
                    clip_ratio_c = self.config.get("clip_ratio_c", 3.0)
                    entropy_coeff = self.config.entropy_coeff
                    loss_agg_mode = self.config.loss_agg_mode

                    # all return: (bsz, response_length)
                    calculate_entropy = False
                    if entropy_coeff != 0:
                        calculate_entropy = True

                    use_world_model_loss = self.config.get('use_world_model_loss', False)

                    if use_world_model_loss:
                        entropy, log_prob, full_log_probs = self._forward_micro_batch(
                            micro_batch=data,
                            temperature=temperature,
                            calculate_entropy=calculate_entropy,
                            return_full_log_probs=True,
                        )
                    else:
                        entropy, log_prob = self._forward_micro_batch(
                            micro_batch=data,
                            temperature=temperature,
                            calculate_entropy=calculate_entropy,
                        )
                    
                    loss_mode = self.config.policy_loss.get("loss_mode", "vanilla")
                    if loss_mode == "vanilla":
                        policy_loss_fn = compute_policy_loss
                    elif loss_mode == "gspo":
                        policy_loss_fn = compute_policy_loss_gspo
                    else:
                        raise ValueError(f"Unsupported loss_mode: {loss_mode}")

                    pg_loss, pg_clipfrac, ppo_kl, pg_clipfrac_lower = policy_loss_fn(
                        old_log_prob=old_log_prob,
                        log_prob=log_prob,
                        advantages=advantages,
                        response_mask=response_mask,
                        cliprange=clip_ratio,
                        cliprange_low=clip_ratio_low,
                        cliprange_high=clip_ratio_high,
                        clip_ratio_c=clip_ratio_c,
                        loss_agg_mode=loss_agg_mode,
                    )

                    if entropy_coeff != 0:
                        entropy_loss = agg_loss(loss_mat=entropy, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)

                        # compute policy loss
                        policy_loss = pg_loss - entropy_loss * entropy_coeff
                        metrics["actor/entropy_bonus"] = (entropy_loss * entropy_coeff).detach().item()
                    else:
                        policy_loss = pg_loss

                    if self.config.use_kl_loss:
                        ref_log_prob = data["ref_log_prob"]
                        # compute kl loss
                        kld = kl_penalty(logprob=log_prob, ref_logprob=ref_log_prob, kl_penalty=self.config.kl_loss_type)
                        kl_loss = agg_loss(loss_mat=kld, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)

                        policy_loss = policy_loss + kl_loss * self.config.kl_loss_coef
                        metrics["actor/kl_loss"] = kl_loss.detach().item()
                        metrics["actor/kl_coef"] = self.config.kl_loss_coef
                        metrics["actor/kl_penalty_scaled"] = (kl_loss * self.config.kl_loss_coef).detach().item()

                    # Add world model loss (CE on obs tokens in prompt)
                    if use_world_model_loss:
                        world_model_mask = data["world_model_mask"]  # (bs, full_seq_len)
                        from verl.trainer.ppo.core_algos import compute_world_model_loss
                        margin_prob = self.config.get('world_model_margin_prob', 0.0)
                        keep_ratio = self.config.get('world_model_keep_ratio', 0.0)
                        wm_loss_type = self.config.get('world_model_loss_type', 'ce')
                        wm_margin_mean_fix = self.config.get('world_model_margin_mean_fix', True)

                        # ----- Per-sample coef by group reward gap (ep only) -----
                        # wm_use_norm=True  : coef_i = base * (R_max - ep_mean_i) / R_max
                        # wm_use_norm=False : coef_i = base * (R_max - ep_mean_i)
                        # clamp(min=0). Bad groups (low ep_mean) → large coef;
                        # good groups → small coef. Works identically for GRPO
                        # and GiGPO — step term intentionally dropped.
                        use_group_scale = bool(self.config.get("world_model_coef_group_scale", False))
                        use_adv_scale   = bool(self.config.get("world_model_coef_adv_scale",   False))
                        use_adaptive_scale = bool(self.config.get("world_model_coef_adaptive_scale", False))
                        # Scale priority only. Entropy/dedup filters are mask
                        # filters and run independently from coefficient scaling.
                        if use_adaptive_scale:
                            # adaptive_scale takes highest priority among scale modes.
                            if (use_group_scale or use_adv_scale) and not getattr(self, "_wm_adaptive_warned", False):
                                import logging
                                logging.getLogger(__name__).warning(
                                    "world_model_coef_adaptive_scale enabled; "
                                    "group_scale and adv_scale disabled (mutually exclusive scale modes)."
                                )
                                self._wm_adaptive_warned = True
                            use_group_scale = False
                            use_adv_scale = False
                        elif use_group_scale and use_adv_scale:
                            # Mutually exclusive: group_scale takes priority and
                            # silences the batch-level adv_scale (warning once).
                            if not getattr(self, "_wm_scale_warned", False):
                                import logging
                                logging.getLogger(__name__).warning(
                                    "world_model_coef_group_scale and "
                                    "world_model_coef_adv_scale both enabled; "
                                    "group_scale takes priority, adv_scale disabled."
                                )
                                self._wm_scale_warned = True
                            use_adv_scale = False

                        wm_metrics = {}
                        per_row_coef = None
                        if use_adaptive_scale:
                            # Adaptive scale: per_row_coef precomputed in ray_trainer.
                            assert "wm_adaptive_coef" in data, (
                                "world_model_coef_adaptive_scale is enabled but "
                                "'wm_adaptive_coef' not found in batch. Ensure "
                                "ray_trainer has _wm_ep_rmax initialized (check "
                                "env registered in ENV_MAX_REWARDS)."
                            )
                            per_row_coef = data["wm_adaptive_coef"].to(full_log_probs.device).float()
                        elif use_group_scale:
                            assert wm_ep_rmax > 0, (
                                "wm_ep_rmax not injected; ray_trainer must set "
                                "self._wm_ep_rmax when group_scale is enabled."
                            )
                            ep_mean = data["wm_ep_group_mean"].to(full_log_probs.device).float()  # (bs,)
                            # With norm: gap = (R_max - mean) / R_max ∈ [0,1]
                            # Without:   gap = (R_max - mean)          raw scale
                            if wm_use_norm:
                                gap_ep = (wm_ep_rmax - ep_mean) / wm_ep_rmax
                            else:
                                gap_ep = (wm_ep_rmax - ep_mean)
                            per_row_coef = gap_ep.clamp(min=0.0)
                            wm_metrics["actor/wm_coef_group_mean"] = per_row_coef.mean().item()
                            wm_metrics["actor/wm_coef_group_min"]  = per_row_coef.min().item()
                            wm_metrics["actor/wm_coef_group_max"]  = per_row_coef.max().item()
                            wm_metrics["actor/wm_coef_group_use_norm"] = float(wm_use_norm)

                        world_model_loss = compute_world_model_loss(
                            full_log_prob=full_log_probs,
                            world_model_mask=world_model_mask,
                            loss_agg_mode=loss_agg_mode,
                            margin_prob=margin_prob,
                            keep_ratio=keep_ratio,
                            loss_type=wm_loss_type,
                            margin_mean_fix=wm_margin_mean_fix,
                            per_row_coef=per_row_coef,
                        )

                        world_model_loss_coef = self.config.get('world_model_loss_coef', 0.2)

                        # When adaptive_scale is active, the per_row_coef already
                        # encodes base_coef * scale, so external scaling is 1.0.
                        if use_adaptive_scale:
                            effective_wm_coef = 1.0
                        else:
                            # V16: optional linear decay on the WM coef. decay_steps<=0 → disabled.
                            # When enabled, effective_coef = base_coef * max(0, 1 - step/decay_steps).
                            # decay_steps can be int (explicit endpoint) or the sentinel "auto" meaning
                            # "decay over the full training run" — uses total_training_steps from meta_info.
                            wm_decay_steps_cfg = self.config.get('world_model_coef_decay_steps', 0)
                            decay_steps = 0
                            if isinstance(wm_decay_steps_cfg, str):
                                if wm_decay_steps_cfg == "auto":
                                    decay_steps = int(total_training_steps) if total_training_steps else 0
                                else:
                                    try:
                                        decay_steps = int(wm_decay_steps_cfg)
                                    except ValueError:
                                        decay_steps = 0
                            else:
                                decay_steps = int(wm_decay_steps_cfg)
                            decay_factor = 1.0
                            if not use_adv_scale and decay_steps > 0:
                                decay_factor = max(0.0, 1.0 - float(global_step) / float(decay_steps))

                            # adv_scale (batch-level scalar). group_scale already
                            # forced this off above when both were enabled.
                            adv_scale_factor = 1.0
                            if use_adv_scale:
                                adv_scale_factor = adv_abs_mean

                            effective_wm_coef = world_model_loss_coef * decay_factor * adv_scale_factor

                        wm_loss_scaled = world_model_loss * effective_wm_coef

                        total_loss = policy_loss + wm_loss_scaled

                        wm_metrics["actor/world_model_loss"] = world_model_loss.detach().item()
                        wm_metrics["actor/world_model_coef"] = world_model_loss_coef
                        # V16: decay diagnostics (1.0 when decay disabled or adaptive_scale active)
                        wm_metrics["actor/wm_coef_decay_factor"] = 1.0 if use_adaptive_scale else decay_factor
                        # Dynamic adv-scaling diagnostics
                        wm_metrics["actor/wm_coef_adv_scale_enabled"] = float(use_adv_scale)
                        wm_metrics["actor/wm_coef_adv_scale_factor"] = 0.0 if use_adaptive_scale else adv_scale_factor
                        # Per-sample group scale diagnostics
                        wm_metrics["actor/wm_coef_group_enabled"] = float(use_group_scale)
                        # Adaptive scale diagnostics
                        wm_metrics["actor/wm_coef_adaptive_enabled"] = float(use_adaptive_scale)
                        wm_metrics["actor/wm_coef_effective"] = effective_wm_coef
                        wm_metrics["actor/policy_loss"] = policy_loss.detach().item()
                        wm_metrics["actor/wm_loss_scaled"] = wm_loss_scaled.detach().item()
                        wm_metrics["actor/total_loss"] = total_loss.detach().item()
                        wm_metrics["actor/pg_loss_raw"] = pg_loss.detach().item()

                        # WM mask stats: how many obs tokens are active
                        shift_mask = world_model_mask[:, 1:]
                        wm_total_tokens = shift_mask.sum().item()
                        wm_total_possible = shift_mask.numel()
                        wm_metrics["actor/wm_active_tokens"] = wm_total_tokens
                        wm_metrics["actor/wm_token_ratio"] = wm_total_tokens / max(wm_total_possible, 1)

                        # WM obs token prediction quality: mean prob on masked tokens
                        if wm_total_tokens > 0:
                            shift_log_prob = full_log_probs[:, :-1]
                            obs_log_probs = (shift_log_prob * shift_mask).sum() / shift_mask.sum()
                            wm_metrics["actor/wm_obs_mean_log_prob"] = obs_log_probs.detach().item()
                            wm_metrics["actor/wm_obs_mean_prob"] = obs_log_probs.exp().detach().item()

                            # Margin clip ratio: fraction of obs tokens where loss was clipped to 0
                            if margin_prob > 0:
                                tau = -torch.log(torch.tensor(margin_prob, dtype=full_log_probs.dtype, device=full_log_probs.device))
                                neg_lp = -shift_log_prob
                                clipped = ((neg_lp <= tau) * shift_mask).sum()
                                wm_metrics["actor/wm_margin_clip_ratio"] = (clipped / shift_mask.sum()).detach().item()
                        append_to_dict(metrics, wm_metrics)
                    else:
                        total_loss = policy_loss

                    # --- Backward ---
                    if self.config.use_dynamic_bsz:
                        scale = len(data) / self.config.ppo_mini_batch_size
                    else:
                        scale = 1.0 / self.gradient_accumulation

                    (total_loss * scale).backward()

                    data = {
                        "actor/pg_loss": pg_loss.detach().item(),
                        "actor/pg_clipfrac": pg_clipfrac.detach().item(),
                        "actor/ppo_kl": ppo_kl.detach().item(),
                        "actor/pg_clipfrac_lower": pg_clipfrac_lower.detach().item(),
                    }
                    append_to_dict(metrics, data)

                # --- Debug grad: parameter-level g_p / g_wm decomposition ---
                if debug_grad:
                    g_total_list = [p.grad.clone() for p in trainable_params]
                    g_p_prev_list = getattr(self, "_g_p_prev_list", None)
                    param_metrics = compute_param_grad_stats(
                        self.actor_module, g_total_list, g_p_list, effective_wm_coef,
                        g_p_prev_list=g_p_prev_list,
                    )
                    append_to_dict(metrics, param_metrics)
                    # Save current g_p as the prev for the next debug step (kept on GPU).
                    # NOTE: must clone _before_ deleting g_p_list. Resume-from-ckpt:
                    # this attribute won't survive — first debug step after resume
                    # will skip the baseline (getattr returns None).
                    self._g_p_prev_list = [g.clone() for g in g_p_list]
                    del g_total_list, g_p_list, g_p_prev_list

                grad_norm = self._optimizer_step()
                data = {"actor/grad_norm": grad_norm.detach().item()}
                append_to_dict(metrics, data)
        self.actor_optimizer.zero_grad()
        return metrics
