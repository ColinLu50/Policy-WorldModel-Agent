# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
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

import torch
import numpy as np
import random
import hashlib
from verl import DataProto
from verl.utils.dataset.rl_dataset import collate_fn
from verl.utils.model import compute_position_id_with_mask
import verl.utils.torch_functional as verl_F
from transformers import PreTrainedTokenizer
import uuid
from agent_system.multi_turn_rollout.utils import process_image, to_list_of_dict, torch_to_numpy, filter_group_data
from agent_system.environments import EnvironmentManagerBase
from typing import List, Dict
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto

# WMv9 Strategy B: Synonymous ask prompts (randomly sampled per sample)
WMV9_DIRECT_OBS_INSTRUCTION = "Do not think. Directly output the observation."

# Old prompt set, kept for easy rollback:
# WMV9_ASK_PROMPTS = [
#     "What will you observe after taking this action?",
#     "Predict the observation.",
#     "What happens next?",
#     "What do you see after performing this action?",
#     "Describe the expected observation.",
#     "What is the result of this action?",
#     "What observation follows this action?",
#     "After this action, what will you see?",
#     "What environment feedback do you expect?",
#     "Predict what you will observe next.",
# ]
WMV9_ASK_PROMPTS = [
    "Given the history and state, what does this action cause?",
    "Given the current state, what happens after this action?",
    "Based on the history, what result follows this action?",
    "Based on the state, what observation follows this action?",
    "From this context and action, predict the result.",
    "From the history and action, predict the next observation.",
    "With this state and action, what happens next?",
    "With the prior context, what does this action lead to?",
    "After this action, what is the next state?",
    "After this action, what is observed next?",
    "Given the previous context, predict the outcome.",
    "Given the current context, predict the observation.",
    "Based on the current state, predict the result.",
    "Based on this action, what feedback follows?",
    "Using the history and state, predict what follows.",
    "Using the current state, predict the action result.",
    "What result does this action produce here?",
    "What observation does this action produce here?",
    "What follows from this action in this state?",
    "What does the environment return after this action?",
]

class TrajectoryCollector:
    def __init__(self, config, tokenizer: PreTrainedTokenizer, processor=None):
        """
        Initialize the TrajectoryProcessor class.
        
        Parameters:
            config: Configuration object containing data processing settings
            tokenizer (PreTrainedTokenizer): Tokenizer for text encoding and decoding
            processor: Image processor for multimodal inputs
        """
        self.config = config
        self.tokenizer = tokenizer
        self.processor = processor

    def _compute_wm_append_keep_mask(self, batch: DataProto, next_obs: dict) -> torch.Tensor:
        """Precompute which rows should receive appended WM tokens.

        Dedup / entropy filters are applied before appending the synthetic WM
        turn so filtered rows avoid extra tokens in old-log-prob and actor
        forward passes. Later trainer-side filters still act as a safety net
        for rows duplicated by batch padding.
        """
        responses = batch.batch["responses"]
        raw_obs_texts = next_obs.get("anchor", next_obs.get("text", None))
        bs = responses.size(0)
        device = responses.device
        # Step 0 is a valid (reset_obs, action_0) -> next_obs transition for the
        # WMv9 response-side target, so all steps are eligible by default. The
        # WMv2 step>0 exclusion was tied to prompt-side obs masking and no
        # longer applies here.
        keep = torch.ones(bs, dtype=torch.bool, device=device)

        dedup_kept = keep.detach().cpu().numpy().astype(bool)
        dedup_filtered = np.zeros(bs, dtype=bool)
        entropy_kept = np.ones(bs, dtype=bool)
        entropy_eligible = keep.detach().cpu().numpy().astype(bool)
        entropy_proxy = np.full(bs, np.nan, dtype=np.float32)
        entropy_threshold = np.full(bs, np.nan, dtype=np.float32)

        if self.config.actor_rollout_ref.actor.get("world_model_loss_dedup", False):
            input_ids = batch.batch["input_ids"]
            attn = batch.batch["attention_mask"]
            seen: set = set()
            for i in range(bs):
                if not keep[i].item():
                    continue
                ids_bytes = input_ids[i][attn[i] > 0].detach().cpu().numpy().tobytes()
                if raw_obs_texts is not None:
                    obs_text = raw_obs_texts[i] if isinstance(raw_obs_texts[i], str) else str(raw_obs_texts[i])
                    ids_bytes += b"\xffwm_obs\xff" + obs_text.encode("utf-8", errors="replace")
                h = hashlib.sha1(ids_bytes).digest()
                if h in seen:
                    keep[i] = False
                    dedup_kept[i] = False
                    dedup_filtered[i] = True
                else:
                    seen.add(h)

        if self.config.actor_rollout_ref.actor.get("world_model_entropy_filter", False):
            rollout_lp = batch.batch.get("rollout_log_probs", None)
            if rollout_lp is not None and keep.any():
                entropy_eligible = keep.detach().cpu().numpy().astype(bool)
                attention_mask = batch.batch["attention_mask"]
                resp_len = responses.size(1)
                action_mask = attention_mask[:, -resp_len:].float()
                action_token_count = action_mask.sum(dim=1).clamp(min=1)
                proxy_entropy = -(rollout_lp * action_mask).sum(dim=1) / action_token_count

                eligible_rows = keep.nonzero(as_tuple=True)[0]
                filter_ratio = self.config.actor_rollout_ref.actor.get("world_model_entropy_filter_ratio", 0.5)
                k = max(1, int(eligible_rows.numel() * filter_ratio))
                k = min(k, eligible_rows.numel())
                eligible_entropy = proxy_entropy[eligible_rows]
                threshold = eligible_entropy.topk(k).values[-1]
                low_entropy_rows = eligible_rows[eligible_entropy < threshold]
                if len(low_entropy_rows) > 0:
                    keep[low_entropy_rows] = False

                entropy_proxy = proxy_entropy.detach().cpu().numpy().astype(np.float32)
                entropy_threshold[:] = float(threshold.detach().cpu().item())
                entropy_kept = keep.detach().cpu().numpy().astype(bool)

        batch.non_tensor_batch["wm_append_keep"] = keep.detach().cpu().numpy().astype(bool)
        batch.non_tensor_batch["wm_dedup_filter_kept"] = dedup_kept
        batch.non_tensor_batch["wm_dedup_filter_filtered"] = dedup_filtered
        batch.non_tensor_batch["wm_entropy_filter_eligible"] = entropy_eligible
        batch.non_tensor_batch["wm_entropy_filter_kept"] = entropy_kept
        batch.non_tensor_batch["wm_entropy_proxy"] = entropy_proxy
        batch.non_tensor_batch["wm_entropy_threshold"] = entropy_threshold
        return keep

    def _append_obs_to_response(self, batch: DataProto, next_obs: dict, wm_append_keep: torch.Tensor = None) -> DataProto:
        """Append next observation tokens to response for world model loss (WMv7).

        Inserts <obs>...</obs> tokens BEFORE the EOS token, pushing EOS to the end.
        Skips samples where the response doesn't contain </action> (invalid output).

        Result: [action..., <obs>obs_text</obs>, EOS, pad...]
        - policy loss on action tokens (before obs)
        - WM loss on obs tokens + EOS (wm_obs_mask_resp=1)
        """
        raw_obs_texts = next_obs.get('anchor', next_obs.get('text', None))
        if raw_obs_texts is None:
            return batch

        responses = batch.batch['responses']       # (bs, resp_len), right-padded
        input_ids = batch.batch['input_ids']        # (bs, prompt_len + resp_len)
        attention_mask = batch.batch['attention_mask']
        position_ids = batch.batch['position_ids']
        bs, resp_len = responses.shape
        prompt_len = input_ids.shape[1] - resp_len
        device = input_ids.device
        pad_token_id = self.tokenizer.pad_token_id
        eos_token_id = self.tokenizer.eos_token_id
        if wm_append_keep is None:
            wm_append_keep = torch.ones(bs, dtype=torch.bool, device=device)

        # Tokenize </action> for validity check
        action_close_ids = self.tokenizer.encode("</action>", add_special_tokens=False)
        action_close_len = len(action_close_ids)

        # Batch tokenize obs texts wrapped in <obs>...</obs> tags (right-padded)
        obs_texts = [
            "\n<obs>" + (t if isinstance(t, str) else str(t)) + "</obs>"
            for i, t in enumerate(raw_obs_texts)
            if wm_append_keep[i].item()
        ]
        if obs_texts:
            tokenized = self.tokenizer(obs_texts, add_special_tokens=False, padding=True,
                                       return_tensors='pt', return_attention_mask=True)
            obs_ids_kept = tokenized['input_ids'].to(device=device, dtype=input_ids.dtype)
            obs_attn = tokenized['attention_mask'].to(device=device)
            max_obs_len = obs_ids_kept.shape[1]
            obs_lens_kept = obs_attn.sum(dim=1).int()
        else:
            max_obs_len = 0
            obs_ids_kept = None
            obs_lens_kept = None

        new_resp_len = resp_len + max_obs_len
        actual_resp_lens = attention_mask[:, prompt_len:].sum(dim=1).int()

        # Extend tensors
        new_responses = torch.full((bs, new_resp_len), pad_token_id, dtype=responses.dtype, device=device)
        new_responses[:, :resp_len] = responses

        new_input_ids = torch.full((bs, prompt_len + new_resp_len), pad_token_id, dtype=input_ids.dtype, device=device)
        new_input_ids[:, :prompt_len + resp_len] = input_ids

        new_attn_mask = torch.zeros((bs, prompt_len + new_resp_len), dtype=attention_mask.dtype, device=device)
        new_attn_mask[:, :prompt_len + resp_len] = attention_mask

        new_pos_ids = torch.zeros((bs, prompt_len + new_resp_len), dtype=position_ids.dtype, device=device)
        new_pos_ids[:, :prompt_len + resp_len] = position_ids

        wm_obs_mask_resp = torch.zeros((bs, new_resp_len), dtype=torch.float32, device=device)

        kept_offset = 0
        for i in range(bs):
            if not wm_append_keep[i].item():
                continue
            arl = actual_resp_lens[i].item()  # actual response length (includes EOS)
            ol = obs_lens_kept[kept_offset].item()

            # Find the first EOS position in response
            resp_tokens = responses[i, :arl]
            eos_positions = (resp_tokens == eos_token_id).nonzero(as_tuple=True)[0]
            if len(eos_positions) > 0:
                eos_pos = eos_positions[0].item()
            else:
                eos_pos = arl  # no EOS found

            # Check if response ends with </action> before EOS (valid output)
            if eos_pos < action_close_len:
                kept_offset += 1
                continue  # too short, skip
            action_end_tokens = responses[i, eos_pos - action_close_len:eos_pos].tolist()
            if action_end_tokens != action_close_ids:
                kept_offset += 1
                continue  # invalid output (no </action>), skip obs insertion

            # Insert obs tokens at eos_pos, push EOS after obs
            # Before: [action..., EOS, pad...]
            # After:  [action..., obs..., EOS, pad...]
            new_responses[i, eos_pos:eos_pos + ol] = obs_ids_kept[kept_offset, :ol]
            new_responses[i, eos_pos + ol] = eos_token_id

            new_input_ids[i, prompt_len + eos_pos:prompt_len + eos_pos + ol] = obs_ids_kept[kept_offset, :ol]
            new_input_ids[i, prompt_len + eos_pos + ol] = eos_token_id

            new_attn_mask[i, prompt_len + eos_pos:prompt_len + eos_pos + ol + 1] = 1  # obs + EOS

            last_pos = position_ids[i, prompt_len + eos_pos - 1] if eos_pos > 0 else position_ids[i, prompt_len - 1]
            new_pos_ids[i, prompt_len + eos_pos:prompt_len + eos_pos + ol + 1] = (
                last_pos + 1 + torch.arange(ol + 1, device=device)
            )

            # WM loss mask: obs tokens + EOS
            wm_obs_mask_resp[i, eos_pos:eos_pos + ol + 1] = 1.0
            kept_offset += 1

        batch.batch['responses'] = new_responses
        batch.batch['input_ids'] = new_input_ids
        batch.batch['attention_mask'] = new_attn_mask
        batch.batch['position_ids'] = new_pos_ids
        batch.batch['wm_obs_mask_resp'] = wm_obs_mask_resp

        if 'rollout_log_probs' in batch.batch:
            old_log_probs = batch.batch['rollout_log_probs']
            new_log_probs = torch.full((bs, new_resp_len), -1.0, dtype=old_log_probs.dtype, device=device)
            new_log_probs[:, :resp_len] = old_log_probs
            batch.batch['rollout_log_probs'] = new_log_probs

        return batch

    def _append_obs_as_user_turn(self, batch: DataProto, next_obs: dict, wm_append_keep: torch.Tensor = None) -> DataProto:
        """WMv9 Strategy A: Append observation as a standard user chat turn after EOS.

        Uses natural multi-turn chat template format:
          ...<|im_end|>  (original assistant EOS)
          <|im_start|>user\n{obs_text}<|im_end|>  (appended user turn)

        The entire appended turn is marked for WM loss (wm_obs_mask_resp=1).
        """
        raw_obs_texts = next_obs.get('anchor', next_obs.get('text', None))
        if raw_obs_texts is None:
            return batch

        responses = batch.batch['responses']
        input_ids = batch.batch['input_ids']
        attention_mask = batch.batch['attention_mask']
        position_ids = batch.batch['position_ids']
        bs, resp_len = responses.shape
        prompt_len = input_ids.shape[1] - resp_len
        device = input_ids.device
        pad_token_id = self.tokenizer.pad_token_id
        eos_token_id = self.tokenizer.eos_token_id
        if wm_append_keep is None:
            wm_append_keep = torch.ones(bs, dtype=torch.bool, device=device)

        # Tokenize each obs as a user turn using chat template (no generation prompt)
        all_turn_ids = []
        all_turn_lens = []
        for i, text in enumerate(raw_obs_texts):
            if not wm_append_keep[i].item():
                all_turn_ids.append([])
                all_turn_lens.append(0)
                continue
            t = text if isinstance(text, str) else str(text)
            # Prepend \n to separate from previous <|im_end|>
            turn_text = f"\n<|im_start|>user\n{t}<|im_end|>"
            turn_ids = self.tokenizer.encode(turn_text, add_special_tokens=False)
            all_turn_ids.append(turn_ids)
            all_turn_lens.append(len(turn_ids))

        max_turn_len = max(all_turn_lens) if all_turn_lens else 0
        # Pad turn_ids to same length
        turn_ids_padded = torch.full((bs, max_turn_len), pad_token_id, dtype=input_ids.dtype, device=device)
        for i, ids in enumerate(all_turn_ids):
            if ids:
                turn_ids_padded[i, :len(ids)] = torch.tensor(ids, dtype=input_ids.dtype, device=device)

        new_resp_len = resp_len + max_turn_len
        actual_resp_lens = attention_mask[:, prompt_len:].sum(dim=1).int()

        # Extend tensors
        new_responses = torch.full((bs, new_resp_len), pad_token_id, dtype=responses.dtype, device=device)
        new_responses[:, :resp_len] = responses

        new_input_ids = torch.full((bs, prompt_len + new_resp_len), pad_token_id, dtype=input_ids.dtype, device=device)
        new_input_ids[:, :prompt_len + resp_len] = input_ids

        new_attn_mask = torch.zeros((bs, prompt_len + new_resp_len), dtype=attention_mask.dtype, device=device)
        new_attn_mask[:, :prompt_len + resp_len] = attention_mask

        new_pos_ids = torch.zeros((bs, prompt_len + new_resp_len), dtype=position_ids.dtype, device=device)
        new_pos_ids[:, :prompt_len + resp_len] = position_ids

        wm_obs_mask_resp = torch.zeros((bs, new_resp_len), dtype=torch.float32, device=device)

        for i in range(bs):
            if not wm_append_keep[i].item():
                continue
            arl = actual_resp_lens[i].item()
            tl = all_turn_lens[i]
            if tl <= 0:
                continue

            # Find EOS position in response
            resp_tokens = responses[i, :arl]
            eos_positions = (resp_tokens == eos_token_id).nonzero(as_tuple=True)[0]
            if len(eos_positions) == 0:
                continue  # no EOS = output truncated at max_length, skip WM append

            eos_pos = eos_positions[0].item()

            # Insert after EOS: position = eos_pos + 1
            insert_pos = eos_pos + 1

            # Truncate if not enough room
            avail = new_resp_len - insert_pos
            if avail <= 0:
                continue
            tl_actual = min(tl, avail)

            new_responses[i, insert_pos:insert_pos + tl_actual] = turn_ids_padded[i, :tl_actual]
            new_input_ids[i, prompt_len + insert_pos:prompt_len + insert_pos + tl_actual] = turn_ids_padded[i, :tl_actual]
            new_attn_mask[i, prompt_len + insert_pos:prompt_len + insert_pos + tl_actual] = 1

            last_pos = position_ids[i, prompt_len + eos_pos] if eos_pos < arl else position_ids[i, prompt_len + arl - 1]
            new_pos_ids[i, prompt_len + insert_pos:prompt_len + insert_pos + tl_actual] = (
                last_pos + 1 + torch.arange(tl_actual, device=device)
            )

            # WM mask: entire appended turn
            wm_obs_mask_resp[i, insert_pos:insert_pos + tl_actual] = 1.0

        batch.batch['responses'] = new_responses
        batch.batch['input_ids'] = new_input_ids
        batch.batch['attention_mask'] = new_attn_mask
        batch.batch['position_ids'] = new_pos_ids
        batch.batch['wm_obs_mask_resp'] = wm_obs_mask_resp

        if 'rollout_log_probs' in batch.batch:
            old_log_probs = batch.batch['rollout_log_probs']
            new_log_probs = torch.full((bs, new_resp_len), -1.0, dtype=old_log_probs.dtype, device=device)
            new_log_probs[:, :resp_len] = old_log_probs
            batch.batch['rollout_log_probs'] = new_log_probs

        return batch

    def _append_obs_as_llm_predict(self, batch: DataProto, next_obs: dict, wm_append_keep: torch.Tensor = None) -> DataProto:
        """WMv9 Strategy B: Append obs as user-ask + assistant-answer turns after EOS.

        Uses the tokenizer's native multi-turn chat template:
          ... original assistant action
          user: {ask_text} + no-thinking instruction
          assistant: {obs_text}

        The ask prompt is randomly sampled from WMV9_ASK_PROMPTS per sample.
        Only the assistant answer portion is marked for WM loss (wm_obs_mask_resp=1).
        """
        raw_obs_texts = next_obs.get('anchor', next_obs.get('text', None))
        if raw_obs_texts is None:
            return batch

        responses = batch.batch['responses']
        input_ids = batch.batch['input_ids']
        attention_mask = batch.batch['attention_mask']
        position_ids = batch.batch['position_ids']
        bs, resp_len = responses.shape
        prompt_len = input_ids.shape[1] - resp_len
        device = input_ids.device
        pad_token_id = self.tokenizer.pad_token_id
        eos_token_id = self.tokenizer.eos_token_id
        if wm_append_keep is None:
            wm_append_keep = torch.ones(bs, dtype=torch.bool, device=device)

        all_turn_ids = []
        all_turn_lens = []
        all_answer_starts = []  # answer start offset inside the appended turn
        all_answer_lens = []  # length of answer part only (obs_text + <|im_end|>)
        for i, text in enumerate(raw_obs_texts):
            if not wm_append_keep[i].item():
                all_turn_ids.append([])
                all_turn_lens.append(0)
                all_answer_starts.append(0)
                all_answer_lens.append(0)
                continue
            t = text if isinstance(text, str) else str(text)
            turn_ids, answer_start, answer_len = self._build_llm_predict_turn_ids(
                random.choice(WMV9_ASK_PROMPTS),
                t,
            )
            all_turn_ids.append(turn_ids)
            all_turn_lens.append(len(turn_ids))
            all_answer_starts.append(answer_start)
            all_answer_lens.append(answer_len)

        max_turn_len = max(all_turn_lens) if all_turn_lens else 0
        turn_ids_padded = torch.full((bs, max_turn_len), pad_token_id, dtype=input_ids.dtype, device=device)
        for i, ids in enumerate(all_turn_ids):
            if ids:
                turn_ids_padded[i, :len(ids)] = torch.tensor(ids, dtype=input_ids.dtype, device=device)

        new_resp_len = resp_len + max_turn_len
        actual_resp_lens = attention_mask[:, prompt_len:].sum(dim=1).int()

        # Extend tensors
        new_responses = torch.full((bs, new_resp_len), pad_token_id, dtype=responses.dtype, device=device)
        new_responses[:, :resp_len] = responses

        new_input_ids = torch.full((bs, prompt_len + new_resp_len), pad_token_id, dtype=input_ids.dtype, device=device)
        new_input_ids[:, :prompt_len + resp_len] = input_ids

        new_attn_mask = torch.zeros((bs, prompt_len + new_resp_len), dtype=attention_mask.dtype, device=device)
        new_attn_mask[:, :prompt_len + resp_len] = attention_mask

        new_pos_ids = torch.zeros((bs, prompt_len + new_resp_len), dtype=position_ids.dtype, device=device)
        new_pos_ids[:, :prompt_len + resp_len] = position_ids

        wm_obs_mask_resp = torch.zeros((bs, new_resp_len), dtype=torch.float32, device=device)
        wm_loss_mask_resp = torch.zeros((bs, new_resp_len), dtype=torch.float32, device=device)

        for i in range(bs):
            if not wm_append_keep[i].item():
                continue
            arl = actual_resp_lens[i].item()
            tl = all_turn_lens[i]
            ans_start = all_answer_starts[i]
            al = all_answer_lens[i]  # answer part length
            if tl <= 0:
                continue

            resp_tokens = responses[i, :arl]
            eos_positions = (resp_tokens == eos_token_id).nonzero(as_tuple=True)[0]
            if len(eos_positions) == 0:
                continue  # no EOS = output truncated at max_length, skip WM append

            eos_pos = eos_positions[0].item()

            insert_pos = eos_pos + 1

            # Truncate if not enough room
            avail = new_resp_len - insert_pos
            if avail <= 0:
                continue
            tl_actual = min(tl, avail)

            new_responses[i, insert_pos:insert_pos + tl_actual] = turn_ids_padded[i, :tl_actual]
            new_input_ids[i, prompt_len + insert_pos:prompt_len + insert_pos + tl_actual] = turn_ids_padded[i, :tl_actual]
            new_attn_mask[i, prompt_len + insert_pos:prompt_len + insert_pos + tl_actual] = 1

            last_pos = position_ids[i, prompt_len + eos_pos] if eos_pos < arl else position_ids[i, prompt_len + arl - 1]
            new_pos_ids[i, prompt_len + insert_pos:prompt_len + insert_pos + tl_actual] = (
                last_pos + 1 + torch.arange(tl_actual, device=device)
            )

            # Policy exclusion mask: entire appended portion (ask + answer)
            wm_obs_mask_resp[i, insert_pos:insert_pos + tl_actual] = 1.0

            # WM loss mask: only the assistant answer part
            answer_start = insert_pos + ans_start
            al_actual = min(al, new_resp_len - answer_start) if answer_start < new_resp_len else 0
            if al_actual > 0:
                wm_loss_mask_resp[i, answer_start:answer_start + al_actual] = 1.0

        batch.batch['responses'] = new_responses
        batch.batch['input_ids'] = new_input_ids
        batch.batch['attention_mask'] = new_attn_mask
        batch.batch['position_ids'] = new_pos_ids
        batch.batch['wm_obs_mask_resp'] = wm_obs_mask_resp
        batch.batch['wm_loss_mask_resp'] = wm_loss_mask_resp

        if 'rollout_log_probs' in batch.batch:
            old_log_probs = batch.batch['rollout_log_probs']
            new_log_probs = torch.full((bs, new_resp_len), -1.0, dtype=old_log_probs.dtype, device=device)
            new_log_probs[:, :resp_len] = old_log_probs
            batch.batch['rollout_log_probs'] = new_log_probs

        return batch

    @staticmethod
    def _strip_qwen3_auto_think_before(text: str, marker: str) -> str:
        """Remove the empty ``<think>\\n\\n</think>\\n\\n`` block that the Qwen3
        chat template auto-injects right before the LAST assistant message's
        content.

        Background: Qwen3's template renders the *last* assistant message as
        ``<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n{content}<|im_end|>\\n``
        regardless of ``enable_thinking``, while the *same* assistant message
        in a non-last position is rendered as ``<|im_start|>assistant\\n{content}<|im_end|>\\n``.
        This breaks prefix-based slicing in ``_build_llm_predict_turn_ids``
        because the dummy assistant is rendered last in ``prefix_messages`` but
        non-last in ``full_messages``.

        For tokenizers that do not perform this injection (e.g. Qwen2.5), the
        target pattern simply will not appear and ``text`` is returned
        unchanged, so this helper is safe to call universally.
        """
        AUTO_THINK = "<think>\n\n</think>\n\n"
        target = AUTO_THINK + marker
        if target in text:
            return text.replace(target, marker, 1)
        return text

    def _build_llm_predict_turn_ids(self, ask_text: str, obs_text: str):
        """Build appended llm_predict turn ids with the tokenizer's native chat template."""
        apply_chat_template_kwargs = self.config.data.get("apply_chat_template_kwargs", {})
        ask_content = f"{ask_text}\n{WMV9_DIRECT_OBS_INSTRUCTION}"

        DUMMY_USER_MARKER = "__wm_dummy_user__"
        DUMMY_ASSISTANT_MARKER = "__wm_dummy_assistant__"

        prefix_messages = [
            {"role": "user", "content": DUMMY_USER_MARKER},
            {"role": "assistant", "content": DUMMY_ASSISTANT_MARKER},
        ]
        ask_messages = prefix_messages + [
            {"role": "user", "content": ask_content},
        ]
        full_messages = ask_messages + [
            {"role": "assistant", "content": obs_text},
        ]

        prefix_text = self.tokenizer.apply_chat_template(
            prefix_messages,
            add_generation_prompt=False,
            tokenize=False,
            **apply_chat_template_kwargs,
        )
        before_answer_text = self.tokenizer.apply_chat_template(
            ask_messages,
            add_generation_prompt=True,
            tokenize=False,
            **apply_chat_template_kwargs,
        )
        full_text = self.tokenizer.apply_chat_template(
            full_messages,
            add_generation_prompt=False,
            tokenize=False,
            **apply_chat_template_kwargs,
        )

        # Qwen3-specific compensation: when the dummy assistant is the *last*
        # message (as in ``prefix_messages``) the chat template auto-injects an
        # empty ``<think>...</think>`` block before its content. The same
        # dummy assistant is non-last in ``full_messages`` so no injection
        # happens there. Strip the auto-injection so ``prefix_text`` is a true
        # prefix of ``full_text``. No-op for tokenizers without this behaviour
        # (Qwen2.5 etc.).
        prefix_text = self._strip_qwen3_auto_think_before(prefix_text, DUMMY_ASSISTANT_MARKER)

        # Rollout responses contain the assistant EOS token, but not necessarily
        # template whitespace after it. Keep that separator in the appended turn.
        prefix_boundary_text = prefix_text.rstrip()

        if not full_text.startswith(prefix_boundary_text):
            raise ValueError("Failed to split llm_predict chat template at prefix.")
        if not full_text.startswith(before_answer_text):
            raise ValueError("Failed to split llm_predict chat template at assistant answer.")

        appended_text = full_text[len(prefix_boundary_text):]
        ask_part = before_answer_text[len(prefix_boundary_text):]
        answer_part = full_text[len(before_answer_text):]

        turn_ids = self.tokenizer.encode(appended_text, add_special_tokens=False)
        answer_start = len(self.tokenizer.encode(ask_part, add_special_tokens=False))
        answer_len = len(self.tokenizer.encode(answer_part, add_special_tokens=False))
        return turn_ids, answer_start, answer_len

    def preprocess_single_sample(
        self,
        item: int,
        gen_batch: DataProto,
        obs: Dict,
    ):
        """
        Process a single observation sample, organizing environment observations (text and/or images) 
        into a format processable by the model.
        
        Parameters:
            item (int): Sample index in the batch
            gen_batch (DataProto): Batch data containing original prompts
            obs (Dict): Environment observation, may contain 'text', 'image', 'anchor' keys
        
        Returns:
            dict: Contains processed input data such as input_ids, attention_mask, etc.
        """

        raw_prompt = gen_batch.non_tensor_batch['raw_prompt'][item]
        data_source = gen_batch.non_tensor_batch['data_source'][item]
        apply_chat_template_kwargs = self.config.data.get("apply_chat_template_kwargs", {})
        
        # Get observation components
        obs_texts = obs.get('text', None)
        obs_images = obs.get('image', None)
        obs_anchors = obs.get('anchor', None)
        obs_text = obs_texts[item] if obs_texts is not None else None
        obs_image = obs_images[item] if obs_images is not None else None
        obs_anchor = obs_anchors[item] if obs_anchors is not None else None
        is_multi_modal = obs_image is not None

        _obs_anchor = torch_to_numpy(obs_anchor, is_object=True) if isinstance(obs_anchor, torch.Tensor) else obs_anchor

        # Build chat structure
        # obs_content = raw_prompt[0]['content']
        # if '<image>' in obs_content: 
        #     obs_content = obs_content.replace('<image>', '')

        # Build chat structure
        obs_content = ''
        if obs_text is not None:
            obs_content += obs_text
        else:
            print(f"Warning: No text observation found!")

        # Check for obs_segments (WMv5: segment-based tokenization for obs mask)
        obs_segments_list = obs.get('obs_segments', None)
        obs_segments = obs_segments_list[item] if obs_segments_list is not None else None

        chat = np.array([{
            "content": obs_content,
            "role": "user",
        }])

        # Apply chat template
        prompt_with_chat_template = self.tokenizer.apply_chat_template(
            chat,
            add_generation_prompt=True,
            tokenize=False,
            **apply_chat_template_kwargs
        )
        
        # Initialize return dict
        row_dict = {}
        
        # Process multimodal data
        if is_multi_modal:
            # Replace image placeholder with vision tokens
            raw_prompt = prompt_with_chat_template.replace('<image>', '<|vision_start|><|image_pad|><|vision_end|>')
            row_dict['multi_modal_data'] = {'image': [process_image(obs_image)]}
            image_inputs = self.processor.image_processor(row_dict['multi_modal_data']['image'], return_tensors='pt')
            image_grid_thw = image_inputs['image_grid_thw']
            row_dict['multi_modal_inputs'] = {key: val for key, val in image_inputs.items()}
            if image_grid_thw is not None:
                merge_length = self.processor.image_processor.merge_size**2
                index = 0
                while '<image>' in prompt_with_chat_template:
                    prompt_with_chat_template = prompt_with_chat_template.replace(
                        '<image>',
                        '<|vision_start|>' + '<|placeholder|>' * (image_grid_thw[index].prod() // merge_length) +
                        '<|vision_end|>',
                        1,
                    )
                    index += 1

                prompt_with_chat_template = prompt_with_chat_template.replace('<|placeholder|>',
                                                                                self.processor.image_token)

        else:
            raw_prompt = prompt_with_chat_template
        
        input_ids, attention_mask = verl_F.tokenize_and_postprocess_data(prompt=prompt_with_chat_template,
                                                                            tokenizer=self.tokenizer,
                                                                            max_length=self.config.data.max_prompt_length,
                                                                            pad_token_id=self.tokenizer.pad_token_id,
                                                                            left_pad=True,
                                                                            truncation=self.config.data.truncation,)
        
        

        if is_multi_modal:

            if "Qwen3VLProcessor" in self.processor.__class__.__name__:
                from verl.models.transformers.qwen3_vl import get_rope_index
            else:
                from verl.models.transformers.qwen2_vl import get_rope_index

            vision_position_ids = get_rope_index(
                self.processor,
                input_ids=input_ids[0],
                image_grid_thw=image_grid_thw,
                attention_mask=attention_mask[0],
            )  # (3, seq_length)
            valid_mask = attention_mask[0].bool()
            text_position_ids = torch.ones((1, len(input_ids[0])), dtype=torch.long)
            text_position_ids[0, valid_mask] = torch.arange(valid_mask.sum().item())
            position_ids = [torch.cat((text_position_ids, vision_position_ids), dim=0)]  # (1, 4, seq_length)
        else:
            position_ids = compute_position_id_with_mask(attention_mask)

        raw_prompt_ids = self.tokenizer.encode(raw_prompt, add_special_tokens=False)
        if len(raw_prompt_ids) > self.config.data.max_prompt_length:
            if self.config.data.truncation == "left":
                raw_prompt_ids = raw_prompt_ids[-self.config.data.max_prompt_length :]
            elif self.config.data.truncation == "right":
                raw_prompt_ids = raw_prompt_ids[: self.config.data.max_prompt_length]
            elif self.config.data.truncation == "middle":
                left_half = self.config.data.max_prompt_length // 2
                right_half = self.config.data.max_prompt_length - left_half
                raw_prompt_ids = raw_prompt_ids[:left_half] + raw_prompt_ids[-right_half:]
            elif self.config.data.truncation == "error":
                raise RuntimeError(f"Prompt length {len(raw_prompt_ids)} is longer than {self.config.data.max_prompt_length}.")

        # Build WM obs mask via segment-based tokenization (WMv5)
        if obs_segments is not None:
            all_token_ids = []
            all_mask = []

            # Qwen2.5 chat template: <|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n
            chat_prefix = "<|im_start|>user\n"
            chat_suffix = "<|im_end|>\n<|im_start|>assistant\n"

            prefix_ids = self.tokenizer.encode(chat_prefix, add_special_tokens=False)
            suffix_ids = self.tokenizer.encode(chat_suffix, add_special_tokens=False)

            all_token_ids.extend(prefix_ids)
            all_mask.extend([0] * len(prefix_ids))

            for seg_text, is_obs in obs_segments:
                seg_ids = self.tokenizer.encode(seg_text, add_special_tokens=False)
                all_token_ids.extend(seg_ids)
                all_mask.extend([1 if is_obs else 0] * len(seg_ids))

            all_token_ids.extend(suffix_ids)
            all_mask.extend([0] * len(suffix_ids))

            # Left-pad to max_prompt_length (same as input_ids)
            max_len = self.config.data.max_prompt_length
            if len(all_token_ids) > max_len:
                # Truncate from left (matching left truncation of input_ids)
                all_token_ids = all_token_ids[-max_len:]
                all_mask = all_mask[-max_len:]

            pad_len = max_len - len(all_token_ids)
            wm_obs_mask = torch.tensor([0] * pad_len + all_mask, dtype=torch.float32)
            row_dict['wm_obs_mask'] = wm_obs_mask

        # Build final output dict
        row_dict.update({
            'input_ids': input_ids[0],
            'attention_mask': attention_mask[0],
            'position_ids': position_ids[0],
            'raw_prompt_ids': raw_prompt_ids,
            'anchor_obs': _obs_anchor,
            'index': item,
            'data_source': data_source
        })

        if self.config.data.get('return_raw_chat', False):
            row_dict['raw_prompt'] = chat.tolist()
        
        return row_dict

    def preprocess_batch(
        self,
        gen_batch: DataProto, 
        obs: Dict, 
    ) -> DataProto:
        """
        Process a batch of observation samples, converting environment observations into model-processable format.
        
        Parameters:
            gen_batch (DataProto): Batch data containing original prompts
            obs (Dict): Environment observation dictionary
                - 'text' (None or List[str]): Text observation data
                - 'image' (np.ndarray or torch.Tensor): Image observation data
                - 'anchor' (None or Any): Anchor observation without any histories or additional info. (for GiGPO only).
        
        Returns:
            DataProto: Contains processed batch data with preserved metadata
        """
        batch_size = len(gen_batch.batch['input_ids'])
        processed_samples = []
        
        # Process each sample in parallel
        for item in range(batch_size):
            # Extract per-sample observations
            processed = self.preprocess_single_sample(
                item=item,
                gen_batch=gen_batch,
                obs=obs,
            )
            processed_samples.append(processed)
        
        # Aggregate batch data
        batch = collate_fn(processed_samples)
        
        # Create DataProto with preserved metadata
        new_batch = DataProto.from_single_dict(
            data=batch,
            meta_info=gen_batch.meta_info
        )

        return new_batch


    def gather_rollout_data(
            self,
            total_batch_list: List[List[Dict]],
            episode_rewards: np.ndarray,
            episode_lengths: np.ndarray,
            success: Dict[str, np.ndarray],
            traj_uid: np.ndarray,
            tool_callings: np.ndarray,
            ) -> DataProto:
        """
        Collect and organize trajectory data, handling batch size adjustments to meet parallel training requirements.
        
        Parameters:
            total_batch_list (List[List[Dict]): List of trajectory data for each environment
            episode_rewards (np.ndarray): Total rewards for each environment
            episode_lengths (np.ndarray): Total steps for each environment
            success (Dict[str, np.ndarray]): Success samples for each environment
            traj_uid (np.ndarray): Trajectory unique identifiers
            tool_callings (np.ndarray): Number of tool callings for each environment
        Returns:
            DataProto: Collected and organized trajectory data
        """
        batch_size = len(total_batch_list)

        success_rate = {}
        for key, value in success.items():
            success_rate[key] = np.mean(value)
        
        effective_batch = []
        for bs in range(batch_size):
            # sum the rewards for each data in total_batch_list[bs]
            for data in total_batch_list[bs]:
                assert traj_uid[bs] == data['traj_uid'], "data is not from the same trajectory"
                if data['active_masks']:
                    # episode_rewards
                    data['episode_rewards'] = episode_rewards[bs]
                    # episode_lengths
                    data['episode_lengths'] = episode_lengths[bs]
                    # tool_callings
                    data['tool_callings'] = tool_callings[bs]
                    # success_rate
                    for key, value in success_rate.items():
                        data[key] = value

                    effective_batch.append(data)
            
        # Pad tensors to uniform sizes before collating (different steps may
        # have different sequence lengths when obs tokens are appended)
        if effective_batch:
            tensor_max_sizes = {}
            for data in effective_batch:
                for key, val in data.items():
                    if isinstance(val, torch.Tensor) and val.dim() >= 1:
                        cur_max = tensor_max_sizes.get(key, 0)
                        tensor_max_sizes[key] = max(cur_max, val.shape[0])
            pad_value_map = {'input_ids': self.tokenizer.pad_token_id, 'responses': self.tokenizer.pad_token_id}
            for data in effective_batch:
                for key, val in data.items():
                    if isinstance(val, torch.Tensor) and val.dim() >= 1:
                        target_len = tensor_max_sizes[key]
                        if val.shape[0] < target_len:
                            pad_val = pad_value_map.get(key, 0)
                            data[key] = torch.nn.functional.pad(val, (0, target_len - val.shape[0]), value=pad_val)

        # Convert trajectory data to DataProto format
        gen_batch_output = DataProto.from_single_dict(
            data=collate_fn(effective_batch)
        )
        return gen_batch_output

    def vanilla_multi_turn_loop(
            self,
            gen_batch: DataProto, 
            actor_rollout_wg,
            envs: EnvironmentManagerBase,
            is_train: bool = True,
            ) -> DataProto:
        """
        Collects trajectories through parallel agent-environment agent_loop.
        Parameters:
            gen_batch (DataProto): Initial batch with prompts to start the agent_loop
            actor_rollout_wg (WorkerGroup): Worker group containing the actor model for policy decisions
            envs (EnvironmentManagerBase): Environment manager containing parallel environment instances
        
        Returns:
            total_batch_list (List[Dict]): List of trajectory data for each environment
            episode_rewards (np.ndarray): Total rewards for each environment
            episode_lengths (np.ndarray): Total steps for each environment
            success (Dict[str, np.ndarray]): Success samples for each environment
            traj_uid (np.ndarray): Trajectory unique identifiers
        """

        batch_size = len(gen_batch.batch)

        # Initial observations from the environment
        obs, infos = envs.reset(kwargs=gen_batch.non_tensor_batch.pop('env_kwargs', None))

        lenght_obs = len(obs['text']) if obs['text'] is not None else len(obs['image'])
        assert len(gen_batch.batch) == lenght_obs, f"gen_batch size {len(gen_batch.batch)} does not match obs size {lenght_obs}"
        
        if self.config.env.rollout.n > 0: # env grouping
            uid_batch = []
            for i in range(batch_size):
                if i % self.config.env.rollout.n == 0:
                    uid = str(uuid.uuid4())
                uid_batch.append(uid)
            uid_batch = np.array(uid_batch, dtype=object)
        else: # no env grouping, set all to the same uid
            uid = str(uuid.uuid4())
            uid_batch = np.array([uid for _ in range(len(gen_batch.batch))], dtype=object)
        is_done = np.zeros(batch_size, dtype=bool)
        traj_uid = np.array([str(uuid.uuid4()) for _ in range(batch_size)], dtype=object)
        total_batch_list = [[] for _ in range(batch_size)]
        total_infos = [[] for _ in range(batch_size)]
        episode_lengths = np.zeros(batch_size, dtype=np.float32)
        episode_rewards = np.zeros(batch_size, dtype=np.float32)
        tool_callings = np.zeros(batch_size, dtype=np.float32)
        # Trajectory collection loop
        for _step in range(self.config.env.max_steps):
            active_masks = np.logical_not(is_done)

            batch = self.preprocess_batch(gen_batch=gen_batch, obs=obs)

            batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
            non_tensor_batch_keys_to_pop = ["raw_prompt_ids"]
            if "multi_modal_data" in batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("multi_modal_data")
            if "raw_prompt" in batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("raw_prompt")
            if "tools_kwargs" in batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("tools_kwargs")
            batch_input = batch.pop(
                batch_keys=batch_keys_to_pop,
                non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
            )

            batch_input.meta_info = gen_batch.meta_info

            # pad to be divisible by dp_size
            batch_input_padded, pad_size = pad_dataproto_to_divisor(batch_input, actor_rollout_wg.world_size)
            batch_output_padded = actor_rollout_wg.generate_sequences(batch_input_padded)
            # # unpad
            batch_output = unpad_dataproto(batch_output_padded, pad_size=pad_size)

            batch.non_tensor_batch['uid'] = uid_batch
            batch.non_tensor_batch['traj_uid'] = traj_uid

            batch = batch.union(batch_output)
            
            text_actions = self.tokenizer.batch_decode(batch.batch['responses'], skip_special_tokens=True)
            
            next_obs, rewards, dones, infos = envs.step(text_actions)

            if not is_train:
                next_obs_text = next_obs.get('text', None)
                next_anchor_obs = next_obs.get('anchor', None)
                batch.non_tensor_batch['next_obs_text'] = np.array(
                    next_obs_text if next_obs_text is not None else [None] * batch_size, dtype=object
                )
                batch.non_tensor_batch['next_anchor_obs'] = np.array(
                    next_anchor_obs if next_anchor_obs is not None else [None] * batch_size, dtype=object
                )
                batch.non_tensor_batch['done'] = np.array(dones, dtype=object)

            # Append next_obs to response for world model loss (training only)
            if is_train and self.config.actor_rollout_ref.actor.get('use_world_model_loss', False):
                wm_append_keep = self._compute_wm_append_keep_mask(batch, next_obs)
                obs_mode = self.config.actor_rollout_ref.actor.get('world_model_obs_mode', 'v7')
                if obs_mode == 'user_append':
                    batch = self._append_obs_as_user_turn(batch, next_obs, wm_append_keep=wm_append_keep)
                elif obs_mode == 'llm_predict':
                    batch = self._append_obs_as_llm_predict(batch, next_obs, wm_append_keep=wm_append_keep)
                else:  # 'v7' or default
                    # batch = self._append_obs_to_response(batch, next_obs)
                    raise Exception(f"Wrong obs mode {obs_mode}")

            if len(rewards.shape) == 2:
                rewards = rewards.squeeze(1)
            if len(dones.shape) == 2:
                # dones is numpy, delete a dimension
                dones = dones.squeeze(1)

            if 'is_action_valid' in infos[0]:
                batch.non_tensor_batch['is_action_valid'] = np.array([info['is_action_valid'] for info in infos], dtype=bool)
            else:
                batch.non_tensor_batch['is_action_valid'] = np.ones(batch_size, dtype=bool)

            if 'tool_calling' in infos[0]:
                tool_callings[active_masks] += np.array([info['tool_calling'] for info in infos], dtype=np.float32)[active_masks]
            # Create reward tensor, only assign rewards for active environments
            # episode_rewards += torch_to_numpy(rewards) * torch_to_numpy(active_masks)
            episode_rewards[active_masks] += torch_to_numpy(rewards)[active_masks]
            episode_lengths[active_masks] += 1

            assert len(rewards) == batch_size, f"env should return rewards for all environments, got {len(rewards)} rewards for {batch_size} environments"
            batch.non_tensor_batch['rewards'] = torch_to_numpy(rewards, is_object=True)
            batch.non_tensor_batch['active_masks'] = torch_to_numpy(active_masks, is_object=True)
            batch.non_tensor_batch['step_idx'] = np.full(batch_size, _step, dtype=object)
            
            # Update episode lengths for active environments
            batch_list: list[dict] = to_list_of_dict(batch)

            for i in range(batch_size):
                total_batch_list[i].append(batch_list[i])
                total_infos[i].append(infos[i])

            # Update done states
            is_done = np.logical_or(is_done, dones)
                
            # Update observations for next step
            obs = next_obs

            # Break if all environments are done
            if is_done.all():
                break
        
        success: Dict[str, np.ndarray] = envs.success_evaluator(
                    total_infos=total_infos,
                    total_batch_list=total_batch_list,
                    episode_rewards=episode_rewards, 
                    episode_lengths=episode_lengths,
                    )
        
        return total_batch_list, episode_rewards, episode_lengths, success, traj_uid, tool_callings
    
    def dynamic_multi_turn_loop(
            self,
            gen_batch: DataProto, 
            actor_rollout_wg, 
            envs: EnvironmentManagerBase,
            ) -> DataProto:
        """
        Conduct dynamic rollouts until a target batch size is met. 
        Keeps sampling until the desired number of effective trajectories is collected.
        Adopted from DAPO (https://arxiv.org/abs/2503.14476)

        Args:
            gen_batch (DataProto): Initial batch for rollout.
            actor_rollout_wg: Actor model workers for generating responses.
            envs (EnvironmentManagerBase): Environment manager instance.

        Returns:
            total_batch_list (List[Dict]): Complete set of rollout steps.
            total_episode_rewards (np.ndarray): Accumulated rewards.
            total_episode_lengths (np.ndarray): Lengths per episode.
            total_success (Dict[str, np.ndarray]): Success metrics.
            total_traj_uid (np.ndarray): Trajectory IDs.
        """
        total_batch_list = []
        total_episode_rewards = []
        total_episode_lengths = []
        total_success = []
        total_traj_uid = []
        total_tool_callings = []
        try_count: int = 0
        max_try_count = self.config.algorithm.filter_groups.max_num_gen_batches

        while len(total_batch_list) < self.config.data.train_batch_size * self.config.env.rollout.n and try_count < max_try_count:

            if len(total_batch_list) > 0:
                print(f"valid num={len(total_batch_list)} < target num={self.config.data.train_batch_size * self.config.env.rollout.n}. Keep generating... ({try_count}/{max_try_count})")
            try_count += 1

            batch_list, episode_rewards, episode_lengths, success, traj_uid, tool_callings = self.vanilla_multi_turn_loop(
                gen_batch=gen_batch,
                actor_rollout_wg=actor_rollout_wg,
                envs=envs,
            )
            batch_list, episode_rewards, episode_lengths, success, traj_uid, tool_callings = filter_group_data(batch_list=batch_list, 
                                                                                                episode_rewards=episode_rewards, 
                                                                                                episode_lengths=episode_lengths, 
                                                                                                success=success, 
                                                                                                traj_uid=traj_uid, 
                                                                                                tool_callings=tool_callings, 
                                                                                                config=self.config,
                                                                                                last_try=(try_count == max_try_count),
                                                                                                )
            
            total_batch_list += batch_list
            total_episode_rewards.append(episode_rewards)
            total_episode_lengths.append(episode_lengths)
            total_success.append(success)
            total_traj_uid.append(traj_uid)
            total_tool_callings.append(tool_callings)

        total_episode_rewards = np.concatenate(total_episode_rewards, axis=0)
        total_episode_lengths = np.concatenate(total_episode_lengths, axis=0)
        total_success = {key: np.concatenate([success[key] for success in total_success], axis=0) for key in total_success[0].keys()}
        total_traj_uid = np.concatenate(total_traj_uid, axis=0)
        total_tool_callings = np.concatenate(total_tool_callings, axis=0)

        return total_batch_list, total_episode_rewards, total_episode_lengths, total_success, total_traj_uid, total_tool_callings

    def multi_turn_loop(
            self,
            gen_batch: DataProto, 
            actor_rollout_wg, 
            envs: EnvironmentManagerBase,
            is_train: bool = True,
            ) -> DataProto:
        """
        Select and run the appropriate rollout loop (dynamic or vanilla).

        Args:
            gen_batch (DataProto): Initial prompt batch.
            actor_rollout_wg: Actor model workers.
            envs (EnvironmentManagerBase): Environment manager for interaction.
            is_train (bool): Whether in training mode (affects dynamic sampling).

        Returns:
            DataProto: Final collected trajectory data with metadata.
        """
        if is_train:
            gen_batch = gen_batch.repeat(repeat_times=self.config.env.rollout.n, interleave=True)
            
        # Initial observations from the environment
        if self.config.algorithm.filter_groups.enable and is_train:
            # Dynamic Sampling (for DAPO and Dynamic GiGPO)
            total_batch_list, total_episode_rewards, total_episode_lengths, total_success, total_traj_uid, totoal_tool_callings = \
                self.dynamic_multi_turn_loop(
                gen_batch=gen_batch,
                actor_rollout_wg=actor_rollout_wg,
                envs=envs,
            )
        else:
            # Vanilla Sampling
            total_batch_list, total_episode_rewards, total_episode_lengths, total_success, total_traj_uid, totoal_tool_callings = \
                self.vanilla_multi_turn_loop(
                gen_batch=gen_batch,
                actor_rollout_wg=actor_rollout_wg,
                envs=envs,
                is_train=is_train,
            )
        assert len(total_batch_list) == len(total_episode_rewards)
        assert len(total_batch_list) == len(total_episode_lengths)
        assert len(total_batch_list) == len(total_traj_uid)
        assert len(total_batch_list) == len(totoal_tool_callings)
        

        # Create trajectory data
        gen_batch_output: DataProto = self.gather_rollout_data(
            total_batch_list=total_batch_list,
            episode_rewards=total_episode_rewards,
            episode_lengths=total_episode_lengths,
            success=total_success,
            traj_uid=total_traj_uid,
            tool_callings=totoal_tool_callings,
        )
        
        return gen_batch_output
