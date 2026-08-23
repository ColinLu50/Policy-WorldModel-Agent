from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from agent_system.multi_turn_rollout.rollout_loop import TrajectoryCollector
from gigpo.core_gigpo import episode_norm_reward
from verl.trainer.ppo.core_algos import (
    compute_batch_reward_mean,
    compute_grpo_outcome_advantage,
    compute_paw_reward_coefficient,
    compute_rloo_outcome_advantage,
    compute_world_model_loss,
)


class _Batch:
    def __init__(self, batch):
        self.batch = batch
        self.non_tensor_batch = {}


class _Tokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        return [ord(char) + 10 for char in text]

    def apply_chat_template(self, messages, add_generation_prompt=False, tokenize=False, **kwargs):
        del tokenize, kwargs
        text = "".join(
            f"<{message['role']}>{message['content']}</{message['role']}>"
            for message in messages
        )
        if add_generation_prompt:
            text += "<assistant>"
        return text


def _collector(selection_ratio=0.75, tokenizer=None):
    config = SimpleNamespace(
        actor_rollout_ref=SimpleNamespace(
            actor={"paw": {"enabled": True, "selection_ratio": selection_ratio}}
        ),
        data={"apply_chat_template_kwargs": {}},
    )
    return TrajectoryCollector(config=config, tokenizer=tokenizer or _Tokenizer())


def test_selector_keeps_top_three_of_four_transitions():
    batch = _Batch(
        {
            "responses": torch.tensor([[11, 12], [21, 22], [31, 32], [41, 42]]),
            "input_ids": torch.tensor(
                [[1, 2, 11, 12], [1, 3, 21, 22], [1, 4, 31, 32], [1, 5, 41, 42]]
            ),
            "attention_mask": torch.ones(4, 4, dtype=torch.long),
            "rollout_log_probs": -torch.tensor(
                [[1.0, 1.0], [4.0, 4.0], [2.0, 2.0], [3.0, 3.0]]
            ),
        }
    )

    keep = _collector()._compute_wm_append_keep_mask(
        batch, {"anchor": np.array(["a", "b", "c", "d"], dtype=object)}
    )

    assert keep.tolist() == [False, True, True, True]
    assert batch.non_tensor_batch["wm_selector_kept"].tolist() == keep.tolist()


def test_selector_always_deduplicates_transitions():
    batch = _Batch(
        {
            "responses": torch.tensor([[11, 12], [11, 12], [31, 32]]),
            "input_ids": torch.tensor([[1, 2, 11, 12], [1, 2, 11, 12], [1, 4, 31, 32]]),
            "attention_mask": torch.ones(3, 4, dtype=torch.long),
            "rollout_log_probs": -torch.ones(3, 2),
        }
    )

    keep = _collector(selection_ratio=1.0)._compute_wm_append_keep_mask(
        batch, {"anchor": np.array(["same", "same", "different"], dtype=object)}
    )

    assert keep.tolist() == [True, False, True]
    assert batch.non_tensor_batch["wm_dedup_filter_filtered"].tolist() == [False, True, False]


def test_prediction_serialization_builds_separate_policy_and_world_model_masks():
    batch = _Batch(
        {
            "responses": torch.tensor([[101, 2, 0]]),
            "input_ids": torch.tensor([[50, 51, 101, 2, 0]]),
            "attention_mask": torch.tensor([[1, 1, 1, 1, 0]]),
            "position_ids": torch.tensor([[0, 1, 2, 3, 0]]),
            "rollout_log_probs": torch.tensor([[-0.2, -0.1, -1.0]]),
        }
    )

    output = _collector()._append_observation_prediction(
        batch,
        {"anchor": np.array(["next room"], dtype=object)},
        wm_append_keep=torch.tensor([True]),
    )

    exclusion_mask = output.batch["wm_obs_mask_resp"]
    prediction_mask = output.batch["wm_loss_mask_resp"]
    assert prediction_mask.sum() > 0
    assert exclusion_mask.sum() > prediction_mask.sum()
    assert torch.all(prediction_mask <= exclusion_mask)

    response_attention = output.batch["attention_mask"][:, -output.batch["responses"].size(1):]
    policy_mask = response_attention.float() * (1.0 - exclusion_mask)
    assert policy_mask.sum().item() == 2


def test_cmae_uses_full_observation_denominator():
    probabilities = torch.tensor([[0.1, 0.5, 0.9, 0.9]])
    world_model_mask = torch.tensor([[0.0, 1.0, 1.0, 0.0]])

    loss = compute_world_model_loss(
        probabilities.log(),
        world_model_mask,
        loss_type="cmae",
        cmae_threshold=0.2,
    )

    assert loss.item() == pytest.approx(0.45)
    scaled = compute_world_model_loss(
        probabilities.log(),
        world_model_mask,
        loss_type="cmae",
        cmae_threshold=0.2,
        per_row_coef=torch.tensor([0.5]),
    )
    assert scaled.item() == pytest.approx(0.225)


def test_cross_entropy_ablation():
    probabilities = torch.tensor([[0.1, 0.5, 0.9]])
    world_model_mask = torch.tensor([[0.0, 1.0, 1.0]])

    loss = compute_world_model_loss(
        probabilities.log(),
        world_model_mask,
        loss_type="ce",
    )

    expected = (-torch.log(torch.tensor(0.1)) - torch.log(torch.tensor(0.5))) / 2
    assert loss.item() == pytest.approx(expected.item())


def test_normalized_reward_coefficient():
    group_mean = torch.tensor([0.0, 2.5, 10.0, 12.0])
    coefficient = compute_paw_reward_coefficient(group_mean, reward_max=10.0)
    assert torch.allclose(coefficient, torch.tensor([1.0, 0.75, 0.0, 0.0]))


def test_group_reward_means_for_ppo_grpo_rloo_and_gigpo():
    token_rewards = torch.tensor([[0.0], [1.0], [2.0], [4.0]])
    response_mask = torch.ones_like(token_rewards)
    group_ids = np.array(["a", "a", "b", "b"], dtype=object)
    trajectory_ids = np.array(["a0", "a1", "b0", "b1"], dtype=object)
    expected = torch.tensor([0.5, 0.5, 3.0, 3.0])

    assert torch.allclose(compute_batch_reward_mean(token_rewards), torch.full((4,), 1.75))

    _, _, grpo_mean = compute_grpo_outcome_advantage(
        token_rewards,
        response_mask,
        group_ids,
        trajectory_ids,
        norm_adv_by_std_in_grpo=False,
    )
    assert torch.allclose(grpo_mean, expected)

    _, _, rloo_mean = compute_rloo_outcome_advantage(
        token_rewards,
        response_mask,
        group_ids,
        trajectory_ids,
    )
    assert torch.allclose(rloo_mean, expected)

    _, gigpo_mean = episode_norm_reward(
        token_rewards,
        response_mask,
        group_ids,
        trajectory_ids,
        remove_std=True,
        episode_rewards=np.array([0.0, 1.0, 2.0, 4.0]),
    )
    assert torch.allclose(gigpo_mean, expected)


def test_paw_default_config_smoke():
    repo_root = Path(__file__).resolve().parents[3]
    config = yaml.safe_load((repo_root / "verl/trainer/config/ppo_trainer.yaml").read_text())
    paw = config["actor_rollout_ref"]["actor"]["paw"]

    assert paw == {
        "enabled": False,
        "selection_ratio": 0.75,
        "loss_type": "cmae",
        "cmae_threshold": 0.2,
        "loss_coefficient": 1.0,
        "reward_adaptive": True,
    }