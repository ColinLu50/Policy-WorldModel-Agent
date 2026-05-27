"""
Generate ALFWorld demo trajectories using a trained checkpoint.
Used for WMv2 world model loss - provides format calibration demos.

Usage:
    conda activate verl-agent
    CUDA_VISIBLE_DEVICES=0 python -m agent_system.environments.env_package.alfworld.generate_demo_trajectories \
        --model_path checkpoints/verl_agent_alfworld/gigpo_qwen2.5_1.5b_step200 \
        --num_episodes 50 --max_steps 30 --seed_start 10
"""

import os
import json
import random
import argparse
import re

import yaml


def load_config(config_path):
    with open(config_path) as f:
        return yaml.safe_load(f)


TASK_TYPES_MAP = {
    "pick_and_place_simple": "pick_and_place",
    "look_at_obj_in_light": "look_at_obj_in_light",
    "pick_clean_then_place_in_recep": "pick_clean_then_place_in_recep",
    "pick_heat_then_place_in_recep": "pick_heat_then_place_in_recep",
    "pick_cool_then_place_in_recep": "pick_cool_then_place_in_recep",
    "pick_two_obj_and_place": "pick_two_obj_and_place",
}


def detect_task_type(gamefile: str) -> str:
    for key, value in TASK_TYPES_MAP.items():
        if key in gamefile:
            return value
    return "unknown"


def extract_task_description(obs: str) -> str:
    marker = "Your task is to: "
    idx = obs.find(marker)
    if idx != -1:
        return obs[idx + len(marker):].strip()
    return ""


def parse_action(text: str):
    """Extract action from <action>...</action> tags."""
    text_lower = text.lower()
    start_tag = "<action>"
    end_tag = "</action>"
    start_idx = text_lower.find(start_tag)
    end_idx = text_lower.find(end_tag)
    if start_idx != -1 and end_idx != -1:
        return text[start_idx + len(start_tag):end_idx].strip()
    return None


def build_prompt(obs_text, admissible, task_description=None, history=None):
    """Build prompt matching env_manager.build_text_obs logic."""
    from agent_system.environments.prompts.alfworld import (
        ALFWORLD_TEMPLATE_NO_HIS, ALFWORLD_TEMPLATE
    )

    reformatted = "\n ".join(f"'{s}'" for s in admissible if s != 'help')

    if history and len(history) > 0:
        history_length = min(len(history), 3)
        recent = history[-history_length:]
        action_history = ""
        for h in recent:
            action_history += f"\nObservation: {h['obs']}\nAction: {h['action']}"

        prompt = ALFWORLD_TEMPLATE.format(
            task_description=task_description,
            step_count=len(history),
            history_length=history_length,
            action_history=action_history,
            current_step=len(history) + 1,
            current_observation=obs_text,
            admissible_actions=reformatted
        )
    else:
        prompt = ALFWORLD_TEMPLATE_NO_HIS.format(
            current_observation=obs_text,
            admissible_actions=reformatted
        )

    return prompt


def collect_trajectories(config_path, model_path, num_episodes, max_steps,
                         seed_start, only_successful, temperature):
    from agent_system.environments.env_package.alfworld.alfworld.agents.environment import get_environment
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer

    # Load model
    print(f"Loading model from {model_path}...")
    llm = LLM(model=model_path, tensor_parallel_size=1, gpu_memory_utilization=0.8)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    sampling_params = SamplingParams(temperature=temperature, max_tokens=512)

    # Load env
    config = load_config(config_path)
    env_type = config['env']['type']
    base_env = get_environment(env_type)(config, train_eval='train')
    env = base_env.init_env(batch_size=1)

    trajectories = []
    task_type_counts = {}
    success_count = 0

    for episode in range(num_episodes):
        seed = seed_start + episode
        env.seed(seed)

        try:
            obs, infos = env.reset()
        except Exception as e:
            print(f"[Episode {episode}] Reset failed: {e}")
            continue

        obs_text = obs[0]
        gamefile = infos["extra.gamefile"][0]
        task_type = detect_task_type(str(gamefile))
        task_description = extract_task_description(obs_text)
        admissible = infos["admissible_commands"][0]

        interactions = []
        history = []
        initial_observation = obs_text
        done = False
        won = False

        for step in range(max_steps):
            valid_actions = [a for a in admissible if a != 'help']
            if not valid_actions:
                break

            # Build prompt and generate
            prompt = build_prompt(obs_text, admissible, task_description, history)
            messages = [{"role": "user", "content": prompt}]
            text_input = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            outputs = llm.generate([text_input], sampling_params)
            response = outputs[0].outputs[0].text

            # Parse action
            parsed = parse_action(response)
            if parsed and parsed.lower() in [a.lower() for a in valid_actions]:
                action = parsed
            elif parsed:
                # Fuzzy match: find closest admissible action
                parsed_lower = parsed.lower()
                matched = [a for a in valid_actions if a.lower() == parsed_lower]
                action = matched[0] if matched else random.choice(valid_actions)
            else:
                action = random.choice(valid_actions)

            try:
                obs, scores, dones, infos = env.step([action])
            except Exception as e:
                print(f"[Episode {episode}, Step {step}] Step failed: {e}")
                break

            obs_text = obs[0]
            done = dones[0]
            admissible = infos["admissible_commands"][0]
            won = infos.get("won", [False])[0]

            interactions.append({
                "action": action,
                "observation": obs_text,
            })
            history.append({"obs": obs_text, "action": action})

            if done:
                break

        is_success = done and won
        if is_success:
            success_count += 1

        if only_successful and not is_success:
            print(f"[Episode {episode}] Failed ({len(interactions)} steps), task_type={task_type}, skipping")
            continue

        if len(interactions) >= 3:
            trajectory = {
                "task_type": task_type,
                "task_description": task_description,
                "initial_observation": initial_observation,
                "interactions": interactions,
                "success": is_success,
            }
            trajectories.append(trajectory)
            task_type_counts[task_type] = task_type_counts.get(task_type, 0) + 1
            print(f"[Episode {episode}] {'SUCCESS' if is_success else 'FAIL'} {len(interactions)} steps, task_type={task_type}")

    print(f"\nTotal trajectories: {len(trajectories)}, Successful: {success_count}/{num_episodes}")
    print(f"Task type distribution: {task_type_counts}")
    return trajectories


def main():
    parser = argparse.ArgumentParser(description="Generate ALFWorld demo trajectories")
    parser.add_argument("--model_path", type=str,
                        default="checkpoints/verl_agent_alfworld/gigpo_qwen2.5_1.5b_step200",
                        help="Path to merged HF checkpoint")
    parser.add_argument("--num_episodes", type=int, default=50)
    parser.add_argument("--max_steps", type=int, default=30)
    parser.add_argument("--seed_start", type=int, default=10)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--only_successful", action="store_true", default=True,
                        help="Only keep successful trajectories")
    parser.add_argument("--keep_all", action="store_true", default=False,
                        help="Keep all trajectories including failed ones")
    parser.add_argument("--temperature", type=float, default=0.4)
    args = parser.parse_args()

    if args.keep_all:
        args.only_successful = False

    config_path = os.path.join(os.path.dirname(__file__), "configs/config_tw.yaml")

    if args.output is None:
        args.output = os.path.join(os.path.dirname(__file__), "demo_trajectories.json")

    if "ALFWORLD_DATA" not in os.environ:
        os.environ["ALFWORLD_DATA"] = os.path.expanduser("~/.cache/alfworld")

    print(f"Model: {args.model_path}")
    print(f"Config: {config_path}")
    print(f"Output: {args.output}")
    print(f"Episodes: {args.num_episodes}, Max steps: {args.max_steps}, Seed start: {args.seed_start}")
    print(f"Only successful: {args.only_successful}, Temperature: {args.temperature}")

    trajectories = collect_trajectories(
        config_path=config_path,
        model_path=args.model_path,
        num_episodes=args.num_episodes,
        max_steps=args.max_steps,
        seed_start=args.seed_start,
        only_successful=args.only_successful,
        temperature=args.temperature,
    )

    with open(args.output, 'w') as f:
        json.dump(trajectories, f, indent=2, ensure_ascii=False)

    print(f"\nSaved {len(trajectories)} trajectories to {args.output}")


if __name__ == "__main__":
    main()
