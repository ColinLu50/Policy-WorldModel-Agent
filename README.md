<div align="center">

# PaW: Policy and World Modeling Co-Training for Language Agents

**Ning Lu\*** · **Baijiong Lin\*** · **Shengcai Liu†** · Jiahao Wu · Haoze Lv · Yanbin Wei · Lingting Zhu · Shengju Qian · Xin Wang · Ying-Cong Chen · Qi Wang · Ke Tang

<sub>\* Equal contribution · † Corresponding author</sub>

[![Paper](https://img.shields.io/badge/arXiv-2606.02388-b31b1b.svg)](https://arxiv.org/abs/2606.02388)
[![alphaXiv](https://img.shields.io/badge/alphaXiv-discuss-blue.svg)](https://www.alphaxiv.org/abs/2606.02388)
[![Code](https://img.shields.io/badge/GitHub-code-black.svg)](https://github.com/ColinLu50/Policy-WorldModel-Agent)


PaW reuses on-policy agent rollouts to jointly train action selection and next-observation prediction in the same language model, without adding a simulator or changing inference.

</div>

<p align="center">
  <img src="assets/figure1.png" width="100%" alt="Comparison of world modeling paradigms for language agents">
</p>

## Highlights

- **Co-training from on-policy rollouts.** PaW learns policies and environment dynamics with the same model and rollout data.
- **Noise-aware world modeling.** Transition selection, clipped MAE, and reward-adaptive balancing stabilize observation prediction.
- **No extra inference cost.** The trained model is deployed as a standard language-agent policy.

## Method

<p align="center">
  <img src="assets/method_figure.png" width="100%" alt="Overview of PaW">
</p>

PaW jointly optimizes policy learning and next-observation prediction in the same model:

```math
\mathcal{L}_{\mathrm{PaW}}(\theta) = \mathcal{L}_{\mathrm{RL}}(\theta) + \lambda_{\mathrm{WM}}\mathcal{L}_{\mathrm{WM}}(\theta).
```

For an observation containing $N$ tokens, PaW computes the auxiliary objective with clipped mean absolute error (CMAE):

```math
\mathcal{L}_{\mathrm{WM}}^{\mathrm{CMAE}} = \frac{1}{N}\sum_{i=1}^{N}(1-p_i)\,\mathbf{1}[p_i \leq \rho].
```

where $p_i$ is the predicted probability of the $i$-th observation token and $\rho=0.2$. The denominator includes all observation tokens. By default, PaW deduplicates transitions, retains the top $75\%$ by action uncertainty, and adjusts the auxiliary weight using rollout-group reward.

## Results

ALFWorld reports average success rate; WebShop reports success rate. All values below are percentages from the paper.

| Model | Method | ALFWorld | WebShop |
|---|---|---:|---:|
| Qwen2.5-1.5B-Instruct | GRPO | 70.0 | 60.6 |
| Qwen2.5-1.5B-Instruct | GRPO w/ PaW | **77.9** | **68.6** |
| Qwen2.5-1.5B-Instruct | GiGPO | 87.6 | 66.2 |
| Qwen2.5-1.5B-Instruct | GiGPO w/ PaW | **90.4** | **75.3** |
| Qwen2.5-7B-Instruct | GRPO | 77.6 | 66.5 |
| Qwen2.5-7B-Instruct | GRPO w/ PaW | **80.6** | **70.5** |
| Qwen2.5-7B-Instruct | GiGPO | 90.8 | 73.8 |
| Qwen2.5-7B-Instruct | GiGPO w/ PaW | **91.8** | **76.7** |

On seven search-augmented QA benchmarks, PaW improves the average score for both model scales and both RL algorithms.

| Model | Method | Average score |
|---|---|---:|
| Qwen2.5-3B-Instruct | GRPO | 43.9 |
| Qwen2.5-3B-Instruct | GRPO w/ PaW | **44.8** |
| Qwen2.5-3B-Instruct | GiGPO | 41.2 |
| Qwen2.5-3B-Instruct | GiGPO w/ PaW | **44.2** |
| Qwen2.5-7B-Instruct | GRPO | 47.9 |
| Qwen2.5-7B-Instruct | GRPO w/ PaW | **48.8** |
| Qwen2.5-7B-Instruct | GiGPO | 45.8 |
| Qwen2.5-7B-Instruct | GiGPO w/ PaW | **47.5** |

PaW adds approximately **2.1%** wall-clock time and **2.4%** peak GPU memory in the ALFWorld/Qwen2.5-1.5B profiling setting reported in the paper.

## Installation

### Conda

```bash
conda create -n paw python=3.12 -y
conda activate paw

pip install vllm==0.11.0
pip install flash-attn==2.7.4.post1 --no-build-isolation --no-cache-dir
pip install -e .
```

### Docker

The repository includes a self-contained image for the main runtime, WebShop workers, and the Search retriever:

```bash
docker build -f docker/Dockerfile.verl-agent-v3 -t paw:latest .
```

## Environment Setup

### ALFWorld

```bash
pip install gymnasium==0.29.1 stable-baselines3==2.6.0 alfworld
alfworld-download -f
```

### WebShop

WebShop uses a dedicated Python 3.10 environment for Ray environment workers:

```bash
conda create -n verl-agent-webshop python=3.10 -y
conda activate verl-agent-webshop
cd agent_system/environments/env_package/webshop/webshop
bash setup.sh -d all
```

The WebShop reproduction scripts already select this worker environment through `env.resources_per_worker.runtime_env.conda`.

### Search-augmented QA

Install the search environment package, prepare the dataset, and start the local E5 retrieval server:

```bash
pip install -e agent_system/environments/env_package/search/third_party
pip install gym==0.26.2
python examples/data_preprocess/preprocess_search_r1_dataset.py

bash examples/search/retriever/retrieval_launch.sh > retrieval_server.log
```

The retriever requires its index and corpus under `~/data/searchR1`; see `examples/search/retriever/retrieval_launch.sh` for the expected paths.

## Quick Start

Each script accepts the rollout engine as its first argument (`vllm` by default). Set `MODEL_HUB`, `CUDA_VISIBLE_DEVICES`, and environment paths for your machine before launching.

### GRPO + PaW

```bash
bash examples/grpo_trainer/run_alfworld_paw.sh
bash examples/grpo_trainer/run_webshop_paw.sh
bash examples/grpo_trainer/run_search_paw.sh
```

### GiGPO + PaW

```bash
bash examples/gigpo_trainer/run_alfworld_paw.sh
bash examples/gigpo_trainer/run_webshop_paw.sh
bash examples/gigpo_trainer/run_search_paw.sh
```

The scripts launch in the background and write logs and checkpoints under `outputs/<project>/<experiment>/<timestamp>/`.

## PaW Configuration and Ablations

PaW exposes only the settings needed to reproduce the method and its ablations:

```yaml
actor_rollout_ref:
  actor:
    paw:
      enabled: true
      selection_ratio: 0.75
      loss_type: cmae
      cmae_threshold: 0.2
      loss_coefficient: 1.0
      reward_adaptive: true
```

Common ablations can be run from the command line:

```bash
# Standard cross-entropy observation loss
actor_rollout_ref.actor.paw.loss_type=ce

# Fixed auxiliary coefficient
actor_rollout_ref.actor.paw.reward_adaptive=False

# Selector and CMAE sensitivity
actor_rollout_ref.actor.paw.selection_ratio=0.5
actor_rollout_ref.actor.paw.cmae_threshold=0.1
```

## Repository Structure

```text
Policy-WorldModel-Agent/
├── agent_system/                 # environments, prompts, memory, and multi-turn rollout
├── verl/                         # distributed RL training and the PaW objective
├── gigpo/                        # GiGPO advantage estimation
├── examples/
│   ├── grpo_trainer/             # GRPO baselines and PaW reproduction scripts
│   ├── gigpo_trainer/            # GiGPO baselines and PaW reproduction scripts
│   ├── data_preprocess/          # training-data preparation
│   └── search/                   # local retrieval service
├── assets/
│   ├── figure1.png              # paper Figure 1
│   └── method_figure.png        # PaW overview
└── tests/trainer/ppo/            # RL and PaW unit tests
```

## Citation

If you find PaW useful, please cite:

```bibtex
@misc{lu2026policyworldmodelingcotraining,
  title         = {Policy and World Modeling Co-Training for Language Agents},
  author        = {Ning Lu and Baijiong Lin and Shengcai Liu and Jiahao Wu and Haoze Lv and Yanbin Wei and Lingting Zhu and Shengju Qian and Xin Wang and Ying-Cong Chen and Qi Wang and Ke Tang},
  year          = {2026},
  eprint        = {2606.02388},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2606.02388}
}
```

