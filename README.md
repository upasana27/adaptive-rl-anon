# NestRL: A Nested Training Regime for Mutual Adaptation in Human-AI Teaming

This repository contains the codebase for **NestRL**, a framework for training adaptive RL agents that can cooperate with diverse and previously unseen partners in real time. NestRL uses a nested training regime with context-aware policy adaptation, enabling agents to infer partner behavior from interaction history and adapt their strategy accordingly.

The framework is evaluated across three cooperative multi-agent domains and includes a web-based platform for human-AI user studies.

---

## Table of Contents

- [Overview](#overview)
- [Environments](#environments)
- [Installation](#installation)
- [Training](#training)
- [Evaluation](#evaluation)
- [User Study Web Application](#user-study-web-application)
- [Code Structure](#code-structure)
- [Baselines](#baselines)
- [Acknowledgements](#acknowledgements)

---

## Overview

In cooperative multi-agent settings, an agent must adapt to partners with unknown and potentially diverse strategies. NestRL addresses this by:

1. **Context Encoding**: An encoder network processes interaction history (observations, actions, rewards) to produce a latent representation of the partner's behavior.
2. **Latent-Conditioned Policy**: The agent's policy is conditioned on this latent context, enabling strategy adaptation without explicit partner modeling.
3. **Nested Training**: A pool of diverse training partners is used in a nested loop — the outer loop samples partners, and the inner loop trains the adaptive policy with accumulated interaction context.
4. **Auxiliary Objectives**: Optional auxiliary losses (policy classification, transition prediction, peer action/observation prediction) provide additional learning signals for improved context representation.

---

## Environments

NestRL is evaluated on three cooperative environments:

| Environment | Description | Observation | Action Space |
|---|---|---|---|
| **Kuhn Poker** | A simplified poker game requiring opponent modeling under imperfect information. | Card + betting history | Discrete (pass/bet) |
| **Predator-Prey (MPE)** | Multi-agent particle environment where predators must coordinate to catch prey. | Partial observations with limited radius | Continuous (movement) |
| **Overcooked** | A cooperative cooking game where two agents must coordinate to prepare and deliver recipes. | Grid-based visual observations | Discrete (move/interact) |

---

## Installation

### Prerequisites
- Python 3.8
- CUDA 11.3 (for GPU training)
- Conda

### Setup

```bash
# Create and activate conda environment
conda create -n nestrl python=3.8 setuptools=65.6.3
conda activate nestrl

# Install PyTorch
conda install pytorch==1.12.1 torchvision==0.13.1 torchaudio==0.12.1 cudatoolkit=11.3 -c pytorch

# Install dependencies
conda install scikit-learn==1.0.2 -c conda-forge
pip install pip==23.0.1
pip install wheel==0.38.4 PettingZoo==1.9.0 pygame==2.0.1 wandb==0.14.0 tqdm==4.65.0 stable-baselines3==1.7.0 seaborn==0.13.0 pyglet==1.5.27

# Install environment packages
cd environment/overcooked/gym_cooking/rebar
pip install -e .
cd ../..
pip install -e .
cd ../..
```

Alternatively, use the provided environment file:

```bash
conda env create -f environment.yml
conda activate nestrl
```

---

## Training

Training is launched via `train_.py`. Pre-configured scripts for each environment and method are provided in the `scripts/` directory.

### NestRL (Our Method)

```bash
# Kuhn Poker
bash scripts/kuhn_poker/pace.sh <seed>

# Predator-Prey
bash scripts/predator_prey/pace.sh <seed>

# Overcooked
bash scripts/overcooked/pace.sh
```

### Key Training Arguments

| Argument | Description |
|---|---|
| `--env-name` | Environment: `KuhnPoker`, `MPE`, or `Overcooked` |
| `--latent-training` | Enable context-conditioned latent policy |
| `--e2e-obj` | End-to-end training of encoder + policy |
| `--encoder-base` | Encoder architecture: `mlp` or `tf` (transformer) |
| `--latent-dim` | Dimensionality of the latent context vector |
| `--history-size` | Number of episodes of interaction history to use |
| `--train-pool-size` | Number of diverse training partners |
| `--eval-pool-size` | Number of held-out evaluation partners |
| `--rule-based-opponents` | Number of rule-based partners in the pool |
| `--num-env-steps` | Total environment steps for training |
| `--auxiliary-policy-cls-coef` | Coefficient for policy classification auxiliary loss |
| `--policy-cls-reward-coef` | Coefficient for intrinsic policy classification reward |
| `--use-meta-episode` | Enable meta-episode structure for context accumulation |
| `--seed` | Random seed |

### Logging

Training logs are recorded via [Weights & Biases](https://wandb.ai/). Set your W&B username with `--wandb-user-name`.

---

## Evaluation

Evaluate trained checkpoints on held-out partner pools:

```bash
python online_test_.py \
  --policy-dir <path_to_checkpoint_dir> \
  --log-dir <output_log_dir> \
  --env-name <environment> \
  --history-size <context_length> \
  --test-episodes <num_episodes> \
  --seed <seed>
```

---

## User Study Web Application

The `webapp/` directory contains a Flask-based web application for conducting human-AI teaming user studies in the Overcooked environment.

### Features
- Real-time cooperative gameplay between a human and an AI agent
- Multiple experimental conditions (different AI agent types)
- NASA-TLX workload assessment
- Post-game questionnaires
- Session logging and interaction recording

### Running the Web App

```bash
cd webapp
pip install -r requirements.txt
python app.py
```

See [webapp/README.md](webapp/README.md) for detailed setup and deployment instructions.

---

## Code Structure

```
├── train_.py                 # Main training entry point
├── evaluation_.py            # Evaluation utilities
├── online_test_.py           # Online evaluation of trained checkpoints
├── vqvae_functions.py        # VQ-VAE utilities for discrete latent spaces
│
├── learning/                 # Core learning algorithms
│   ├── arguments.py          # Command-line argument definitions
│   ├── model.py              # LatentPolicy model (encoder + actor-critic)
│   ├── storage_.py           # Rollout & history storage buffers
│   ├── envs.py               # Environment wrappers
│   ├── distributions.py      # Action distributions
│   ├── utils.py              # Training utilities
│   └── algo/
│       ├── ppo_.py           # PPO algorithm implementation
│       ├── a2c_acktr.py      # A2C / ACKTR algorithms
│       └── kfac.py           # K-FAC optimizer
│
├── environment/              # Environment implementations
│   ├── policy_common.py      # Shared policy utilities
│   ├── kuhn_poker/           # Kuhn Poker environment
│   ├── mpe/                  # Multi-agent Particle Environment
│   └── overcooked/           # Overcooked cooking environment
│       ├── gym_cooking/      # Core game engine
│       └── config/           # Environment configurations
│
├── scripts/                  # Training launch scripts
│   ├── kuhn_poker/           # Scripts for Kuhn Poker experiments
│   ├── predator_prey/        # Scripts for Predator-Prey experiments
│   └── overcooked/           # Scripts for Overcooked experiments
│
├── baselines/                # Baseline implementations
│   └── GSCU/                 # GSCU baseline (separate codebase)
│
├── webapp/                   # Human-AI user study web application
│   ├── app.py                # Flask server
│   ├── env_wrapper.py        # Environment wrapper for web interface
│   ├── models.py             # AI model loading and inference
│   ├── templates/            # HTML templates
│   └── static/               # CSS, JS, and assets
│
└── logs/                     # Training logs and checkpoints
```

---

## Baselines

The following baselines are implemented and can be trained using the corresponding scripts in `scripts/`:

| Method | Script | Description |
|---|---|---|
| **Generalist** | `generalist.sh` | RNN-based policy trained jointly across all partners without explicit adaptation |
| **LIAM** | `liam.sh` | Latent Inference for Agent Modeling — uses peer trajectory prediction |
| **LIAM-X** | `liamx.sh` | Extended LIAM variant |
| **LILI** | `lili.sh` | Latent-space policy with transition prediction auxiliary loss |
| **GSCU** | `baselines/GSCU/` | Generating Specialized Cooperative Units (separate codebase) |

---

## Acknowledgements

This repository builds upon the following open-source projects:

- **PPO**: [pytorch-a2c-ppo-acktr-gail](https://github.com/ikostrikov/pytorch-a2c-ppo-acktr-gail)
- **GSCU**: [GSCU](https://github.com/YeTianJHU/GSCU)
- **Overcooked**: [marl-lipo](https://github.com/51616/marl-lipo)
- **MPE**: [multiagent-particle-envs](https://github.com/openai/multiagent-particle-envs)
