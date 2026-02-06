# Competitive Multi-Agent Reinforcement Learning

A research-ready implementation of competitive multi-agent reinforcement learning (MARL) with support for multiple algorithms and comprehensive evaluation metrics.

## Overview

This project implements competitive multi-agent reinforcement learning where multiple agents compete for control in the same environment with opposing objectives. Unlike cooperative MARL, agents in competitive settings have conflicting goals and must learn to adapt their policies to outperform their opponents.

### Key Features

- **Multiple Algorithms**: DQN and MADDPG implementations for competitive scenarios
- **Custom Environment**: Competitive CartPole where agents have opposing objectives
- **Comprehensive Evaluation**: NashConv, exploitability, social welfare, and other competitive MARL metrics
- **Modern Stack**: Gymnasium, PyTorch 2.x, proper type hints, and structured logging
- **Interactive Demo**: Streamlit-based visualization and analysis tool
- **Reproducible**: Deterministic seeding and comprehensive configuration management

## Safety Notice

**This project is for research and educational purposes only. It is NOT intended for production control of real-world systems. The algorithms and environments are designed for academic study and should not be used to control physical systems, financial trading, or any other real-world applications without proper safety validation.**

## Installation

### Prerequisites

- Python 3.10+
- PyTorch 2.0+
- CUDA (optional, for GPU acceleration)
- MPS (optional, for Apple Silicon acceleration)

### Setup

1. Clone the repository:
```bash
git clone https://github.com/kryptologyst/Competitive-Multi-Agent-Reinforcement-Learning.git
cd Competitive-Multi-Agent-Reinforcement-Learning
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Verify installation:
```bash
python -c "import torch; print(f'PyTorch version: {torch.__version__}')"
```

## Quick Start

### Basic Training

Train competitive MARL agents using the default configuration:

```bash
python src/train.py --config configs/default.yaml --output_dir outputs/dqn_experiment
```

### MADDPG Training

Train using MADDPG algorithm:

```bash
python src/train.py --config configs/maddpg.yaml --output_dir outputs/maddpg_experiment
```

### Interactive Demo

Launch the Streamlit demo:

```bash
streamlit run demo/app.py
```

## Environment Description

### Competitive CartPole

The competitive CartPole environment extends the classic CartPole problem to a multi-agent setting:

- **Agent 0**: Tries to balance the pole (original CartPole objective)
- **Agent 1**: Tries to destabilize the pole (opposite objective)
- **Joint Actions**: Both agents act simultaneously on the same cart
- **Force Combination**: The final force applied to the cart is a weighted combination of both agents' actions

#### Environment Parameters

- `force_magnitude`: Magnitude of force applied to cart (default: 10.0)
- `competitive_factor`: How much each agent's action affects the final force (default: 0.5)
- `max_episode_steps`: Maximum steps per episode (default: 500)

#### Observation Space

4-dimensional continuous space: `[cart_position, cart_velocity, pole_angle, pole_angular_velocity]`

#### Action Space

Discrete action space with 2 actions: `[left, right]`

## Algorithms

### Deep Q-Network (DQN)

- **Type**: Model-free, value-based
- **Suitable for**: Discrete action spaces
- **Features**: Experience replay, target networks, epsilon-greedy exploration
- **Configuration**: See `configs/default.yaml`

### Multi-Agent Deep Deterministic Policy Gradient (MADDPG)

- **Type**: Model-free, actor-critic
- **Suitable for**: Continuous action spaces (adapted for discrete)
- **Features**: Centralized training, decentralized execution, target networks
- **Configuration**: See `configs/maddpg.yaml`

## Evaluation Metrics

### Competitive MARL Metrics

- **NashConv**: Distance from Nash equilibrium
- **Exploitability**: Vulnerability to best-response strategies
- **Social Welfare**: Sum of all agent rewards
- **Inequity**: Standard deviation of agent rewards
- **Gini Coefficient**: Measure of reward inequality
- **Win Rates**: Percentage of episodes won by each agent

### Learning Metrics

- **Episode Rewards**: Individual and total rewards per episode
- **Episode Lengths**: Duration of episodes
- **Training Losses**: Algorithm-specific loss functions
- **Sample Efficiency**: Steps required to reach performance thresholds

## Project Structure

```
competitive-marl/
├── src/
│   ├── agents/           # Agent implementations
│   ├── environments/     # Environment implementations
│   ├── evaluation/       # Evaluation metrics and tools
│   ├── utils/           # Utility functions
│   └── train.py         # Main training script
├── configs/             # Configuration files
├── demo/               # Interactive demo application
├── scripts/            # Training and evaluation scripts
├── tests/              # Unit tests
├── assets/             # Generated plots and videos
└── outputs/            # Training outputs and checkpoints
```

## Configuration

### Environment Configuration

```yaml
environment:
  type: "competitive_cartpole"
  max_episode_steps: 500
  force_magnitude: 10.0
  competitive_factor: 0.5
```

### Agent Configuration

```yaml
agents:
  algorithm: "dqn"  # or "maddpg"
  num_agents: 2
  learning_rate: 0.001
  gamma: 0.99
  epsilon: 1.0
  epsilon_min: 0.01
  epsilon_decay: 0.995
```

### Training Configuration

```yaml
training:
  num_episodes: 1000
  eval_freq: 100
  save_freq: 500
```

## Usage Examples

### Training with Custom Parameters

```python
from src.train import CompetitiveMARLTrainer

config = {
    "environment": {
        "type": "competitive_cartpole",
        "force_magnitude": 15.0,
        "competitive_factor": 0.7,
    },
    "agents": {
        "algorithm": "dqn",
        "num_agents": 2,
        "learning_rate": 0.0005,
    },
    "training": {
        "num_episodes": 2000,
    }
}

trainer = CompetitiveMARLTrainer(config, "outputs/custom_experiment")
results = trainer.train()
```

### Evaluation

```python
from src.evaluation.competitive_metrics import CompetitiveMARLEvaluator

evaluator = CompetitiveMARLEvaluator(num_agents=2)

# Evaluate episode
metrics = evaluator.evaluate_episode(
    episode_rewards=[10.5, 8.2],
    episode_length=150,
    agent_actions=[[0, 1, 0], [1, 0, 1]]
)

# Get summary statistics
summary = evaluator.get_summary_statistics()
```

## Expected Performance

### DQN Results

- **Agent 0 (Balancer)**: Mean reward ~200-400 after 1000 episodes
- **Agent 1 (Destabilizer)**: Mean reward ~50-150 after 1000 episodes
- **Episode Length**: 100-500 steps depending on competitive factor

### MADDPG Results

- **Agent 0 (Balancer)**: Mean reward ~300-500 after 2000 episodes
- **Agent 1 (Destabilizer)**: Mean reward ~100-200 after 2000 episodes
- **Episode Length**: 150-500 steps depending on competitive factor

*Note: Performance varies significantly with hyperparameters and random seeds.*

## Demo Instructions

The interactive demo provides:

1. **Real-time Visualization**: Episode trajectories, rewards, and actions
2. **Parameter Tuning**: Adjust environment and agent parameters
3. **Performance Analysis**: Statistical summaries and learning curves
4. **Trajectory Inspection**: Detailed episode-by-episode analysis

### Launching the Demo

```bash
streamlit run demo/app.py
```

### Demo Features

- Algorithm selection (DQN vs MADDPG)
- Environment parameter adjustment
- Agent hyperparameter tuning
- Real-time episode visualization
- Statistical analysis and plotting

## Development

### Running Tests

```bash
pytest tests/
```

### Code Formatting

```bash
black src/ tests/
ruff check src/ tests/
```

### Pre-commit Hooks

```bash
pre-commit install
pre-commit run --all-files
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Ensure all tests pass
6. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Citation

If you use this code in your research, please cite:

```bibtex
@software{competitive_marl,
  title={Competitive Multi-Agent Reinforcement Learning},
  author={Kryptologyst},
  year={2026},
  url={https://github.com/kryptologyst/Competitive-Multi-Agent-Reinforcement-Learning}
}
```

## Acknowledgments

- OpenAI Gym/Gymnasium for the base CartPole environment
- PyTorch team for the deep learning framework
- The multi-agent RL research community for algorithm implementations

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**: Reduce batch size or use CPU
2. **Slow Training**: Enable GPU acceleration or reduce network size
3. **Poor Performance**: Adjust hyperparameters or increase training episodes
4. **Import Errors**: Ensure all dependencies are installed correctly

### Getting Help

- Check the issues page for common problems
- Review the configuration files for parameter ranges
- Run the demo to verify installation
- Check the logs in `outputs/` directory

## Future Work

- Additional competitive environments (competitive Atari games, competitive robotics)
- More advanced algorithms (MADDPG variants, population-based training)
- Multi-objective optimization for competitive scenarios
- Transfer learning between competitive environments
- Real-time visualization and analysis tools
# Competitive-Multi-Agent-Reinforcement-Learning
