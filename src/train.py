"""
Main training script for competitive multi-agent reinforcement learning.

This script provides a comprehensive training pipeline for competitive MARL
with support for multiple algorithms and environments.
"""

import os
import sys
import argparse
import yaml
import numpy as np
import torch
import random
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path
import logging
from datetime import datetime
import matplotlib.pyplot as plt

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.environments.competitive_cartpole import CompetitiveCartPoleEnv
from src.agents.dqn_agent import CompetitiveDQNAgent
from src.agents.maddpg_agent import MADDPGAgent
from src.evaluation.competitive_metrics import CompetitiveMARLEvaluator
from src.utils.seeding import set_seed
from src.utils.logging import setup_logging


class CompetitiveMARLTrainer:
    """
    Trainer for competitive multi-agent reinforcement learning.
    
    This class provides a unified interface for training competitive MARL agents
    with different algorithms and environments.
    """
    
    def __init__(
        self,
        config: Dict[str, Any],
        output_dir: str = "outputs",
    ):
        """
        Initialize the trainer.
        
        Args:
            config: Configuration dictionary
            output_dir: Output directory for results
        """
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Set up logging
        self.logger = setup_logging(
            log_level=config.get("log_level", "INFO"),
            log_file=self.output_dir / "training.log"
        )
        
        # Set random seeds
        set_seed(config.get("seed", 42))
        
        # Initialize environment
        self.env = self._create_environment()
        
        # Initialize agents
        self.agents = self._create_agents()
        
        # Initialize evaluator
        self.evaluator = CompetitiveMARLEvaluator(num_agents=len(self.agents))
        
        # Training statistics
        self.training_stats = {
            "episode_rewards": [],
            "episode_lengths": [],
            "losses": [],
            "evaluation_scores": [],
        }
        
    def _create_environment(self):
        """Create the training environment."""
        env_config = self.config["environment"]
        env_type = env_config["type"]
        
        if env_type == "competitive_cartpole":
            return CompetitiveCartPoleEnv(
                max_episode_steps=env_config.get("max_episode_steps", 500),
                force_magnitude=env_config.get("force_magnitude", 10.0),
                competitive_factor=env_config.get("competitive_factor", 0.5),
            )
        else:
            raise ValueError(f"Unknown environment type: {env_type}")
            
    def _create_agents(self) -> List[Any]:
        """Create the training agents."""
        agent_config = self.config["agents"]
        algorithm = agent_config["algorithm"]
        num_agents = agent_config["num_agents"]
        
        agents = []
        
        if algorithm == "dqn":
            for i in range(num_agents):
                agent = CompetitiveDQNAgent(
                    state_size=self.env.observation_space.shape[0],
                    action_size=self.env.action_space.n,
                    learning_rate=agent_config.get("learning_rate", 0.001),
                    gamma=agent_config.get("gamma", 0.99),
                    epsilon=agent_config.get("epsilon", 1.0),
                    epsilon_min=agent_config.get("epsilon_min", 0.01),
                    epsilon_decay=agent_config.get("epsilon_decay", 0.995),
                    buffer_size=agent_config.get("buffer_size", 10000),
                    batch_size=agent_config.get("batch_size", 32),
                    device=self.config.get("device"),
                )
                agents.append(agent)
                
        elif algorithm == "maddpg":
            for i in range(num_agents):
                agent = MADDPGAgent(
                    agent_id=i,
                    state_size=self.env.observation_space.shape[0],
                    action_size=self.env.action_space.n,
                    num_agents=num_agents,
                    learning_rate_actor=agent_config.get("learning_rate_actor", 0.001),
                    learning_rate_critic=agent_config.get("learning_rate_critic", 0.001),
                    gamma=agent_config.get("gamma", 0.99),
                    tau=agent_config.get("tau", 0.005),
                    buffer_size=agent_config.get("buffer_size", 100000),
                    batch_size=agent_config.get("batch_size", 256),
                    device=self.config.get("device"),
                )
                agents.append(agent)
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")
            
        return agents
        
    def train(self) -> Dict[str, Any]:
        """
        Train the competitive MARL agents.
        
        Returns:
            Dictionary of training results
        """
        self.logger.info("Starting competitive MARL training")
        
        num_episodes = self.config["training"]["num_episodes"]
        eval_freq = self.config["training"].get("eval_freq", 100)
        save_freq = self.config["training"].get("save_freq", 500)
        
        for episode in range(num_episodes):
            episode_stats = self._train_episode(episode)
            
            # Store statistics
            self.training_stats["episode_rewards"].append(episode_stats["rewards"])
            self.training_stats["episode_lengths"].append(episode_stats["length"])
            self.training_stats["losses"].append(episode_stats["losses"])
            
            # Log progress
            if episode % 10 == 0:
                self.logger.info(
                    f"Episode {episode}: "
                    f"Rewards: {episode_stats['rewards']}, "
                    f"Length: {episode_stats['length']}, "
                    f"Epsilon: {self.agents[0].epsilon:.3f}"
                )
                
            # Evaluation
            if episode % eval_freq == 0 and episode > 0:
                eval_scores = self.evaluate(num_episodes=10)
                self.training_stats["evaluation_scores"].append(eval_scores)
                self.logger.info(f"Evaluation scores: {eval_scores}")
                
            # Save checkpoints
            if episode % save_freq == 0 and episode > 0:
                self.save_checkpoint(episode)
                
        # Final evaluation
        final_scores = self.evaluate(num_episodes=100)
        self.training_stats["final_scores"] = final_scores
        
        # Save final results
        self.save_results()
        
        self.logger.info("Training completed")
        return self.training_stats
        
    def _train_episode(self, episode: int) -> Dict[str, Any]:
        """
        Train for one episode.
        
        Args:
            episode: Episode number
            
        Returns:
            Episode statistics
        """
        state, _ = self.env.reset()
        done = False
        episode_rewards = [0.0] * len(self.agents)
        episode_length = 0
        episode_losses = []
        
        while not done:
            # Select actions
            actions = []
            for agent in self.agents:
                if hasattr(agent, 'select_action'):
                    action = agent.select_action(state, training=True)
                else:
                    action = agent.select_action(state, add_noise=True, training=True)
                actions.append(action)
                
            # Take step
            next_state, rewards, terminated, truncated, info = self.env.step(tuple(actions))
            done = terminated or truncated
            
            # Update agents
            for i, agent in enumerate(self.agents):
                if hasattr(agent, 'step'):
                    loss = agent.step(state, actions[i], rewards[i], next_state, done)
                    if loss is not None:
                        episode_losses.append(loss)
                else:
                    # For MADDPG, we need to collect experiences first
                    pass
                    
            # Update statistics
            for i, reward in enumerate(rewards):
                episode_rewards[i] += reward
            episode_length += 1
            
            state = next_state
            
        return {
            "rewards": episode_rewards,
            "length": episode_length,
            "losses": episode_losses,
        }
        
    def evaluate(self, num_episodes: int = 100) -> Dict[str, Any]:
        """
        Evaluate the trained agents.
        
        Args:
            num_episodes: Number of episodes to evaluate
            
        Returns:
            Evaluation scores
        """
        self.logger.info(f"Evaluating agents for {num_episodes} episodes")
        
        eval_rewards = [[] for _ in range(len(self.agents))]
        eval_lengths = []
        
        for episode in range(num_episodes):
            state, _ = self.env.reset()
            done = False
            episode_rewards = [0.0] * len(self.agents)
            episode_length = 0
            
            while not done:
                # Select actions (no exploration)
                actions = []
                for agent in self.agents:
                    if hasattr(agent, 'select_action'):
                        action = agent.select_action(state, training=False)
                    else:
                        action = agent.select_action(state, add_noise=False, training=False)
                    actions.append(action)
                    
                # Take step
                next_state, rewards, terminated, truncated, info = self.env.step(tuple(actions))
                done = terminated or truncated
                
                # Update statistics
                for i, reward in enumerate(rewards):
                    episode_rewards[i] += reward
                episode_length += 1
                
                state = next_state
                
            # Store episode results
            for i, reward in enumerate(episode_rewards):
                eval_rewards[i].append(reward)
            eval_lengths.append(episode_length)
            
        # Calculate evaluation metrics
        eval_scores = {}
        for i in range(len(self.agents)):
            eval_scores[f"agent_{i}"] = {
                "mean_reward": np.mean(eval_rewards[i]),
                "std_reward": np.std(eval_rewards[i]),
                "min_reward": np.min(eval_rewards[i]),
                "max_reward": np.max(eval_rewards[i]),
            }
            
        eval_scores["overall"] = {
            "mean_length": np.mean(eval_lengths),
            "std_length": np.std(eval_lengths),
        }
        
        return eval_scores
        
    def save_checkpoint(self, episode: int) -> None:
        """Save training checkpoint."""
        checkpoint_dir = self.output_dir / "checkpoints"
        checkpoint_dir.mkdir(exist_ok=True)
        
        for i, agent in enumerate(self.agents):
            agent_path = checkpoint_dir / f"agent_{i}_episode_{episode}.pt"
            agent.save(str(agent_path))
            
        self.logger.info(f"Saved checkpoint at episode {episode}")
        
    def save_results(self) -> None:
        """Save training results."""
        # Save training statistics
        stats_path = self.output_dir / "training_stats.npz"
        np.savez(
            stats_path,
            episode_rewards=self.training_stats["episode_rewards"],
            episode_lengths=self.training_stats["episode_lengths"],
            losses=self.training_stats["losses"],
            evaluation_scores=self.training_stats["evaluation_scores"],
        )
        
        # Save plots
        self.plot_training_curves()
        
        # Save final models
        final_dir = self.output_dir / "final_models"
        final_dir.mkdir(exist_ok=True)
        
        for i, agent in enumerate(self.agents):
            agent_path = final_dir / f"agent_{i}_final.pt"
            agent.save(str(agent_path))
            
        self.logger.info("Saved training results")
        
    def plot_training_curves(self) -> None:
        """Plot training curves."""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Plot 1: Episode rewards
        ax1 = axes[0, 0]
        episode_rewards = np.array(self.training_stats["episode_rewards"])
        for i in range(len(self.agents)):
            rewards = episode_rewards[:, i]
            # Calculate moving average
            window = min(100, len(rewards) // 10)
            if window > 1:
                moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
                ax1.plot(moving_avg, label=f'Agent {i}')
            else:
                ax1.plot(rewards, label=f'Agent {i}')
        ax1.set_xlabel('Episode')
        ax1.set_ylabel('Reward')
        ax1.set_title('Episode Rewards Over Time')
        ax1.legend()
        ax1.grid(True)
        
        # Plot 2: Episode lengths
        ax2 = axes[0, 1]
        episode_lengths = self.training_stats["episode_lengths"]
        ax2.plot(episode_lengths)
        ax2.set_xlabel('Episode')
        ax2.set_ylabel('Episode Length')
        ax2.set_title('Episode Lengths Over Time')
        ax2.grid(True)
        
        # Plot 3: Training losses
        ax3 = axes[1, 0]
        losses = self.training_stats["losses"]
        if losses:
            # Flatten losses
            all_losses = [loss for episode_losses in losses for loss in episode_losses]
            if all_losses:
                ax3.plot(all_losses)
                ax3.set_xlabel('Training Step')
                ax3.set_ylabel('Loss')
                ax3.set_title('Training Loss Over Time')
                ax3.grid(True)
        
        # Plot 4: Evaluation scores
        ax4 = axes[1, 1]
        eval_scores = self.training_stats["evaluation_scores"]
        if eval_scores:
            episodes = [i * 100 for i in range(len(eval_scores))]
            for i in range(len(self.agents)):
                scores = [score[f"agent_{i}"]["mean_reward"] for score in eval_scores]
                ax4.plot(episodes, scores, label=f'Agent {i}')
            ax4.set_xlabel('Episode')
            ax4.set_ylabel('Mean Reward')
            ax4.set_title('Evaluation Scores Over Time')
            ax4.legend()
            ax4.grid(True)
            
        plt.tight_layout()
        plt.savefig(self.output_dir / "training_curves.png", dpi=300, bbox_inches='tight')
        plt.close()


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train competitive MARL agents")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Config file path")
    parser.add_argument("--output_dir", type=str, default="outputs", help="Output directory")
    parser.add_argument("--device", type=str, default=None, help="Device to use")
    
    args = parser.parse_args()
    
    # Load configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
        
    if args.device:
        config["device"] = args.device
        
    # Create trainer
    trainer = CompetitiveMARLTrainer(config, args.output_dir)
    
    # Train
    results = trainer.train()
    
    print("Training completed!")
    print(f"Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
