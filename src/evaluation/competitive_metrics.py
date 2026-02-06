"""
Evaluation metrics for competitive multi-agent reinforcement learning.

This module provides comprehensive evaluation metrics including NashConv,
exploitability, social welfare, and other competitive MARL-specific measures.
"""

import numpy as np
from typing import List, Dict, Tuple, Optional, Any
import matplotlib.pyplot as plt
from collections import defaultdict
import pandas as pd


class CompetitiveMARLEvaluator:
    """
    Evaluator for competitive multi-agent reinforcement learning scenarios.
    
    This class provides comprehensive evaluation metrics for competitive MARL
    including Nash equilibrium analysis, exploitability, and social welfare.
    """
    
    def __init__(self, num_agents: int = 2):
        """
        Initialize the evaluator.
        
        Args:
            num_agents: Number of agents in the environment
        """
        self.num_agents = num_agents
        self.episode_rewards = defaultdict(list)
        self.episode_lengths = defaultdict(list)
        self.win_rates = defaultdict(lambda: defaultdict(int))
        self.evaluation_history = []
        
    def evaluate_episode(
        self,
        episode_rewards: List[float],
        episode_length: int,
        agent_actions: List[List[int]],
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Evaluate a single episode.
        
        Args:
            episode_rewards: List of rewards for each agent
            episode_length: Length of the episode
            agent_actions: List of actions taken by each agent
            **kwargs: Additional episode information
            
        Returns:
            Dictionary of evaluation metrics
        """
        metrics = {
            "episode_rewards": episode_rewards,
            "episode_length": episode_length,
            "total_reward": sum(episode_rewards),
            "agent_rewards": {f"agent_{i}": reward for i, reward in enumerate(episode_rewards)},
        }
        
        # Store episode data
        for i, reward in enumerate(episode_rewards):
            self.episode_rewards[i].append(reward)
            self.episode_lengths[i].append(episode_length)
            
        # Determine winner (agent with highest reward)
        winner = np.argmax(episode_rewards)
        for i in range(self.num_agents):
            if i == winner:
                self.win_rates[i][i] += 1
            else:
                self.win_rates[i][winner] += 1
                
        # Calculate additional metrics
        metrics.update(self._calculate_episode_metrics(episode_rewards, agent_actions))
        
        return metrics
        
    def _calculate_episode_metrics(
        self,
        episode_rewards: List[float],
        agent_actions: List[List[int]],
    ) -> Dict[str, Any]:
        """
        Calculate additional episode-level metrics.
        
        Args:
            episode_rewards: Rewards for each agent
            agent_actions: Actions taken by each agent
            
        Returns:
            Dictionary of additional metrics
        """
        metrics = {}
        
        # Social welfare (sum of all rewards)
        metrics["social_welfare"] = sum(episode_rewards)
        
        # Inequity (standard deviation of rewards)
        metrics["inequity"] = np.std(episode_rewards)
        
        # Gini coefficient (measure of inequality)
        metrics["gini_coefficient"] = self._calculate_gini(episode_rewards)
        
        # Action diversity (entropy of action distribution)
        metrics["action_diversity"] = self._calculate_action_diversity(agent_actions)
        
        return metrics
        
    def _calculate_gini(self, rewards: List[float]) -> float:
        """
        Calculate Gini coefficient for reward distribution.
        
        Args:
            rewards: List of rewards
            
        Returns:
            Gini coefficient
        """
        if len(rewards) <= 1:
            return 0.0
            
        rewards = np.array(rewards)
        n = len(rewards)
        sorted_rewards = np.sort(rewards)
        
        cumsum = np.cumsum(sorted_rewards)
        return (n + 1 - 2 * np.sum(cumsum) / cumsum[-1]) / n
        
    def _calculate_action_diversity(self, agent_actions: List[List[int]]) -> float:
        """
        Calculate action diversity across agents.
        
        Args:
            agent_actions: Actions taken by each agent
            
        Returns:
            Action diversity (entropy)
        """
        if not agent_actions:
            return 0.0
            
        # Flatten all actions
        all_actions = [action for actions in agent_actions for action in actions]
        
        if not all_actions:
            return 0.0
            
        # Calculate entropy
        unique_actions, counts = np.unique(all_actions, return_counts=True)
        probabilities = counts / len(all_actions)
        entropy = -np.sum(probabilities * np.log2(probabilities + 1e-10))
        
        return entropy
        
    def calculate_nash_conv(self, payoff_matrix: np.ndarray) -> float:
        """
        Calculate NashConv (distance from Nash equilibrium).
        
        Args:
            payoff_matrix: Payoff matrix for the game
            
        Returns:
            NashConv value
        """
        # This is a simplified implementation
        # In practice, you'd need to solve for Nash equilibrium first
        if payoff_matrix.shape[0] != self.num_agents:
            raise ValueError("Payoff matrix dimensions don't match number of agents")
            
        # For 2-agent zero-sum games, NashConv = max(regret)
        if self.num_agents == 2:
            # Calculate regret for each agent
            agent1_regret = np.max(payoff_matrix[0]) - np.mean(payoff_matrix[0])
            agent2_regret = np.max(payoff_matrix[1]) - np.mean(payoff_matrix[1])
            return max(agent1_regret, agent2_regret)
        else:
            # For more complex games, this would require solving for Nash equilibrium
            return 0.0
            
    def calculate_exploitability(self, agent_policies: List[Any]) -> float:
        """
        Calculate exploitability of agent policies.
        
        Args:
            agent_policies: List of agent policies
            
        Returns:
            Exploitability value
        """
        # This is a placeholder implementation
        # In practice, you'd need to evaluate against best-response policies
        return 0.0
        
    def get_summary_statistics(self) -> Dict[str, Any]:
        """
        Get summary statistics across all evaluated episodes.
        
        Returns:
            Dictionary of summary statistics
        """
        if not self.episode_rewards[0]:
            return {}
            
        summary = {}
        
        for i in range(self.num_agents):
            rewards = self.episode_rewards[i]
            lengths = self.episode_lengths[i]
            
            summary[f"agent_{i}"] = {
                "mean_reward": np.mean(rewards),
                "std_reward": np.std(rewards),
                "min_reward": np.min(rewards),
                "max_reward": np.max(rewards),
                "mean_length": np.mean(lengths),
                "std_length": np.std(lengths),
                "total_episodes": len(rewards),
            }
            
        # Overall statistics
        all_rewards = [reward for rewards in self.episode_rewards.values() for reward in rewards]
        summary["overall"] = {
            "mean_total_reward": np.mean([sum(rewards) for rewards in self.episode_rewards.values()]),
            "std_total_reward": np.std([sum(rewards) for rewards in self.episode_rewards.values()]),
            "mean_social_welfare": np.mean([sum(rewards) for rewards in self.episode_rewards.values()]),
            "mean_inequity": np.mean([np.std(rewards) for rewards in self.episode_rewards.values()]),
        }
        
        # Win rates
        total_episodes = len(self.episode_rewards[0])
        for i in range(self.num_agents):
            wins = sum(self.win_rates[i].values())
            summary[f"agent_{i}"]["win_rate"] = wins / total_episodes if total_episodes > 0 else 0
            
        return summary
        
    def plot_learning_curves(self, save_path: Optional[str] = None) -> None:
        """
        Plot learning curves for all agents.
        
        Args:
            save_path: Path to save the plot
        """
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Plot 1: Episode rewards over time
        ax1 = axes[0, 0]
        for i in range(self.num_agents):
            rewards = self.episode_rewards[i]
            if rewards:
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
        
        # Plot 2: Win rates
        ax2 = axes[0, 1]
        win_rates = []
        agent_labels = []
        for i in range(self.num_agents):
            total_wins = sum(self.win_rates[i].values())
            total_episodes = len(self.episode_rewards[i])
            win_rate = total_wins / total_episodes if total_episodes > 0 else 0
            win_rates.append(win_rate)
            agent_labels.append(f'Agent {i}')
        ax2.bar(agent_labels, win_rates)
        ax2.set_ylabel('Win Rate')
        ax2.set_title('Win Rates')
        ax2.set_ylim(0, 1)
        
        # Plot 3: Social welfare over time
        ax3 = axes[1, 0]
        social_welfare = []
        for i in range(len(self.episode_rewards[0])):
            episode_welfare = sum(self.episode_rewards[j][i] for j in range(self.num_agents))
            social_welfare.append(episode_welfare)
        ax3.plot(social_welfare)
        ax3.set_xlabel('Episode')
        ax3.set_ylabel('Social Welfare')
        ax3.set_title('Social Welfare Over Time')
        ax3.grid(True)
        
        # Plot 4: Inequity over time
        ax4 = axes[1, 1]
        inequity = []
        for i in range(len(self.episode_rewards[0])):
            episode_rewards = [self.episode_rewards[j][i] for j in range(self.num_agents)]
            inequity.append(np.std(episode_rewards))
        ax4.plot(inequity)
        ax4.set_xlabel('Episode')
        ax4.set_ylabel('Inequity (Std Dev)')
        ax4.set_title('Inequity Over Time')
        ax4.grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
    def export_results(self, filepath: str) -> None:
        """
        Export evaluation results to CSV.
        
        Args:
            filepath: Path to save the CSV file
        """
        # Create DataFrame with episode data
        data = []
        max_episodes = max(len(rewards) for rewards in self.episode_rewards.values())
        
        for episode in range(max_episodes):
            row = {"episode": episode}
            for i in range(self.num_agents):
                if episode < len(self.episode_rewards[i]):
                    row[f"agent_{i}_reward"] = self.episode_rewards[i][episode]
                    row[f"agent_{i}_length"] = self.episode_lengths[i][episode]
                else:
                    row[f"agent_{i}_reward"] = np.nan
                    row[f"agent_{i}_length"] = np.nan
                    
            # Calculate episode-level metrics
            episode_rewards = [row[f"agent_{i}_reward"] for i in range(self.num_agents)]
            if all(not np.isnan(r) for r in episode_rewards):
                row["social_welfare"] = sum(episode_rewards)
                row["inequity"] = np.std(episode_rewards)
                row["gini_coefficient"] = self._calculate_gini(episode_rewards)
                
            data.append(row)
            
        df = pd.DataFrame(data)
        df.to_csv(filepath, index=False)
        
    def reset(self) -> None:
        """Reset the evaluator state."""
        self.episode_rewards = defaultdict(list)
        self.episode_lengths = defaultdict(list)
        self.win_rates = defaultdict(lambda: defaultdict(int))
        self.evaluation_history = []
