#!/usr/bin/env python3
"""
Quick training demo for competitive multi-agent reinforcement learning.

This script demonstrates the complete training pipeline with a short run
to verify everything works correctly.
"""

import sys
from pathlib import Path
import yaml
import numpy as np
import torch

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.environments.competitive_cartpole import CompetitiveCartPoleEnv
from src.agents.dqn_agent import CompetitiveDQNAgent
from src.evaluation.competitive_metrics import CompetitiveMARLEvaluator
from src.utils.seeding import set_seed


def quick_train_demo():
    """Run a quick training demonstration."""
    print("🚀 Starting Competitive MARL Quick Training Demo")
    print("=" * 60)
    
    # Set seed for reproducibility
    set_seed(42)
    
    # Create environment
    print("📦 Creating competitive CartPole environment...")
    env = CompetitiveCartPoleEnv(
        max_episode_steps=200,
        force_magnitude=10.0,
        competitive_factor=0.5
    )
    
    # Create agents
    print("🤖 Creating DQN agents...")
    agent1 = CompetitiveDQNAgent(
        state_size=env.observation_space.shape[0],
        action_size=env.action_space.n,
        learning_rate=0.001,
        gamma=0.99,
        epsilon=1.0,
        epsilon_min=0.01,
        epsilon_decay=0.995,
        buffer_size=5000,
        batch_size=32,
        device="cpu"
    )
    
    agent2 = CompetitiveDQNAgent(
        state_size=env.observation_space.shape[0],
        action_size=env.action_space.n,
        learning_rate=0.001,
        gamma=0.99,
        epsilon=1.0,
        epsilon_min=0.01,
        epsilon_decay=0.995,
        buffer_size=5000,
        batch_size=32,
        device="cpu"
    )
    
    # Create evaluator
    evaluator = CompetitiveMARLEvaluator(num_agents=2)
    
    # Training parameters
    num_episodes = 100
    eval_freq = 20
    
    print(f"🎯 Training for {num_episodes} episodes...")
    print("Agent 1: Tries to balance the pole")
    print("Agent 2: Tries to destabilize the pole")
    print("-" * 60)
    
    # Training loop
    episode_rewards = []
    episode_lengths = []
    
    for episode in range(num_episodes):
        state, _ = env.reset()
        done = False
        episode_reward = [0.0, 0.0]
        episode_length = 0
        
        while not done:
            # Select actions
            action1 = agent1.select_action(state, training=True)
            action2 = agent2.select_action(state, training=True)
            
            # Take step
            next_state, rewards, terminated, truncated, info = env.step((action1, action2))
            done = terminated or truncated
            
            # Update agents
            agent1.step(state, action1, rewards[0], next_state, done)
            agent2.step(state, action2, rewards[1], next_state, done)
            
            # Update statistics
            episode_reward[0] += rewards[0]
            episode_reward[1] += rewards[1]
            episode_length += 1
            
            state = next_state
        
        # Store episode data
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        
        # Evaluate episode
        evaluator.evaluate_episode(
            episode_rewards=episode_reward,
            episode_length=episode_length,
            agent_actions=[[action1], [action2]]  # Simplified for demo
        )
        
        # Print progress
        if episode % 10 == 0:
            avg_reward1 = np.mean([r[0] for r in episode_rewards[-10:]])
            avg_reward2 = np.mean([r[1] for r in episode_rewards[-10:]])
            avg_length = np.mean(episode_lengths[-10:])
            
            print(f"Episode {episode:3d}: "
                  f"Agent1={avg_reward1:6.2f}, "
                  f"Agent2={avg_reward2:6.2f}, "
                  f"Length={avg_length:5.1f}, "
                  f"Epsilon={agent1.epsilon:.3f}")
    
    print("-" * 60)
    print("📊 Training completed! Final results:")
    
    # Final evaluation
    final_rewards = episode_rewards[-10:]
    final_lengths = episode_lengths[-10:]
    
    print(f"Final 10 episodes:")
    print(f"  Agent 1 (Balancer) average reward: {np.mean([r[0] for r in final_rewards]):.2f} ± {np.std([r[0] for r in final_rewards]):.2f}")
    print(f"  Agent 2 (Destabilizer) average reward: {np.mean([r[1] for r in final_rewards]):.2f} ± {np.std([r[1] for r in final_rewards]):.2f}")
    print(f"  Average episode length: {np.mean(final_lengths):.1f} ± {np.std(final_lengths):.1f}")
    
    # Get summary statistics
    summary = evaluator.get_summary_statistics()
    if summary:
        print(f"  Social welfare: {summary['overall']['mean_social_welfare']:.2f}")
        print(f"  Inequity: {summary['overall']['mean_inequity']:.2f}")
    
    print("\n🎉 Demo completed successfully!")
    print("💡 Try running the full training with: python src/train.py --config configs/default.yaml")
    print("💡 Or launch the interactive demo with: streamlit run demo/app.py")


if __name__ == "__main__":
    quick_train_demo()
