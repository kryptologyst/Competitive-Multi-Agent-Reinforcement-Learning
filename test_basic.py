"""
Simple test script to verify the competitive MARL implementation.

This script tests the basic functionality of the environment, agents, and training pipeline.
"""

import sys
from pathlib import Path
import numpy as np
import torch

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.environments.competitive_cartpole import CompetitiveCartPoleEnv
from src.agents.dqn_agent import CompetitiveDQNAgent
from src.evaluation.competitive_metrics import CompetitiveMARLEvaluator


def test_environment():
    """Test the competitive CartPole environment."""
    print("Testing competitive CartPole environment...")
    
    env = CompetitiveCartPoleEnv()
    
    # Test reset
    state, info = env.reset(seed=42)
    assert isinstance(state, np.ndarray)
    assert state.shape == (4,)
    print("✓ Environment reset works")
    
    # Test step
    action = (0, 1)  # Agent 1: left, Agent 2: right
    next_state, rewards, terminated, truncated, info = env.step(action)
    
    assert isinstance(next_state, np.ndarray)
    assert isinstance(rewards, tuple)
    assert len(rewards) == 2
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    print("✓ Environment step works")
    
    # Test episode
    state, _ = env.reset()
    done = False
    steps = 0
    while not done and steps < 100:
        action = (np.random.randint(2), np.random.randint(2))
        next_state, rewards, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        state = next_state
        steps += 1
    
    print(f"✓ Episode completed in {steps} steps")
    print("✓ Environment test passed\n")


def test_dqn_agent():
    """Test the DQN agent."""
    print("Testing DQN agent...")
    
    agent = CompetitiveDQNAgent(
        state_size=4,
        action_size=2,
        learning_rate=0.001,
        device="cpu"
    )
    
    # Test action selection
    state = np.random.randn(4)
    action = agent.select_action(state, training=True)
    assert isinstance(action, int)
    assert 0 <= action < 2
    print("✓ Action selection works")
    
    # Test experience storage and training
    next_state = np.random.randn(4)
    reward = 1.0
    done = False
    
    loss = agent.step(state, action, reward, next_state, done)
    print("✓ Experience storage works")
    
    # Test Q-values
    q_values = agent.get_q_values(state)
    assert isinstance(q_values, np.ndarray)
    assert q_values.shape == (2,)
    print("✓ Q-value computation works")
    
    print("✓ DQN agent test passed\n")


def test_evaluator():
    """Test the competitive MARL evaluator."""
    print("Testing competitive MARL evaluator...")
    
    evaluator = CompetitiveMARLEvaluator(num_agents=2)
    
    # Test episode evaluation
    episode_rewards = [10.5, 8.2]
    episode_length = 150
    agent_actions = [[0, 1, 0], [1, 0, 1]]
    
    metrics = evaluator.evaluate_episode(
        episode_rewards=episode_rewards,
        episode_length=episode_length,
        agent_actions=agent_actions
    )
    
    assert "social_welfare" in metrics
    assert "inequity" in metrics
    assert "gini_coefficient" in metrics
    print("✓ Episode evaluation works")
    
    # Test summary statistics
    summary = evaluator.get_summary_statistics()
    assert isinstance(summary, dict)
    print("✓ Summary statistics work")
    
    print("✓ Evaluator test passed\n")


def test_training_pipeline():
    """Test a simple training pipeline."""
    print("Testing training pipeline...")
    
    # Create environment and agents
    env = CompetitiveCartPoleEnv(max_episode_steps=100)
    agent1 = CompetitiveDQNAgent(state_size=4, action_size=2, device="cpu")
    agent2 = CompetitiveDQNAgent(state_size=4, action_size=2, device="cpu")
    
    # Run a few episodes
    for episode in range(5):
        state, _ = env.reset()
        done = False
        episode_rewards = [0.0, 0.0]
        
        while not done:
            action1 = agent1.select_action(state, training=True)
            action2 = agent2.select_action(state, training=True)
            
            next_state, rewards, terminated, truncated, info = env.step((action1, action2))
            done = terminated or truncated
            
            # Update agents
            agent1.step(state, action1, rewards[0], next_state, done)
            agent2.step(state, action2, rewards[1], next_state, done)
            
            episode_rewards[0] += rewards[0]
            episode_rewards[1] += rewards[1]
            state = next_state
        
        print(f"Episode {episode + 1}: Rewards = {episode_rewards}")
    
    print("✓ Training pipeline test passed\n")


def main():
    """Run all tests."""
    print("Running competitive MARL tests...\n")
    
    try:
        test_environment()
        test_dqn_agent()
        test_evaluator()
        test_training_pipeline()
        
        print("🎉 All tests passed! The competitive MARL implementation is working correctly.")
        
    except Exception as e:
        print(f"❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
