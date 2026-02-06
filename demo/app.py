"""
Interactive demo for competitive multi-agent reinforcement learning.

This Streamlit app provides an interactive interface for visualizing
competitive MARL training, evaluation, and analysis.
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import torch
import yaml
from pathlib import Path
import sys
import json

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.environments.competitive_cartpole import CompetitiveCartPoleEnv
from src.agents.dqn_agent import CompetitiveDQNAgent
from src.agents.maddpg_agent import MADDPGAgent
from src.evaluation.competitive_metrics import CompetitiveMARLEvaluator


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def create_environment(config: dict):
    """Create environment based on configuration."""
    env_config = config["environment"]
    
    if env_config["type"] == "competitive_cartpole":
        return CompetitiveCartPoleEnv(
            max_episode_steps=env_config.get("max_episode_steps", 500),
            force_magnitude=env_config.get("force_magnitude", 10.0),
            competitive_factor=env_config.get("competitive_factor", 0.5),
        )
    else:
        raise ValueError(f"Unknown environment type: {env_config['type']}")


def create_agents(config: dict, env):
    """Create agents based on configuration."""
    agent_config = config["agents"]
    algorithm = agent_config["algorithm"]
    num_agents = agent_config["num_agents"]
    
    agents = []
    
    if algorithm == "dqn":
        for i in range(num_agents):
            agent = CompetitiveDQNAgent(
                state_size=env.observation_space.shape[0],
                action_size=env.action_space.n,
                learning_rate=agent_config.get("learning_rate", 0.001),
                gamma=agent_config.get("gamma", 0.99),
                epsilon=agent_config.get("epsilon", 0.1),  # Lower epsilon for demo
                epsilon_min=agent_config.get("epsilon_min", 0.01),
                epsilon_decay=agent_config.get("epsilon_decay", 0.995),
                buffer_size=agent_config.get("buffer_size", 10000),
                batch_size=agent_config.get("batch_size", 32),
                device="cpu",  # Use CPU for demo
            )
            agents.append(agent)
            
    elif algorithm == "maddpg":
        for i in range(num_agents):
            agent = MADDPGAgent(
                agent_id=i,
                state_size=env.observation_space.shape[0],
                action_size=env.action_space.n,
                num_agents=num_agents,
                learning_rate_actor=agent_config.get("learning_rate_actor", 0.001),
                learning_rate_critic=agent_config.get("learning_rate_critic", 0.001),
                gamma=agent_config.get("gamma", 0.99),
                tau=agent_config.get("tau", 0.005),
                buffer_size=agent_config.get("buffer_size", 100000),
                batch_size=agent_config.get("batch_size", 256),
                device="cpu",  # Use CPU for demo
            )
            agents.append(agent)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
        
    return agents


def run_episode(env, agents, max_steps=500):
    """Run a single episode and return trajectory data."""
    state, _ = env.reset()
    trajectory = {
        "states": [state.copy()],
        "actions": [[]],
        "rewards": [[]],
        "info": []
    }
    
    for step in range(max_steps):
        # Select actions
        actions = []
        for agent in agents:
            if hasattr(agent, 'select_action'):
                action = agent.select_action(state, training=False)
            else:
                action = agent.select_action(state, add_noise=False, training=False)
            actions.append(action)
            
        # Take step
        next_state, rewards, terminated, truncated, info = env.step(tuple(actions))
        done = terminated or truncated
        
        # Store trajectory data
        trajectory["states"].append(next_state.copy())
        trajectory["actions"].append(actions.copy())
        trajectory["rewards"].append(rewards.copy())
        trajectory["info"].append(info)
        
        if done:
            break
            
        state = next_state
        
    return trajectory


def plot_trajectory(trajectory):
    """Plot episode trajectory."""
    states = np.array(trajectory["states"])
    actions = np.array(trajectory["actions"])
    rewards = np.array(trajectory["rewards"])
    
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("Cart Position", "Pole Angle", "Actions", "Rewards"),
        specs=[[{"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"secondary_y": False}]]
    )
    
    # Cart position
    fig.add_trace(
        go.Scatter(y=states[:, 0], name="Cart Position", line=dict(color="blue")),
        row=1, col=1
    )
    
    # Pole angle
    fig.add_trace(
        go.Scatter(y=states[:, 2], name="Pole Angle", line=dict(color="red")),
        row=1, col=2
    )
    
    # Actions
    for i in range(actions.shape[1]):
        fig.add_trace(
            go.Scatter(y=actions[:, i], name=f"Agent {i} Action", line=dict(color=f"hsl({i*120}, 70%, 50%)")),
            row=2, col=1
        )
    
    # Rewards
    for i in range(rewards.shape[1]):
        fig.add_trace(
            go.Scatter(y=rewards[:, i], name=f"Agent {i} Reward", line=dict(color=f"hsl({i*120}, 70%, 50%)")),
            row=2, col=2
        )
    
    fig.update_layout(height=600, showlegend=True, title_text="Episode Trajectory")
    return fig


def main():
    """Main Streamlit application."""
    st.set_page_config(
        page_title="Competitive MARL Demo",
        page_icon="🤖",
        layout="wide"
    )
    
    st.title("Competitive Multi-Agent Reinforcement Learning Demo")
    st.markdown("---")
    
    # Sidebar configuration
    st.sidebar.header("Configuration")
    
    # Algorithm selection
    algorithm = st.sidebar.selectbox(
        "Algorithm",
        ["dqn", "maddpg"],
        help="Choose the MARL algorithm to use"
    )
    
    # Environment parameters
    st.sidebar.subheader("Environment Parameters")
    force_magnitude = st.sidebar.slider(
        "Force Magnitude",
        min_value=5.0,
        max_value=20.0,
        value=10.0,
        step=1.0,
        help="Magnitude of force applied to cart"
    )
    
    competitive_factor = st.sidebar.slider(
        "Competitive Factor",
        min_value=0.1,
        max_value=0.9,
        value=0.5,
        step=0.1,
        help="How much each agent's action affects the final force"
    )
    
    max_episode_steps = st.sidebar.slider(
        "Max Episode Steps",
        min_value=100,
        max_value=1000,
        value=500,
        step=50,
        help="Maximum steps per episode"
    )
    
    # Agent parameters
    st.sidebar.subheader("Agent Parameters")
    learning_rate = st.sidebar.slider(
        "Learning Rate",
        min_value=0.0001,
        max_value=0.01,
        value=0.001,
        step=0.0001,
        format="%.4f",
        help="Learning rate for the agents"
    )
    
    gamma = st.sidebar.slider(
        "Discount Factor",
        min_value=0.9,
        max_value=0.999,
        value=0.99,
        step=0.001,
        format="%.3f",
        help="Discount factor for future rewards"
    )
    
    # Demo controls
    st.sidebar.subheader("Demo Controls")
    num_episodes = st.sidebar.slider(
        "Number of Episodes",
        min_value=1,
        max_value=50,
        value=10,
        help="Number of episodes to run for demonstration"
    )
    
    if st.sidebar.button("Run Demo", type="primary"):
        # Create configuration
        config = {
            "environment": {
                "type": "competitive_cartpole",
                "max_episode_steps": max_episode_steps,
                "force_magnitude": force_magnitude,
                "competitive_factor": competitive_factor,
            },
            "agents": {
                "algorithm": algorithm,
                "num_agents": 2,
                "learning_rate": learning_rate,
                "gamma": gamma,
            }
        }
        
        # Create environment and agents
        with st.spinner("Initializing environment and agents..."):
            env = create_environment(config)
            agents = create_agents(config, env)
        
        # Run episodes
        st.subheader("Running Episodes")
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        episode_data = []
        
        for episode in range(num_episodes):
            status_text.text(f"Running episode {episode + 1}/{num_episodes}")
            
            # Run episode
            trajectory = run_episode(env, agents, max_episode_steps)
            
            # Calculate episode statistics
            total_rewards = [sum(r) for r in zip(*trajectory["rewards"])]
            episode_length = len(trajectory["states"]) - 1
            
            episode_data.append({
                "episode": episode + 1,
                "length": episode_length,
                "agent_0_reward": total_rewards[0],
                "agent_1_reward": total_rewards[1],
                "total_reward": sum(total_rewards),
                "trajectory": trajectory
            })
            
            progress_bar.progress((episode + 1) / num_episodes)
        
        status_text.text("Demo completed!")
        
        # Display results
        st.subheader("Results")
        
        # Episode statistics table
        df = pd.DataFrame([
            {
                "Episode": ep["episode"],
                "Length": ep["length"],
                "Agent 0 Reward": ep["agent_0_reward"],
                "Agent 1 Reward": ep["agent_1_reward"],
                "Total Reward": ep["total_reward"],
            }
            for ep in episode_data
        ])
        
        st.dataframe(df, use_container_width=True)
        
        # Summary statistics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Mean Episode Length", f"{np.mean([ep['length'] for ep in episode_data]):.1f}")
        
        with col2:
            st.metric("Mean Agent 0 Reward", f"{np.mean([ep['agent_0_reward'] for ep in episode_data]):.2f}")
        
        with col3:
            st.metric("Mean Agent 1 Reward", f"{np.mean([ep['agent_1_reward'] for ep in episode_data]):.2f}")
        
        with col4:
            st.metric("Mean Total Reward", f"{np.mean([ep['total_reward'] for ep in episode_data]):.2f}")
        
        # Plots
        st.subheader("Visualizations")
        
        # Episode rewards plot
        fig_rewards = go.Figure()
        fig_rewards.add_trace(go.Scatter(
            x=[ep["episode"] for ep in episode_data],
            y=[ep["agent_0_reward"] for ep in episode_data],
            mode='lines+markers',
            name='Agent 0',
            line=dict(color='blue')
        ))
        fig_rewards.add_trace(go.Scatter(
            x=[ep["episode"] for ep in episode_data],
            y=[ep["agent_1_reward"] for ep in episode_data],
            mode='lines+markers',
            name='Agent 1',
            line=dict(color='red')
        ))
        fig_rewards.update_layout(
            title="Episode Rewards Over Time",
            xaxis_title="Episode",
            yaxis_title="Reward",
            height=400
        )
        st.plotly_chart(fig_rewards, use_container_width=True)
        
        # Episode length plot
        fig_length = go.Figure()
        fig_length.add_trace(go.Scatter(
            x=[ep["episode"] for ep in episode_data],
            y=[ep["length"] for ep in episode_data],
            mode='lines+markers',
            name='Episode Length',
            line=dict(color='green')
        ))
        fig_length.update_layout(
            title="Episode Length Over Time",
            xaxis_title="Episode",
            yaxis_title="Length",
            height=400
        )
        st.plotly_chart(fig_length, use_container_width=True)
        
        # Trajectory visualization
        if st.checkbox("Show Episode Trajectory"):
            episode_idx = st.selectbox(
                "Select Episode",
                range(len(episode_data)),
                format_func=lambda x: f"Episode {x + 1}"
            )
            
            trajectory = episode_data[episode_idx]["trajectory"]
            fig_traj = plot_trajectory(trajectory)
            st.plotly_chart(fig_traj, use_container_width=True)
    
    # Information section
    st.sidebar.markdown("---")
    st.sidebar.subheader("About")
    st.sidebar.markdown("""
    This demo showcases competitive multi-agent reinforcement learning
    using a competitive CartPole environment where two agents compete
    for control of the same cart.
    
    **Agent 0**: Tries to balance the pole
    **Agent 1**: Tries to destabilize the pole
    """)


if __name__ == "__main__":
    main()
