"""
Multi-Agent Deep Deterministic Policy Gradient (MADDPG) implementation.

MADDPG is an extension of DDPG for multi-agent environments where agents
can observe global state during training but only local observations during execution.
This is particularly suitable for competitive scenarios.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Dict, Optional, Any
import random
from collections import deque


class ActorNetwork(nn.Module):
    """Actor network for deterministic policy."""
    
    def __init__(
        self,
        state_size: int,
        action_size: int,
        hidden_sizes: List[int] = [256, 256],
        activation: str = "relu",
    ):
        """
        Initialize the actor network.
        
        Args:
            state_size: Size of state space
            action_size: Size of action space
            hidden_sizes: List of hidden layer sizes
            activation: Activation function
        """
        super().__init__()
        
        layers = []
        prev_size = state_size
        
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            if activation == "relu":
                layers.append(nn.ReLU())
            elif activation == "tanh":
                layers.append(nn.Tanh())
            prev_size = hidden_size
            
        layers.append(nn.Linear(prev_size, action_size))
        layers.append(nn.Tanh())  # Output actions in [-1, 1]
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Forward pass through the actor network."""
        return self.network(state)


class CriticNetwork(nn.Module):
    """Critic network for Q-value estimation."""
    
    def __init__(
        self,
        state_size: int,
        action_size: int,
        hidden_sizes: List[int] = [256, 256],
        activation: str = "relu",
    ):
        """
        Initialize the critic network.
        
        Args:
            state_size: Size of state space
            action_size: Size of action space
            hidden_sizes: List of hidden layer sizes
            activation: Activation function
        """
        super().__init__()
        
        layers = []
        prev_size = state_size + action_size
        
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            if activation == "relu":
                layers.append(nn.ReLU())
            elif activation == "tanh":
                layers.append(nn.Tanh())
            prev_size = hidden_size
            
        layers.append(nn.Linear(prev_size, 1))
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Forward pass through the critic network."""
        x = torch.cat([state, action], dim=-1)
        return self.network(x)


class OrnsteinUhlenbeckNoise:
    """Ornstein-Uhlenbeck noise for exploration in continuous action spaces."""
    
    def __init__(
        self,
        action_size: int,
        mu: float = 0.0,
        theta: float = 0.15,
        sigma: float = 0.2,
    ):
        """
        Initialize OU noise.
        
        Args:
            action_size: Size of action space
            mu: Mean of the noise
            theta: Rate of mean reversion
            sigma: Volatility
        """
        self.action_size = action_size
        self.mu = mu
        self.theta = theta
        self.sigma = sigma
        self.reset()
        
    def reset(self) -> None:
        """Reset the noise state."""
        self.state = np.ones(self.action_size) * self.mu
        
    def sample(self) -> np.ndarray:
        """Sample noise."""
        dx = self.theta * (self.mu - self.state) + self.sigma * np.random.randn(
            self.action_size
        )
        self.state += dx
        return self.state


class MADDPGAgent:
    """
    Multi-Agent Deep Deterministic Policy Gradient agent.
    
    This agent implements MADDPG for competitive multi-agent scenarios.
    """
    
    def __init__(
        self,
        agent_id: int,
        state_size: int,
        action_size: int,
        num_agents: int,
        learning_rate_actor: float = 0.001,
        learning_rate_critic: float = 0.001,
        gamma: float = 0.99,
        tau: float = 0.005,
        buffer_size: int = 100000,
        batch_size: int = 256,
        device: Optional[str] = None,
        **network_kwargs,
    ):
        """
        Initialize the MADDPG agent.
        
        Args:
            agent_id: Unique identifier for this agent
            state_size: Size of state space
            action_size: Size of action space
            num_agents: Total number of agents
            learning_rate_actor: Learning rate for actor
            learning_rate_critic: Learning rate for critic
            gamma: Discount factor
            tau: Soft update parameter
            buffer_size: Size of replay buffer
            batch_size: Batch size for training
            device: Device to run on
            **network_kwargs: Additional network arguments
        """
        self.agent_id = agent_id
        self.state_size = state_size
        self.action_size = action_size
        self.num_agents = num_agents
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        
        # Set device
        if device is None:
            if torch.cuda.is_available():
                self.device = "cuda"
            elif torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        else:
            self.device = device
            
        # Initialize networks
        self.actor = ActorNetwork(
            state_size, action_size, **network_kwargs
        ).to(self.device)
        
        self.critic = CriticNetwork(
            state_size * num_agents, action_size * num_agents, **network_kwargs
        ).to(self.device)
        
        self.target_actor = ActorNetwork(
            state_size, action_size, **network_kwargs
        ).to(self.device)
        
        self.target_critic = CriticNetwork(
            state_size * num_agents, action_size * num_agents, **network_kwargs
        ).to(self.device)
        
        # Copy weights to target networks
        self.target_actor.load_state_dict(self.actor.state_dict())
        self.target_critic.load_state_dict(self.critic.state_dict())
        
        # Initialize optimizers
        self.actor_optimizer = optim.Adam(
            self.actor.parameters(), lr=learning_rate_actor
        )
        self.critic_optimizer = optim.Adam(
            self.critic.parameters(), lr=learning_rate_critic
        )
        
        # Initialize noise
        self.noise = OrnsteinUhlenbeckNoise(action_size)
        
        # Training statistics
        self.training_step = 0
        
    def select_action(
        self,
        state: np.ndarray,
        add_noise: bool = True,
        training: bool = True,
    ) -> np.ndarray:
        """
        Select an action using the actor network.
        
        Args:
            state: Current state
            add_noise: Whether to add exploration noise
            training: Whether in training mode
            
        Returns:
            Selected action
        """
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            action = self.actor(state_tensor).cpu().numpy().flatten()
            
        if training and add_noise:
            noise = self.noise.sample()
            action += noise
            
        return np.clip(action, -1, 1)
        
    def reset_noise(self) -> None:
        """Reset the exploration noise."""
        self.noise.reset()
        
    def train(
        self,
        experiences: List[Tuple],
        other_agents: List["MADDPGAgent"],
    ) -> Dict[str, float]:
        """
        Train the agent on a batch of experiences.
        
        Args:
            experiences: List of (states, actions, rewards, next_states, dones)
            other_agents: List of other agents for centralized training
            
        Returns:
            Dictionary of training metrics
        """
        if len(experiences) < self.batch_size:
            return {}
            
        # Sample batch
        batch = random.sample(experiences, self.batch_size)
        
        # Unpack batch
        states = torch.FloatTensor([e[0] for e in batch]).to(self.device)
        actions = torch.FloatTensor([e[1] for e in batch]).to(self.device)
        rewards = torch.FloatTensor([e[2] for e in batch]).to(self.device)
        next_states = torch.FloatTensor([e[3] for e in batch]).to(self.device)
        dones = torch.BoolTensor([e[4] for e in batch]).to(self.device)
        
        # Get agent-specific data
        agent_states = states[:, self.agent_id * self.state_size:(self.agent_id + 1) * self.state_size]
        agent_actions = actions[:, self.agent_id * self.action_size:(self.agent_id + 1) * self.action_size]
        agent_rewards = rewards[:, self.agent_id]
        agent_next_states = next_states[:, self.agent_id * self.state_size:(self.agent_id + 1) * self.state_size]
        agent_dones = dones[:, self.agent_id]
        
        # Train critic
        with torch.no_grad():
            # Get next actions from all agents
            next_actions = []
            for i, agent in enumerate(other_agents + [self]):
                if i == self.agent_id:
                    next_action = self.target_actor(agent_next_states)
                else:
                    other_next_states = next_states[:, i * self.state_size:(i + 1) * self.state_size]
                    next_action = agent.target_actor(other_next_states)
                next_actions.append(next_action)
            
            next_actions = torch.cat(next_actions, dim=1)
            target_q = self.target_critic(next_states, next_actions).squeeze()
            target_q = agent_rewards + (self.gamma * target_q * ~agent_dones)
            
        current_q = self.critic(states, actions).squeeze()
        critic_loss = F.mse_loss(current_q, target_q)
        
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
        
        # Train actor
        predicted_actions = self.actor(agent_states)
        
        # Get actions from other agents
        other_actions = []
        for i, agent in enumerate(other_agents):
            other_states = states[:, i * self.state_size:(i + 1) * self.state_size]
            other_action = agent.actor(other_states).detach()
            other_actions.append(other_action)
            
        # Combine actions
        all_actions = other_actions[:self.agent_id] + [predicted_actions] + other_actions[self.agent_id:]
        all_actions = torch.cat(all_actions, dim=1)
        
        actor_loss = -self.critic(states, all_actions).mean()
        
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        
        # Soft update target networks
        self.soft_update(self.target_actor, self.actor)
        self.soft_update(self.target_critic, self.critic)
        
        self.training_step += 1
        
        return {
            "critic_loss": critic_loss.item(),
            "actor_loss": actor_loss.item(),
        }
        
    def soft_update(self, target: nn.Module, source: nn.Module) -> None:
        """
        Soft update target network.
        
        Args:
            target: Target network
            source: Source network
        """
        for target_param, param in zip(target.parameters(), source.parameters()):
            target_param.data.copy_(
                self.tau * param.data + (1.0 - self.tau) * target_param.data
            )
            
    def save(self, filepath: str) -> None:
        """Save the agent's state."""
        state = {
            "actor_state_dict": self.actor.state_dict(),
            "critic_state_dict": self.critic.state_dict(),
            "target_actor_state_dict": self.target_actor.state_dict(),
            "target_critic_state_dict": self.target_critic.state_dict(),
            "actor_optimizer_state_dict": self.actor_optimizer.state_dict(),
            "critic_optimizer_state_dict": self.critic_optimizer.state_dict(),
            "training_step": self.training_step,
        }
        torch.save(state, filepath)
        
    def load(self, filepath: str) -> None:
        """Load the agent's state."""
        state = torch.load(filepath, map_location=self.device)
        
        self.actor.load_state_dict(state["actor_state_dict"])
        self.critic.load_state_dict(state["critic_state_dict"])
        self.target_actor.load_state_dict(state["target_actor_state_dict"])
        self.target_critic.load_state_dict(state["target_critic_state_dict"])
        self.actor_optimizer.load_state_dict(state["actor_optimizer_state_dict"])
        self.critic_optimizer.load_state_dict(state["critic_optimizer_state_dict"])
        self.training_step = state["training_step"]
