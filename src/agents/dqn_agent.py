"""
Deep Q-Network (DQN) implementation for competitive multi-agent reinforcement learning.

This module provides a modern DQN implementation with experience replay,
target networks, and epsilon-greedy exploration suitable for competitive MARL.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Tuple, List, Optional, Dict, Any
import random
from collections import deque
import pickle


class DQNNetwork(nn.Module):
    """
    Deep Q-Network architecture for competitive MARL.
    
    This network takes state observations and outputs Q-values for each action.
    """
    
    def __init__(
        self,
        input_size: int,
        output_size: int,
        hidden_sizes: List[int] = [64, 64],
        activation: str = "relu",
        dropout: float = 0.0,
    ):
        """
        Initialize the DQN network.
        
        Args:
            input_size: Size of input state vector
            output_size: Number of possible actions
            hidden_sizes: List of hidden layer sizes
            activation: Activation function ('relu', 'tanh', 'sigmoid')
            dropout: Dropout probability
        """
        super().__init__()
        
        self.input_size = input_size
        self.output_size = output_size
        self.hidden_sizes = hidden_sizes
        self.dropout = dropout
        
        # Build network layers
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            
            if activation == "relu":
                layers.append(nn.ReLU())
            elif activation == "tanh":
                layers.append(nn.Tanh())
            elif activation == "sigmoid":
                layers.append(nn.Sigmoid())
            else:
                raise ValueError(f"Unknown activation: {activation}")
                
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
                
            prev_size = hidden_size
            
        layers.append(nn.Linear(prev_size, output_size))
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            x: Input state tensor
            
        Returns:
            Q-values for each action
        """
        return self.network(x)


class ExperienceReplayBuffer:
    """
    Experience replay buffer for storing and sampling transitions.
    
    This buffer stores (state, action, reward, next_state, done) tuples
    and provides random sampling for training.
    """
    
    def __init__(self, capacity: int = 10000):
        """
        Initialize the experience replay buffer.
        
        Args:
            capacity: Maximum number of transitions to store
        """
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)
        
    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """
        Add a transition to the buffer.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode terminated
        """
        self.buffer.append((state, action, reward, next_state, done))
        
    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        """
        Sample a batch of transitions.
        
        Args:
            batch_size: Number of transitions to sample
            
        Returns:
            Tuple of batched tensors (states, actions, rewards, next_states, dones)
        """
        batch = random.sample(self.buffer, batch_size)
        
        states = torch.FloatTensor([e[0] for e in batch])
        actions = torch.LongTensor([e[1] for e in batch])
        rewards = torch.FloatTensor([e[2] for e in batch])
        next_states = torch.FloatTensor([e[3] for e in batch])
        dones = torch.BoolTensor([e[4] for e in batch])
        
        return states, actions, rewards, next_states, dones
        
    def __len__(self) -> int:
        """Return the current size of the buffer."""
        return len(self.buffer)


class CompetitiveDQNAgent:
    """
    Competitive DQN agent for multi-agent reinforcement learning.
    
    This agent implements DQN with experience replay, target networks,
    and epsilon-greedy exploration suitable for competitive scenarios.
    """
    
    def __init__(
        self,
        state_size: int,
        action_size: int,
        learning_rate: float = 0.001,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 0.995,
        buffer_size: int = 10000,
        batch_size: int = 32,
        target_update_freq: int = 100,
        device: Optional[str] = None,
        **network_kwargs,
    ):
        """
        Initialize the competitive DQN agent.
        
        Args:
            state_size: Size of state space
            action_size: Size of action space
            learning_rate: Learning rate for optimizer
            gamma: Discount factor
            epsilon: Initial exploration rate
            epsilon_min: Minimum exploration rate
            epsilon_decay: Epsilon decay rate
            buffer_size: Size of experience replay buffer
            batch_size: Batch size for training
            target_update_freq: Frequency of target network updates
            device: Device to run on ('cuda', 'mps', 'cpu')
            **network_kwargs: Additional arguments for DQN network
        """
        self.state_size = state_size
        self.action_size = action_size
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        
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
        self.q_network = DQNNetwork(
            state_size, action_size, **network_kwargs
        ).to(self.device)
        
        self.target_network = DQNNetwork(
            state_size, action_size, **network_kwargs
        ).to(self.device)
        
        # Copy weights to target network
        self.target_network.load_state_dict(self.q_network.state_dict())
        
        # Initialize optimizer
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)
        
        # Initialize experience replay buffer
        self.memory = ExperienceReplayBuffer(buffer_size)
        
        # Training statistics
        self.training_step = 0
        self.loss_history = []
        
    def select_action(
        self, 
        state: np.ndarray, 
        training: bool = True
    ) -> int:
        """
        Select an action using epsilon-greedy policy.
        
        Args:
            state: Current state
            training: Whether in training mode (affects exploration)
            
        Returns:
            Selected action
        """
        if training and np.random.random() < self.epsilon:
            return np.random.choice(self.action_size)
        else:
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                q_values = self.q_network(state_tensor)
                return q_values.argmax().item()
                
    def step(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> Optional[float]:
        """
        Store experience and train the agent.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode terminated
            
        Returns:
            Loss value if training occurred, None otherwise
        """
        # Store experience
        self.memory.push(state, action, reward, next_state, done)
        
        # Train if enough experiences
        if len(self.memory) >= self.batch_size:
            return self.train()
            
        return None
        
    def train(self) -> float:
        """
        Train the agent on a batch of experiences.
        
        Returns:
            Training loss
        """
        # Sample batch from memory
        states, actions, rewards, next_states, dones = self.memory.sample(
            self.batch_size
        )
        
        # Move to device
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)
        
        # Current Q-values
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
        
        # Next Q-values from target network
        with torch.no_grad():
            next_q_values = self.target_network(next_states).max(1)[0]
            target_q_values = rewards + (self.gamma * next_q_values * ~dones)
            
        # Compute loss
        loss = nn.MSELoss()(current_q_values.squeeze(), target_q_values)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Update target network
        self.training_step += 1
        if self.training_step % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
            
        # Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
            
        # Store loss
        loss_value = loss.item()
        self.loss_history.append(loss_value)
        
        return loss_value
        
    def save(self, filepath: str) -> None:
        """
        Save the agent's state.
        
        Args:
            filepath: Path to save the agent
        """
        state = {
            "q_network_state_dict": self.q_network.state_dict(),
            "target_network_state_dict": self.target_network.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "epsilon": self.epsilon,
            "training_step": self.training_step,
            "loss_history": self.loss_history,
        }
        torch.save(state, filepath)
        
    def load(self, filepath: str) -> None:
        """
        Load the agent's state.
        
        Args:
            filepath: Path to load the agent from
        """
        state = torch.load(filepath, map_location=self.device)
        
        self.q_network.load_state_dict(state["q_network_state_dict"])
        self.target_network.load_state_dict(state["target_network_state_dict"])
        self.optimizer.load_state_dict(state["optimizer_state_dict"])
        self.epsilon = state["epsilon"]
        self.training_step = state["training_step"]
        self.loss_history = state["loss_history"]
        
    def get_q_values(self, state: np.ndarray) -> np.ndarray:
        """
        Get Q-values for all actions in a given state.
        
        Args:
            state: State to evaluate
            
        Returns:
            Q-values for all actions
        """
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.q_network(state_tensor)
            return q_values.cpu().numpy().flatten()
