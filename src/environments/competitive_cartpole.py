"""
Competitive CartPole Environment for Multi-Agent Reinforcement Learning.

This module implements a competitive version of CartPole where two agents
compete for control of the same cart, with opposing objectives.
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from typing import Dict, List, Tuple, Any, Optional
import torch


class CompetitiveCartPoleEnv(gym.Env):
    """
    Competitive CartPole environment where two agents compete for control.
    
    In this environment:
    - Agent 1 tries to balance the pole (original CartPole objective)
    - Agent 2 tries to destabilize the pole (opposite objective)
    - Both agents act simultaneously on the same cart
    - The joint action determines the final force applied to the cart
    """
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}
    
    def __init__(
        self,
        render_mode: Optional[str] = None,
        max_episode_steps: int = 500,
        force_magnitude: float = 10.0,
        competitive_factor: float = 0.5,
    ):
        """
        Initialize the competitive CartPole environment.
        
        Args:
            render_mode: Rendering mode ('human' or 'rgb_array')
            max_episode_steps: Maximum steps per episode
            force_magnitude: Magnitude of force applied to cart
            competitive_factor: How much each agent's action affects the final force
        """
        super().__init__()
        
        self.render_mode = render_mode
        self.max_episode_steps = max_episode_steps
        self.force_magnitude = force_magnitude
        self.competitive_factor = competitive_factor
        
        # CartPole physics parameters
        self.gravity = 9.8
        self.cartmass = 1.0
        self.polemass = 0.1
        self.total_mass = self.polemass + self.cartmass
        self.length = 0.5  # actually half the pole's length
        self.polemass_length = self.polemass * self.length
        self.force_mag = force_magnitude
        self.tau = 0.02  # seconds between state updates
        
        # Angle at which to fail the episode
        self.theta_threshold_radians = 12 * 2 * np.pi / 360
        self.x_threshold = 2.4
        
        # Action space: each agent can choose left (0) or right (1)
        self.action_space = spaces.Discrete(2)
        
        # Observation space: [x, x_dot, theta, theta_dot]
        high = np.array([
            self.x_threshold * 2,
            np.finfo(np.float32).max,
            self.theta_threshold_radians * 2,
            np.finfo(np.float32).max,
        ], dtype=np.float32)
        
        self.observation_space = spaces.Box(-high, high, dtype=np.float32)
        
        # Initialize state
        self.state = None
        self.steps_beyond_terminated = None
        self.episode_steps = 0
        
    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the environment to initial state."""
        super().reset(seed=seed)
        
        # Random initial state
        self.state = self.np_random.uniform(low=-0.05, high=0.05, size=(4,))
        self.steps_beyond_terminated = None
        self.episode_steps = 0
        
        if self.render_mode == "human":
            self.render()
            
        return np.array(self.state, dtype=np.float32), {}
    
    def step(
        self, 
        action: Tuple[int, int]
    ) -> Tuple[np.ndarray, Tuple[float, float], bool, bool, Dict[str, Any]]:
        """
        Execute one time step in the environment.
        
        Args:
            action: Tuple of (agent1_action, agent2_action) where each is 0 or 1
            
        Returns:
            observation: Current state
            rewards: Tuple of (agent1_reward, agent2_reward)
            terminated: Whether episode is terminated
            truncated: Whether episode is truncated
            info: Additional information
        """
        if not isinstance(action, tuple) or len(action) != 2:
            raise ValueError("Action must be a tuple of (agent1_action, agent2_action)")
            
        agent1_action, agent2_action = action
        
        # Convert actions to forces
        # Agent 1: 0 -> -force, 1 -> +force (tries to balance)
        # Agent 2: 0 -> +force, 1 -> -force (tries to destabilize)
        force1 = self.force_mag if agent1_action == 1 else -self.force_mag
        force2 = -self.force_mag if agent2_action == 1 else self.force_mag
        
        # Combine forces with competitive factor
        total_force = (
            force1 * self.competitive_factor + 
            force2 * (1 - self.competitive_factor)
        )
        
        # Apply physics
        x, x_dot, theta, theta_dot = self.state
        
        costheta = np.cos(theta)
        sintheta = np.sin(theta)
        
        temp = (
            total_force + self.polemass_length * theta_dot**2 * sintheta
        ) / self.total_mass
        
        thetaacc = (self.gravity * sintheta - costheta * temp) / (
            self.length * (4.0 / 3.0 - self.polemass * costheta**2 / self.total_mass)
        )
        
        xacc = temp - self.polemass_length * thetaacc * costheta / self.total_mass
        
        # Update state
        x = x + self.tau * x_dot
        x_dot = x_dot + self.tau * xacc
        theta = theta + self.tau * theta_dot
        theta_dot = theta_dot + self.tau * thetaacc
        
        self.state = (x, x_dot, theta, theta_dot)
        self.episode_steps += 1
        
        # Check termination conditions
        terminated = bool(
            x < -self.x_threshold
            or x > self.x_threshold
            or theta < -self.theta_threshold_radians
            or theta > self.theta_threshold_radians
        )
        
        truncated = self.episode_steps >= self.max_episode_steps
        
        # Calculate rewards
        # Agent 1 gets positive reward for staying balanced
        # Agent 2 gets positive reward for causing failure
        if not terminated:
            agent1_reward = 1.0  # Reward for staying alive
            agent2_reward = 0.0  # No immediate reward for agent 2
        else:
            agent1_reward = 0.0  # No reward for failure
            agent2_reward = 1.0  # Reward for causing failure
            
        # Add small penalty for being far from center (encourages staying balanced)
        distance_penalty = -0.01 * (abs(x) + abs(theta))
        agent1_reward += distance_penalty
        agent2_reward -= distance_penalty  # Agent 2 wants to be far from center
        
        info = {
            "agent1_action": agent1_action,
            "agent2_action": agent2_action,
            "total_force": total_force,
            "episode_steps": self.episode_steps,
        }
        
        if self.render_mode == "human":
            self.render()
            
        return (
            np.array(self.state, dtype=np.float32),
            (agent1_reward, agent2_reward),
            terminated,
            truncated,
            info,
        )
    
    def render(self):
        """Render the environment."""
        if self.render_mode == "human":
            # Simple text-based rendering
            x, _, theta, _ = self.state
            print(f"CartPole - x: {x:.3f}, theta: {theta:.3f}, steps: {self.episode_steps}")
    
    def close(self):
        """Close the environment."""
        pass


def make_competitive_cartpole_env(
    render_mode: Optional[str] = None,
    **kwargs
) -> CompetitiveCartPoleEnv:
    """Create a competitive CartPole environment."""
    return CompetitiveCartPoleEnv(render_mode=render_mode, **kwargs)
