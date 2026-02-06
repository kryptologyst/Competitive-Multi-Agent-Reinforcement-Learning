"""
Logging utilities for competitive MARL training.

This module provides structured logging capabilities for tracking training
progress, metrics, and debugging information.
"""

import logging
import sys
from pathlib import Path
from typing import Optional, Dict, Any
from datetime import datetime
import json


def setup_logging(
    log_level: str = "INFO",
    log_file: Optional[Path] = None,
    log_format: Optional[str] = None,
) -> logging.Logger:
    """
    Set up logging configuration.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Path to log file (if None, logs to console only)
        log_format: Custom log format string
        
    Returns:
        Configured logger
    """
    if log_format is None:
        log_format = (
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
        
    # Create logger
    logger = logging.getLogger("competitive_marl")
    logger.setLevel(getattr(logging, log_level.upper()))
    
    # Clear existing handlers
    logger.handlers.clear()
    
    # Create formatter
    formatter = logging.Formatter(log_format)
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, log_level.upper()))
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (if specified)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(getattr(logging, log_level.upper()))
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        
    return logger


class MetricsLogger:
    """
    Logger for tracking training metrics and statistics.
    
    This class provides structured logging of training metrics,
    evaluation scores, and other relevant statistics.
    """
    
    def __init__(
        self,
        log_file: Optional[Path] = None,
        log_frequency: int = 10,
    ):
        """
        Initialize the metrics logger.
        
        Args:
            log_file: Path to log file for metrics
            log_frequency: Frequency of logging (every N episodes)
        """
        self.log_file = log_file
        self.log_frequency = log_frequency
        self.metrics_history = []
        
        if self.log_file is not None:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)
            
    def log_episode(
        self,
        episode: int,
        rewards: list,
        length: int,
        losses: Optional[list] = None,
        **kwargs,
    ) -> None:
        """
        Log episode metrics.
        
        Args:
            episode: Episode number
            rewards: List of rewards for each agent
            length: Episode length
            losses: List of losses (if available)
            **kwargs: Additional metrics to log
        """
        metrics = {
            "episode": episode,
            "timestamp": datetime.now().isoformat(),
            "rewards": rewards,
            "length": length,
            "total_reward": sum(rewards),
            "mean_reward": np.mean(rewards),
            "std_reward": np.std(rewards),
        }
        
        if losses is not None:
            metrics["losses"] = losses
            metrics["mean_loss"] = np.mean(losses) if losses else 0.0
            
        # Add additional metrics
        metrics.update(kwargs)
        
        # Store metrics
        self.metrics_history.append(metrics)
        
        # Log to file if specified
        if self.log_file is not None and episode % self.log_frequency == 0:
            self._write_to_file(metrics)
            
    def log_evaluation(
        self,
        episode: int,
        eval_scores: Dict[str, Any],
        **kwargs,
    ) -> None:
        """
        Log evaluation metrics.
        
        Args:
            episode: Episode number
            eval_scores: Evaluation scores dictionary
            **kwargs: Additional metrics to log
        """
        metrics = {
            "episode": episode,
            "timestamp": datetime.now().isoformat(),
            "type": "evaluation",
            "scores": eval_scores,
        }
        
        # Add additional metrics
        metrics.update(kwargs)
        
        # Store metrics
        self.metrics_history.append(metrics)
        
        # Log to file if specified
        if self.log_file is not None:
            self._write_to_file(metrics)
            
    def _write_to_file(self, metrics: Dict[str, Any]) -> None:
        """
        Write metrics to file.
        
        Args:
            metrics: Metrics dictionary to write
        """
        with open(self.log_file, "a") as f:
            f.write(json.dumps(metrics) + "\n")
            
    def get_summary(self) -> Dict[str, Any]:
        """
        Get summary statistics from logged metrics.
        
        Returns:
            Dictionary of summary statistics
        """
        if not self.metrics_history:
            return {}
            
        # Filter training episodes
        training_episodes = [
            m for m in self.metrics_history 
            if m.get("type") != "evaluation"
        ]
        
        if not training_episodes:
            return {}
            
        # Calculate summary statistics
        rewards = [m["rewards"] for m in training_episodes]
        lengths = [m["length"] for m in training_episodes]
        
        summary = {
            "total_episodes": len(training_episodes),
            "mean_length": np.mean(lengths),
            "std_length": np.std(lengths),
            "min_length": np.min(lengths),
            "max_length": np.max(lengths),
        }
        
        # Per-agent statistics
        num_agents = len(rewards[0]) if rewards else 0
        for i in range(num_agents):
            agent_rewards = [r[i] for r in rewards]
            summary[f"agent_{i}"] = {
                "mean_reward": np.mean(agent_rewards),
                "std_reward": np.std(agent_rewards),
                "min_reward": np.min(agent_rewards),
                "max_reward": np.max(agent_rewards),
            }
            
        return summary
        
    def save_history(self, filepath: Path) -> None:
        """
        Save metrics history to file.
        
        Args:
            filepath: Path to save the history
        """
        with open(filepath, "w") as f:
            json.dump(self.metrics_history, f, indent=2)
            
    def load_history(self, filepath: Path) -> None:
        """
        Load metrics history from file.
        
        Args:
            filepath: Path to load the history from
        """
        with open(filepath, "r") as f:
            self.metrics_history = json.load(f)


# Import numpy for metrics calculations
import numpy as np
