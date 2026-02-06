"""
Utility functions for competitive MARL.

This module provides common utility functions used across the project.
"""

import numpy as np
import torch
from typing import List, Tuple, Dict, Any, Optional
import json
import pickle
from pathlib import Path


def ensure_dir(path: Path) -> Path:
    """
    Ensure directory exists, create if it doesn't.
    
    Args:
        path: Path to directory
        
    Returns:
        Path object
    """
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(data: Dict[str, Any], filepath: Path) -> None:
    """
    Save data to JSON file.
    
    Args:
        data: Data to save
        filepath: Path to save file
    """
    ensure_dir(filepath.parent)
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)


def load_json(filepath: Path) -> Dict[str, Any]:
    """
    Load data from JSON file.
    
    Args:
        filepath: Path to load file
        
    Returns:
        Loaded data
    """
    with open(filepath, 'r') as f:
        return json.load(f)


def save_pickle(data: Any, filepath: Path) -> None:
    """
    Save data to pickle file.
    
    Args:
        data: Data to save
        filepath: Path to save file
    """
    ensure_dir(filepath.parent)
    with open(filepath, 'wb') as f:
        pickle.dump(data, f)


def load_pickle(filepath: Path) -> Any:
    """
    Load data from pickle file.
    
    Args:
        filepath: Path to load file
        
    Returns:
        Loaded data
    """
    with open(filepath, 'rb') as f:
        return pickle.load(f)


def moving_average(data: List[float], window: int) -> List[float]:
    """
    Calculate moving average of data.
    
    Args:
        data: Input data
        window: Window size
        
    Returns:
        Moving average
    """
    if len(data) < window:
        return data
        
    return np.convolve(data, np.ones(window)/window, mode='valid').tolist()


def calculate_confidence_interval(
    data: List[float], 
    confidence: float = 0.95
) -> Tuple[float, float, float]:
    """
    Calculate confidence interval for data.
    
    Args:
        data: Input data
        confidence: Confidence level (default: 0.95)
        
    Returns:
        Tuple of (mean, lower_bound, upper_bound)
    """
    if not data:
        return 0.0, 0.0, 0.0
        
    data = np.array(data)
    mean = np.mean(data)
    std = np.std(data)
    n = len(data)
    
    # Calculate confidence interval
    alpha = 1 - confidence
    z_score = 1.96  # For 95% confidence interval
    
    margin_error = z_score * (std / np.sqrt(n))
    lower_bound = mean - margin_error
    upper_bound = mean + margin_error
    
    return mean, lower_bound, upper_bound


def normalize_rewards(rewards: List[float], method: str = "minmax") -> List[float]:
    """
    Normalize rewards using specified method.
    
    Args:
        rewards: Input rewards
        method: Normalization method ("minmax", "zscore", "robust")
        
    Returns:
        Normalized rewards
    """
    if not rewards:
        return rewards
        
    rewards = np.array(rewards)
    
    if method == "minmax":
        min_reward = np.min(rewards)
        max_reward = np.max(rewards)
        if max_reward == min_reward:
            return [0.0] * len(rewards)
        return ((rewards - min_reward) / (max_reward - min_reward)).tolist()
        
    elif method == "zscore":
        mean_reward = np.mean(rewards)
        std_reward = np.std(rewards)
        if std_reward == 0:
            return [0.0] * len(rewards)
        return ((rewards - mean_reward) / std_reward).tolist()
        
    elif method == "robust":
        median_reward = np.median(rewards)
        mad = np.median(np.abs(rewards - median_reward))
        if mad == 0:
            return [0.0] * len(rewards)
        return ((rewards - median_reward) / mad).tolist()
        
    else:
        raise ValueError(f"Unknown normalization method: {method}")


def get_device() -> str:
    """
    Get the best available device.
    
    Returns:
        Device string ("cuda", "mps", or "cpu")
    """
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    else:
        return "cpu"


def set_device(device: str) -> torch.device:
    """
    Set PyTorch device.
    
    Args:
        device: Device string
        
    Returns:
        PyTorch device object
    """
    if device == "auto":
        device = get_device()
        
    return torch.device(device)


def count_parameters(model: torch.nn.Module) -> int:
    """
    Count the number of trainable parameters in a model.
    
    Args:
        model: PyTorch model
        
    Returns:
        Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def format_number(num: float, precision: int = 2) -> str:
    """
    Format number with appropriate precision.
    
    Args:
        num: Number to format
        precision: Number of decimal places
        
    Returns:
        Formatted string
    """
    if abs(num) < 1e-6:
        return "0.00"
    elif abs(num) < 1e-3:
        return f"{num:.2e}"
    else:
        return f"{num:.{precision}f}"
