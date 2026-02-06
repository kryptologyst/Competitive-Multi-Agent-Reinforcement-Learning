"""
Utility functions for seeding and reproducibility.

This module provides functions to set random seeds across different libraries
to ensure reproducible results in competitive MARL experiments.
"""

import random
import numpy as np
import torch
import os
from typing import Optional


def set_seed(seed: int, deterministic: bool = True) -> None:
    """
    Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value
        deterministic: Whether to use deterministic algorithms (slower but reproducible)
    """
    # Python random
    random.seed(seed)
    
    # NumPy
    np.random.seed(seed)
    
    # PyTorch
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # Set deterministic algorithms
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        
    # Set environment variables for additional reproducibility
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    
    # Set PyTorch to use deterministic algorithms
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


def set_env_seed(env, seed: Optional[int] = None) -> None:
    """
    Set seed for a Gymnasium environment.
    
    Args:
        env: Gymnasium environment
        seed: Random seed (if None, uses current numpy random state)
    """
    if seed is not None:
        env.reset(seed=seed)
    else:
        env.reset(seed=np.random.randint(0, 2**32))


def get_random_state() -> dict:
    """
    Get current random state for all libraries.
    
    Returns:
        Dictionary containing random states
    """
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    }


def set_random_state(state: dict) -> None:
    """
    Set random state for all libraries.
    
    Args:
        state: Dictionary containing random states
    """
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    
    if state["torch_cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(state["torch_cuda"])
