"""
Configuration module for LLM Cost Optimizer.

This module centralizes all configuration settings including file paths,
model definitions, and optimization parameters. As the project grows,
all settings changes should happen here.
"""
import os
from cost_estimator import ModelConfig


# File paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_FILE = os.path.join(BASE_DIR, "logs.csv")

# Model configurations
MODELS = {
    "fast": ModelConfig(
        name="llama-3.1-8b-instant",
        cost_per_token=0.00001,
        estimated_tokens_per_second=50.0
    ),
    "powerful": ModelConfig(
        name="llama-3.3-70b-versatile",
        cost_per_token=0.00005,
        estimated_tokens_per_second=30.0
    )
}

# Optimization defaults
DEFAULT_COST_PRIORITY = 0.7  # 0.0 = performance only, 1.0 = cost only
DEFAULT_RESPONSE_LENGTH_ESTIMATE = 100  # tokens
