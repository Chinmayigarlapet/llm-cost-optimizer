"""
Cost estimation module.

Provides pricing information and cost estimation for LLM queries
based on model configurations and token counts.
"""
from typing import Dict
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    """
    Configuration for a single LLM model.
    
    Attributes:
        name: Model identifier/name.
        cost_per_token: Cost per token in USD.
        estimated_tokens_per_second: Rough performance metric.
    """
    name: str
    cost_per_token: float
    estimated_tokens_per_second: float


class CostEstimator:
    """
    Estimates costs for LLM queries based on model pricing and token counts.
    
    Responsible only for pricing logic and cost calculations.
    Does not handle model selection or optimization strategy.
    """
    
    def __init__(self, model_configs: Dict[str, ModelConfig]):
        """
        Initialize the cost estimator with model configurations.
        
        Args:
            model_configs: Dictionary mapping model keys to ModelConfig objects.
        """
        self.model_configs = model_configs
    
    def get_cost_per_token(self, model_name: str) -> float:
        """
        Get the cost per token for a specific model.
        
        Args:
            model_name: The model name to get cost for.
            
        Returns:
            Cost per token in USD, or default (0.0001) if model not found.
        """
        for model in self.model_configs.values():
            if model.name == model_name:
                return model.cost_per_token
        return 0.0001  # Default fallback
    
    def estimate_cost(
        self,
        model_name: str,
        input_tokens: float,
        response_length_estimate: int = 100
    ) -> float:
        """
        Estimate the cost for a query/response pair on a specific model.
        
        Args:
            model_name: The model to estimate cost for.
            input_tokens: Estimated number of input tokens.
            response_length_estimate: Estimated response token length. Defaults to 100.
            
        Returns:
            Estimated cost in USD.
        """
        total_tokens = input_tokens + response_length_estimate
        rate = self.get_cost_per_token(model_name)
        return total_tokens * rate
    
    def estimate_cost_all_models(
        self,
        input_tokens: float,
        response_length_estimate: int = 100
    ) -> Dict[str, float]:
        """
        Estimate costs for all models for a given input.
        
        Args:
            input_tokens: Estimated number of input tokens.
            response_length_estimate: Estimated response token length.
            
        Returns:
            Dictionary mapping model names to estimated costs.
        """
        return {
            model.name: self.estimate_cost(model.name, input_tokens, response_length_estimate)
            for model in self.model_configs.values()
        }
