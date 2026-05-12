"""
Optimization strategy module.

Encapsulates the scoring logic for model selection tradeoffs
between cost and performance.
"""
from typing import Dict
from dataclasses import dataclass
from cost_estimator import ModelConfig


@dataclass
class ModelScores:
    """
    Scores for a single model across different dimensions.
    
    Attributes:
        cost_score: Normalized cost score (higher = cheaper).
        performance_score: Normalized performance score (higher = faster).
        combined_score: Weighted combination of cost and performance.
    """
    cost_score: float
    performance_score: float
    combined_score: float


class OptimizationStrategy:
    """
    Scores models based on cost/performance tradeoffs.
    
    Encapsulates the logic for combining cost and performance metrics
    into a single optimization score based on user policy preferences.
    """
    
    def score_models(
        self,
        model_configs: Dict[str, ModelConfig],
        cost_estimates: Dict[str, float],
        cost_priority: float = 0.7
    ) -> Dict[str, ModelScores]:
        """
        Score all models based on cost and performance.
        
        Args:
            model_configs: Dictionary of model configurations.
            cost_estimates: Dictionary mapping model names to estimated costs.
            cost_priority: Weight for cost vs performance (0.0 = performance only, 
                          1.0 = cost only). Defaults to 0.7 (cost-focused).
        
        Returns:
            Dictionary mapping model names to their computed scores.
        """
        scores = {}
        
        # Normalize costs to 0-1 scale (lower cost = higher score)
        max_cost = max(cost_estimates.values()) if cost_estimates else 1.0
        min_cost = min(cost_estimates.values()) if cost_estimates else 0.0
        cost_range = max_cost - min_cost if max_cost > min_cost else 1.0
        
        # Normalize performance (tokens per second)
        tokens_per_second = [m.estimated_tokens_per_second for m in model_configs.values()]
        max_perf = max(tokens_per_second) if tokens_per_second else 1.0
        
        for key, model in model_configs.items():
            # Cost score: inverted (high cost = low score, low cost = high score)
            cost = cost_estimates.get(model.name, max_cost)
            cost_score = 1.0 - ((cost - min_cost) / cost_range) if cost_range > 0 else 0.5
            
            # Performance score: normalized token per second
            perf_score = model.estimated_tokens_per_second / max_perf if max_perf > 0 else 0.5
            
            # Weighted combination based on priority
            combined = cost_priority * cost_score + (1 - cost_priority) * perf_score
            
            scores[key] = ModelScores(
                cost_score=cost_score,
                performance_score=perf_score,
                combined_score=combined
            )
        
        return scores
    
    def select_best_model(
        self,
        model_configs: Dict[str, ModelConfig],
        cost_estimates: Dict[str, float],
        cost_priority: float = 0.7
    ) -> str:
        """
        Select the model with the best combined score.
        
        Args:
            model_configs: Dictionary of model configurations.
            cost_estimates: Dictionary mapping model names to estimated costs.
            cost_priority: Weight for cost vs performance.
        
        Returns:
            The name of the best-scoring model.
        """
        scores = self.score_models(model_configs, cost_estimates, cost_priority)
        best_key = max(scores, key=lambda k: scores[k].combined_score)
        return model_configs[best_key].name
