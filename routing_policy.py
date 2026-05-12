"""
Routing policy module.

Defines the policy for selecting which model to use for a given query.
"""
from dataclasses import dataclass
from query_analysis import QueryFeatures
from cost_estimator import ModelConfig, CostEstimator
from optimization_strategy import OptimizationStrategy


@dataclass
class RoutingDecision:
    """
    Records a model selection decision with full reasoning.
    
    Attributes:
        model_name: The name of the selected model.
        routing_reason: Human-readable explanation for why this model was chosen.
        complexity_score: The complexity score of the query (0.0-1.0).
        word_count: The number of words in the query.
    """
    model_name: str
    routing_reason: str
    complexity_score: float
    word_count: int


class RoutingPolicy:
    """
    Implements the policy for choosing which model to route a query to.
    
    Combines query analysis, cost estimation, and optimization strategy
    to make an informed model selection decision.
    """
    
    def __init__(
        self,
        cost_estimator: CostEstimator,
        optimization_strategy: OptimizationStrategy
    ):
        """
        Initialize the routing policy.
        
        Args:
            cost_estimator: CostEstimator instance for cost calculations.
            optimization_strategy: OptimizationStrategy instance for scoring.
        """
        self.cost_estimator = cost_estimator
        self.optimization_strategy = optimization_strategy
    
    def choose_model(
        self,
        query_features: QueryFeatures,
        cost_priority: float = 0.7
    ) -> RoutingDecision:
        """
        Choose the best model for a query based on its features and policy.
        
        Args:
            query_features: Extracted features from the query (from QueryAnalyzer).
            cost_priority: Weight for cost vs performance (0.0-1.0).
        
        Returns:
            RoutingDecision containing the selected model and reasoning.
        """
        # Estimate costs for all models given the query
        cost_estimates = self.cost_estimator.estimate_cost_all_models(
            input_tokens=query_features.estimated_input_tokens
        )
        
        # Get scores for all models
        scores = self.optimization_strategy.score_models(
            model_configs=self.cost_estimator.model_configs,
            cost_estimates=cost_estimates,
            cost_priority=cost_priority
        )
        
        # Find the best model
        best_key = max(scores, key=lambda k: scores[k].combined_score)
        best_model = self.cost_estimator.model_configs[best_key]
        best_scores = scores[best_key]
        
        # Generate reasoning based on complexity and decision factors
        if query_features.complexity >= 0.7:
            base_reason = "High complexity query"
        elif query_features.complexity >= 0.4:
            base_reason = "Medium complexity query"
        else:
            base_reason = "Low complexity query"
        
        # Add cost/performance reasoning
        if cost_priority >= 0.8:
            detail = " → prioritizing cost efficiency"
        elif cost_priority >= 0.5:
            detail = " → balancing cost and performance"
        else:
            detail = " → prioritizing performance"
        
        routing_reason = base_reason + detail
        
        return RoutingDecision(
            model_name=best_model.name,
            routing_reason=routing_reason,
            complexity_score=query_features.complexity,
            word_count=query_features.word_count
        )
