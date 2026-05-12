"""
Query analysis module.

Analyzes user queries to extract features and characteristics
that inform model selection and cost estimation.
"""
from dataclasses import dataclass


@dataclass
class QueryFeatures:
    """
    Extracted features from a user query.
    
    Attributes:
        word_count: Number of words in the query.
        complexity: Normalized complexity score (0.0-1.0) based on query characteristics.
        estimated_input_tokens: Rough token estimate for the input query.
    """
    word_count: int
    complexity: float
    estimated_input_tokens: float


class QueryAnalyzer:
    """
    Analyzes queries to extract features used in optimization decisions.
    
    Provides a clean interface for understanding query characteristics
    without coupling analysis logic to routing or cost estimation.
    """
    
    def analyze(self, query: str) -> QueryFeatures:
        """
        Analyze a query and extract its features.
        
        Args:
            query: The user's query string.
        
        Returns:
            QueryFeatures object containing complexity and token estimates.
        """
        # Simple heuristic: word count indicates complexity
        word_count = len(query.split())
        complexity_score = min(word_count / 10.0, 1.0)  # Normalize to 0-1
        
        # Rough token estimation (words typically map to ~1.3 tokens)
        estimated_tokens = word_count * 1.3
        
        return QueryFeatures(
            word_count=word_count,
            complexity=complexity_score,
            estimated_input_tokens=estimated_tokens
        )
