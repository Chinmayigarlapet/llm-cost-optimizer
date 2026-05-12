"""
Analytics and reporting module.

This module provides the Analyzer class for analyzing logged LLM queries,
including cost tracking, response time metrics, and model usage statistics.
"""
import os
import pandas as pd
from config import LOG_FILE

class Analyzer:
    """
    Analyzes LLM query logs to provide insights and statistics.
    
    This class reads query logs and provides various analytics including
    total cost, average response times, and model usage statistics.
    """

    def __init__(self, log_file: str | None = None):
        """
        Initialize the Analyzer.
        
        Args:
            log_file: Optional path to the log CSV file. If not provided, uses the
                     default location from config.
        """
        self.log_file = log_file or LOG_FILE

    def _load_data(self) -> pd.DataFrame:
        """
        Load query log data from the CSV file.
        
        Returns:
            A pandas DataFrame containing the log data. Returns an empty DataFrame
            if the log file doesn't exist.
        """
        if not os.path.exists(self.log_file):
            return pd.DataFrame()
        return pd.read_csv(self.log_file)

    def preview(self, count: int = 5) -> pd.DataFrame:
        """
        Get a preview of the most recent log entries.
        
        Args:
            count: Number of recent entries to return. Defaults to 5.
        
        Returns:
            A pandas DataFrame with the requested number of rows.
        """
        df = self._load_data()
        return df.head(count)

    def total_cost(self) -> float:
        """
        Calculate the total cost of all logged queries.
        
        Returns:
            The sum of all costs in the log file as a float. Returns 0.0 if
            the log file is empty or doesn't exist.
        """
        df = self._load_data()
        return float(df["cost"].sum()) if not df.empty else 0.0

    def avg_response_time_by_model(self) -> pd.Series:
        """
        Calculate average response time for each model.
        
        Returns:
            A pandas Series with model names as index and average response times
            as values. Returns an empty Series if no data is available.
        """
        df = self._load_data()
        return df.groupby("model")["time"].mean() if not df.empty else pd.Series(dtype=float)

    def model_usage_counts(self) -> pd.Series:
        """
        Get the number of times each model was used.
        
        Returns:
            A pandas Series with model names as index and usage counts as values.
            Returns an empty Series if no data is available.
        """
        df = self._load_data()
        return df["model"].value_counts() if not df.empty else pd.Series(dtype=int)
