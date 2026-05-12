"""
Analysis and reporting script for LLM Cost Optimizer.

This module provides a standalone script to analyze and display statistics
from the query logs, including cost tracking and performance metrics.
"""
from analyzer import Analyzer


def main() -> None:
    """
    Run the analyzer and display comprehensive statistics.
    
    Creates an Analyzer instance and displays:
    - Preview of recent query logs
    - Total accumulated cost
    - Average response time per model
    - Model usage frequency
    """
    # Initialize the analyzer which loads data from logs.csv
    analyzer = Analyzer()

    # Display a preview of recent log entries
    print("📄 Preview:")
    print(analyzer.preview())

    # Display total cost across all logged queries
    print("\n💰 Total Cost:")
    print(analyzer.total_cost())

    # Display average response time grouped by model
    print("\n⚡ Avg Response Time per Model:")
    print(analyzer.avg_response_time_by_model())

    # Display how many times each model was used
    print("\n🤖 Model Usage Count:")
    print(analyzer.model_usage_counts())


if __name__ == "__main__":
    main()
