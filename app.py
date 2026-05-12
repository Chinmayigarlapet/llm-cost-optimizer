"""
Main entry point for the LLM Cost Optimizer CLI application.

This module initializes and runs the interactive CLI interface.
It creates a Router instance and starts the console loop.
"""
from cli_router import Router


def main() -> None:
    """
    Initialize and run the LLM Cost Optimizer CLI application.
    
    Creates a Router instance which orchestrates all services and starts
    the interactive console interface.
    """
    # Initialize the router with all service components
    router = Router()
    # Start the interactive CLI console
    router.run_console()


if __name__ == "__main__":
    main()
