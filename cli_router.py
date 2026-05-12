"""
CLI routing and command processing module.

This module provides the Router class which orchestrates the CLI interface,
routing user commands and queries to the appropriate services.
"""
import csv
import os
from datetime import datetime
from groq_client import GroqAPI
from token_counter import TokenCounter
from query_analysis import QueryAnalyzer
from cost_estimator import CostEstimator
from optimization_strategy import OptimizationStrategy
from routing_policy import RoutingPolicy, RoutingDecision
from analyzer import Analyzer
from config import LOG_FILE, MODELS

class Router:
    """
    Manages CLI command routing and orchestrates all LLM services.
    
    This class acts as the central hub for the application, routing user
    commands to appropriate handlers and managing the interaction loop.
    """
    
    def __init__(self):
        """
        Initialize the Router and all its service components.
        
        Sets up instances of GroqAPI, TokenCounter, Analyzer, and optimization components
        (QueryAnalyzer, CostEstimator, OptimizationStrategy, RoutingPolicy).
        Configures available commands and initializes the running state.
        """
        # Initialize API client for Groq LLM
        self.api = GroqAPI()
        # Initialize token counter
        self.token_counter = TokenCounter()
        # Initialize analytics analyzer
        self.analyzer = Analyzer()
        
        # Initialize optimization components with configured models
        self.query_analyzer = QueryAnalyzer()
        self.cost_estimator = CostEstimator(MODELS)
        self.optimization_strategy = OptimizationStrategy()
        self.routing_policy = RoutingPolicy(self.cost_estimator, self.optimization_strategy)
        
        # Map command strings to their handler methods
        self.commands = {
            "help": self.print_help,
            "analyze": self.print_analysis,
            "exit": self.exit,
            "quit": self.exit,
        }
        # Flag to control the main loop
        self.running = True

    def print_help(self) -> None:
        """
        Display available commands to the user.
        
        Prints a help message showing all available commands and their descriptions.
        """
        print("\nAvailable commands:")
        print("  help    - Show this help message")
        print("  analyze - Print analysis from logs.csv")
        print("  exit    - Exit the application")
        print("  quit    - Exit the application")
        print("  <query> - Send a query to the selected model")

    def print_analysis(self) -> None:
        """
        Display analysis and statistics from the query logs.
        
        Shows a preview of recent queries, total cost, average response times
        per model, and model usage counts.
        """
        print("\n📄 Preview of logs:")
        print(self.analyzer.preview())
        print("\n💰 Total Cost:")
        print(self.analyzer.total_cost())
        print("\n⚡ Avg Response Time per Model:")
        print(self.analyzer.avg_response_time_by_model())
        print("\n🤖 Model Usage Count:")
        print(self.analyzer.model_usage_counts())

    def exit(self) -> None:
        """
        Exit the application gracefully.
        
        Sets the running flag to False to stop the main loop and displays
        an exit message.
        """
        self.running = False
        print("Exiting...")

    def handle_query(self, query: str) -> None:
        """
        Process a user query and log the results.
        
        This method orchestrates the entire query processing workflow:
        1. Analyzes the query characteristics
        2. Routes to the optimal model with reasoning
        3. Sends the query to the selected model
        4. Counts tokens in input and output
        5. Calculates the cost
        6. Logs all data including routing reasoning to CSV
        7. Displays the response to the user
        
        Args:
            query: The user's query string to process.
        """
        # Analyze query and route to optimal model with reasoning
        query_features = self.query_analyzer.analyze(query)
        routing_decision = self.routing_policy.choose_model(query_features)
        print(f"🤖 Using model: {routing_decision.model_name}")
        print(f"   Reason: {routing_decision.routing_reason}")

        # Get the response from the selected model
        result = self.api.ask(query, model=routing_decision.model_name)
        model_used = routing_decision.model_name
        routing_reason = routing_decision.routing_reason

        # Try fallback models if the selected model fails
        if result is None:
            fallback_candidates = [
                model.name
                for model in self.cost_estimator.model_configs.values()
                if model.name != routing_decision.model_name
            ]
            for fallback_model in fallback_candidates:
                print(f"⚠️ Primary model failed. Trying fallback model: {fallback_model}")
                result = self.api.ask(query, model=fallback_model)
                if result is not None:
                    model_used = fallback_model
                    routing_reason = (
                        f"{routing_decision.routing_reason} (fallback from {routing_decision.model_name})"
                    )
                    break

        if result is None:
            print("Failed to get a response from all configured models. Please try again later.")
            return

        reply = result["reply"]
        response_time = result["time"]

        # Count tokens in both input and output
        input_tokens = self.token_counter.count(query)
        output_tokens = self.token_counter.count(reply)
        total_tokens = input_tokens + output_tokens
        
        # Calculate the cost based on token count and model rate
        total_cost = total_tokens * self.cost_estimator.get_cost_per_token(model_used)

        # Log query data with routing decision details for analytics
        self._log_query(
            query=query,
            model=model_used,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            response_time=response_time,
            total_cost=total_cost,
            complexity_score=routing_decision.complexity_score,
            word_count=routing_decision.word_count,
            routing_reason=routing_reason
        )

        # Display the response and cost information to the user
        print(f"LLM: {reply} (took {response_time} seconds)")
        print(f"Tokens: {total_tokens}, Cost: ${total_cost:.6f}")
    
    def _log_query(
        self,
        query: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        total_tokens: int,
        response_time: float,
        total_cost: float,
        complexity_score: float,
        word_count: int,
        routing_reason: str,
    ) -> None:
        """
        Log a query and its metadata including routing reasoning to the CSV file.
        
        This logging method captures not just what was chosen, but WHY it was chosen.
        It includes detailed token counts (input vs output) for deeper analysis.
        
        Args:
            query: The user's original query string.
            model: The name of the model used.
            input_tokens: Number of tokens in the input query.
            output_tokens: Number of tokens in the model's response.
            total_tokens: Total number of tokens used (input + output).
            response_time: Time taken for the model to respond in seconds.
            total_cost: The calculated cost for this query.
            complexity_score: Complexity score of the query (0.0-1.0).
            word_count: Number of words in the query.
            routing_reason: Human-readable explanation for model selection.
        """
        # Ensure log file has header if it's new
        file_exists = os.path.exists(LOG_FILE)
        
        with open(LOG_FILE, mode="a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            
            # Add header if this is a new file with improved analytical columns
            if not file_exists:
                writer.writerow([
                    "timestamp", "query", "model", "input_tokens", "output_tokens",
                    "total_tokens", "cost", "response_time", "word_count",
                    "complexity_score", "routing_reason"
                ])
            
            # Log the query data with decision reasoning in analytical order
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            writer.writerow([
                timestamp, query, model, input_tokens, output_tokens,
                total_tokens, f"{total_cost:.6f}", f"{response_time:.2f}", word_count,
                f"{complexity_score:.2f}", routing_reason
            ])

    def route(self, command: str) -> None:
        """
        Route a user command to the appropriate handler.
        
        Checks if the command matches a registered command, and if so,
        executes the corresponding handler. Otherwise, treats it as a query.
        
        Args:
            command: The user input string to route.
        """
        # Look up the command in the registered commands dictionary
        action = self.commands.get(command.lower())
        if action:
            # Execute the registered command handler
            action()
        else:
            # Treat unrecognized commands as queries
            self.handle_query(command)

    def run_console(self) -> None:
        """
        Start the interactive CLI console.
        
        Displays a welcome message and runs the main interactive loop,
        accepting and routing user commands until the user exits.
        """
        print("Welcome to the LLM cost optimizer CLI.")
        print("Type 'help' for available commands.")

        # Main event loop - continues until user exits
        while self.running:
            # Get user input and remove leading/trailing whitespace
            user_input = input("\nYou: ").strip()
            # Skip empty inputs
            if not user_input:
                continue
            # Route the input to appropriate handler
            self.route(user_input)
