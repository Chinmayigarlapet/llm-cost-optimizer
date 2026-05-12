"""
API module for handling Groq LLM interactions.

This module provides the GroqAPI class to manage API calls to the Groq service,
including response retrieval and response time measurement.
"""
import os
import time
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

class GroqAPI:
    """
    A client for interacting with the Groq LLM API.
    
    This class handles authentication and communication with the Groq API.
    It tracks response times and returns formatted replies.
    """

    def __init__(self, api_key: str | None = None):
        """
        Initialize the GroqAPI client.
        
        Args:
            api_key: Optional API key string. If not provided, loads from GROQ_API_KEY environment variable.
        
        Raises:
            ValueError: If no API key is found in the parameter or environment variable.
        """
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError("GROQ_API_KEY environment variable is required to use the Groq API.")
        self.client = Groq(api_key=self.api_key)

    def ask(self, query: str, model: str = "llama-3.3-70b-versatile") -> dict | None:
        """
        Send a query to the Groq LLM and get a response.
        
        Args:
            query: The user's query to send to the model.
            model: The model to use for processing. Defaults to llama-3.3-70b-versatile.
        
        Returns:
            A dictionary containing:
                - "reply": The model's text response.
                - "time": The response time in seconds, rounded to 2 decimal places.
            Returns None if the API call fails.
        """
        # Record the start time to measure response duration
        start = time.time()
        
        try:
            # Make API call to Groq with the query and specified model
            response = self.client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": query}],
            )
            
            # Record the end time
            end = time.time()

            # Extract the reply content from the API response
            reply = response.choices[0].message.content

            return {
                "reply": reply,
                "time": round(end - start, 2),
            }
        
        except Exception as e:
            print(f"❌ API Error: {e}")
            return None
