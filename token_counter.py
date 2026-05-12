"""
Token counting utility module.

Provides token counting functionality using tiktoken encoding.
"""
import tiktoken


class TokenCounter:
    """
    Counts tokens in text using OpenAI's standard encoding.
    
    Uses cl100k_base encoding (compatible with GPT-3.5 and GPT-4).
    """
    
    def __init__(self):
        """Initialize the token counter with cl100k_base encoding."""
        self.encoding = tiktoken.get_encoding("cl100k_base")
    
    def count(self, text: str) -> int:
        """
        Count the number of tokens in a text string.
        
        Args:
            text: The text to count tokens for.
        
        Returns:
            The number of tokens in the text.
        """
        return len(self.encoding.encode(text))
