"""
Voyage AI Embedder for generating embeddings using Voyage-3-large model.
"""
import os
import logging
import time
import asyncio
from typing import List, Optional
import voyageai

logger = logging.getLogger(__name__)

# Global rate limiting state
# Free tier: 3 RPM = 1 request per 20 seconds
_last_request_time = 0
_min_request_interval = 20.0  # 20 seconds between requests for free tier (3 RPM)


class VoyageEmbedder:
    """
    Embedder using Voyage AI's Voyage-3-large model for content similarity.
    
    Model: voyage-3-large (content similarity)
    Dimensions: 1024
    """
    
    # Voyage-3-large embedding dimensions
    EMBEDDING_DIM = 1024
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize Voyage embedder.
        
        Args:
            api_key: Voyage API key. If not provided, will use VOYAGE_API_KEY env var.
        """
        self.api_key = api_key or os.getenv("VOYAGE_API_KEY")
        if not self.api_key:
            raise ValueError(
                "Voyage API key not found. Set VOYAGE_API_KEY environment variable "
                "or pass api_key parameter."
            )
        
        self.client = voyageai.Client(api_key=self.api_key)
        self.model = "voyage-3-large"
    
    def embed(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: List of text strings to embed
            
        Returns:
            List of embedding vectors (each is a list of floats)
            
        Raises:
            Exception: If embedding generation fails
        """
        if not texts:
            return []
        
        try:
            # Global rate limiting: wait if needed (for free tier: 3 RPM)
            global _last_request_time, _min_request_interval
            current_time = time.time()
            time_since_last_request = current_time - _last_request_time
            if time_since_last_request < _min_request_interval:
                wait_time = _min_request_interval - time_since_last_request
                logger.debug(f"Rate limiting: waiting {wait_time:.2f} seconds before next request")
                time.sleep(wait_time)
            
            response = self.client.embed(texts, model=self.model)
            _last_request_time = time.time()
            
            # Voyage SDK 0.2.2 returns EmbeddingsObject with .embeddings attribute
            # The .embeddings attribute contains a list of embedding vectors
            embeddings = response.embeddings
            
            logger.debug(f"Generated {len(embeddings)} embeddings using {self.model}")
            return embeddings
        except Exception as e:
            error_msg = str(e)
            # Check if it's a rate limit error (429)
            if "429" in error_msg or "rate limit" in error_msg.lower() or "RPM" in error_msg:
                logger.warning(
                    f"Rate limit exceeded: {error_msg}. "
                    "Consider adding a payment method to increase limits, or wait before retrying."
                )
            else:
                logger.error(f"Error generating embeddings with Voyage: {e}")
            raise
    
    def embed_single(self, text: str) -> List[float]:
        """
        Generate embedding for a single text.
        
        Args:
            text: Text string to embed
            
        Returns:
            Embedding vector as a list of floats
        """
        embeddings = self.embed([text])
        return embeddings[0] if embeddings else []
    
    async def aembed(self, texts: List[str]) -> List[List[float]]:
        """
        Async version of embed() that runs the synchronous Voyage API call in an executor.
        This prevents blocking the event loop during rate limiting waits.
        
        Args:
            texts: List of text strings to embed
            
        Returns:
            List of embedding vectors (each is a list of floats)
        """
        if not texts:
            return []
        
        # Run the synchronous embed method in an executor to avoid blocking
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.embed, texts)
    
    async def aembed_single(self, text: str) -> List[float]:
        """
        Async version of embed_single().
        
        Args:
            text: Text string to embed
            
        Returns:
            Embedding vector as a list of floats
        """
        embeddings = await self.aembed([text])
        return embeddings[0] if embeddings else []

