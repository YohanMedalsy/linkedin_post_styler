"""
Service for generating embeddings for samples and published posts.
"""
import logging
from typing import Optional
from src.embeddings.voyage_embedder import VoyageEmbedder

logger = logging.getLogger(__name__)

# Initialize embedder lazily (only if API key is available)
_embedder = None


def get_embedder() -> Optional[VoyageEmbedder]:
    """
    Get Voyage embedder instance, initialized lazily.
    
    Returns:
        VoyageEmbedder instance if API key is available, None otherwise
    """
    global _embedder
    if _embedder is None:
        try:
            _embedder = VoyageEmbedder()
            logger.info("Voyage embedder initialized for auto-embedding generation")
        except (ValueError, Exception) as e:
            logger.warning(f"Voyage embedder not available: {e}")
            _embedder = False  # Use False to indicate not available
    return _embedder if _embedder else None


class EmbeddingService:
    """Service for generating embeddings."""
    
    @staticmethod
    def generate_embedding(text: str, item_id: str = None, item_type: str = "item") -> Optional[list[float]]:
        """
        Generate embedding for a text (synchronous).
        
        Args:
            text: Text to embed
            item_id: Optional ID for logging
            item_type: Type of item (e.g., "sample", "published_post") for logging
            
        Returns:
            Embedding vector as list of floats, or None if embedding generation fails
        """
        embedder = get_embedder()
        if not embedder:
            return None
        
        try:
            embedding = embedder.embed_single(text)
            if item_id:
                logger.debug(f"Generated embedding for {item_type} {item_id}")
            return embedding
        except Exception as e:
            if item_id:
                logger.warning(f"Failed to generate embedding for {item_type} {item_id}: {e}")
            else:
                logger.warning(f"Failed to generate embedding for {item_type}: {e}")
            return None
    
    @staticmethod
    async def generate_embedding_async(text: str, item_id: str = None, item_type: str = "item") -> Optional[list[float]]:
        """
        Generate embedding for a text (async).
        
        Args:
            text: Text to embed
            item_id: Optional ID for logging
            item_type: Type of item (e.g., "sample", "published_post") for logging
            
        Returns:
            Embedding vector as list of floats, or None if embedding generation fails
        """
        embedder = get_embedder()
        if not embedder:
            return None
        
        try:
            embedding = await embedder.aembed_single(text)
            if item_id:
                logger.debug(f"Generated embedding for {item_type} {item_id}")
            return embedding
        except Exception as e:
            if item_id:
                logger.warning(f"Failed to generate embedding for {item_type} {item_id}: {e}")
            else:
                logger.warning(f"Failed to generate embedding for {item_type}: {e}")
            return None

