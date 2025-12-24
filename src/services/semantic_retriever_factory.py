"""
Factory for creating semantic retriever instance.
"""
import logging
from typing import Optional

from src.agent_pipeline.semantic_retriever import SemanticRetriever
from src.embeddings.voyage_embedder import VoyageEmbedder

logger = logging.getLogger(__name__)


def create_semantic_retriever() -> Optional[SemanticRetriever]:
    """
    Create and return a SemanticRetriever instance if Voyage API key is available.
    
    Returns:
        SemanticRetriever instance if available, None otherwise
    """
    try:
        embedder = VoyageEmbedder()
        semantic_retriever = SemanticRetriever(embedder)
        logger.info("Semantic retriever initialized with Voyage embeddings")
        return semantic_retriever
    except (ValueError, Exception) as e:
        logger.warning(f"Semantic retriever not available (Voyage API key not configured): {e}")
        logger.info("Falling back to random sample selection")
        return None

