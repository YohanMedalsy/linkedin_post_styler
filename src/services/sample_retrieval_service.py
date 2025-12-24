"""
Service for retrieving samples and published posts for restyling.
Handles both semantic retrieval and random fallback.
"""
import logging
from typing import List, Optional
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func

from src.sqlalchemy_models import Sample, PublishedPost
from src.agent_pipeline.semantic_retriever import SemanticRetriever

logger = logging.getLogger(__name__)


class SampleRetrievalService:
    """Service for retrieving samples and published posts."""
    
    def __init__(self, semantic_retriever: Optional[SemanticRetriever] = None):
        """
        Initialize sample retrieval service.
        
        Args:
            semantic_retriever: Optional SemanticRetriever instance for semantic retrieval
        """
        self.semantic_retriever = semantic_retriever
    
    async def retrieve_samples(
        self,
        session: AsyncSession,
        post_text: str,
        advocate_id: str,
        board_id: str,
        target_count: int = 5
    ) -> List[str]:
        """
        Retrieve samples and published posts for a given post.
        Uses semantic retrieval if available, otherwise falls back to random.
        
        Args:
            session: Database session
            post_text: Text of the post to find similar samples for
            advocate_id: Advocate ID
            board_id: Board ID
            target_count: Target number of samples to return (default: 5)
            
        Returns:
            List of sample/post texts
        """
        # Try semantic retrieval first if available
        if self.semantic_retriever and post_text:
            try:
                samples = await self.semantic_retriever.retrieve_samples_and_posts(
                    session=session,
                    post_text=post_text,
                    advocate_id=advocate_id,
                    board_id=board_id,
                    top_k=10,
                    target_count=target_count
                )
                if samples:
                    logger.info(f"Retrieved {len(samples)} samples using semantic retrieval")
                    return samples
            except Exception as e:
                logger.warning(f"Semantic retrieval failed, falling back to random: {e}")
        
        # Fallback to random sampling
        return await self._retrieve_random_samples(
            session=session,
            advocate_id=advocate_id,
            board_id=board_id,
            target_count=target_count
        )
    
    async def retrieve_all_samples(
        self,
        session: AsyncSession,
        advocate_id: str,
        board_id: str
    ) -> List[str]:
        """
        Retrieve ALL samples and published posts for an author (no limits, no semantic filtering).
        This is the simple fetch-all approach used when semantic retrieval is disabled.
        
        Args:
            session: Database session
            advocate_id: Advocate ID
            board_id: Board ID
            
        Returns:
            List of all sample/post texts
        """
        samples = []
        
        # Fetch all samples
        samples_result = await session.execute(
            select(Sample.sample).where(
                Sample.advocate_id == advocate_id,
                Sample.board_id == board_id
            )
        )
        samples = list(samples_result.scalars().all())
        
        # Fetch all published posts
        posts_result = await session.execute(
            select(PublishedPost.text).where(
                PublishedPost.advocate_id == advocate_id,
                PublishedPost.board_id == board_id
            )
        )
        samples.extend(list(posts_result.scalars().all()))
        
        logger.info(f"Retrieved {len(samples)} total samples and published posts (fetch-all mode)")
        return samples
    
    async def retrieve_random_samples(
        self,
        session: AsyncSession,
        advocate_id: str,
        board_id: str,
        target_count: int = 5
    ) -> List[str]:
        """
        Retrieve random samples and published posts.
        
        Args:
            session: Database session
            advocate_id: Advocate ID
            board_id: Board ID
            target_count: Target number of samples to return (default: 5)
            
        Returns:
            List of sample/post texts
        """
        samples = []
        
        # Try samples first
        samples_result = await session.execute(
            select(Sample.sample).where(
                Sample.advocate_id == advocate_id,
                Sample.board_id == board_id
            ).order_by(func.random()).limit(target_count)
        )
        samples = list(samples_result.scalars().all())
        
        # If not enough, add published posts
        if len(samples) < target_count:
            posts_result = await session.execute(
                select(PublishedPost.text).where(
                    PublishedPost.advocate_id == advocate_id,
                    PublishedPost.board_id == board_id
                ).order_by(func.random()).limit(target_count - len(samples))
            )
            samples.extend(list(posts_result.scalars().all()))
        
        logger.info(f"Retrieved {len(samples)} samples using random sampling")
        return samples[:target_count]
    
    async def _retrieve_random_samples(
        self,
        session: AsyncSession,
        advocate_id: str,
        board_id: str,
        target_count: int
    ) -> List[str]:
        """
        Private method - use retrieve_random_samples() instead.
        Kept for backward compatibility with retrieve_samples() fallback.
        """
        return await self.retrieve_random_samples(session, advocate_id, board_id, target_count)

