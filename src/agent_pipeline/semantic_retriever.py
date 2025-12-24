"""
Semantic retriever for finding top-5 relevant samples and published posts
using Voyage embeddings and pgvector similarity search.
"""
import logging
from typing import List, Optional
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func, text
from sqlalchemy.orm import selectinload
from sklearn.metrics.pairwise import cosine_similarity

from src.embeddings.voyage_embedder import VoyageEmbedder
from src.sqlalchemy_models import Sample, PublishedPost

logger = logging.getLogger(__name__)


class SemanticRetriever:
    """
    Retrieves top-5 semantically similar samples and published posts for a given post.
    
    Strategy:
    1. Embed input post (Voyage-3-large)
    2. Query pgvector for top-N similar samples/posts
    3. Diversity filter (avoid near-duplicates, cosine similarity > 0.95)
    4. Return 5 most relevant samples
    5. Fallback to random if < 5 results
    """
    
    def __init__(self, embedder: VoyageEmbedder, diversity_threshold: float = 0.95):
        """
        Initialize semantic retriever.
        
        Args:
            embedder: VoyageEmbedder instance for generating embeddings
            diversity_threshold: Cosine similarity threshold for diversity filtering (default: 0.95)
        """
        self.embedder = embedder
        self.diversity_threshold = diversity_threshold
    
    async def retrieve_samples_and_posts(
        self,
        session: AsyncSession,
        post_text: str,
        advocate_id: str,
        board_id: str,
        top_k: int = 10,
        target_count: int = 5
    ) -> List[str]:
        """
        Retrieve top-5 semantically similar samples and published posts combined.
        
        Args:
            session: Database session
            post_text: Text of the post to find similar content for
            advocate_id: Advocate ID to filter content
            board_id: Board ID to filter content
            top_k: Number of candidates to retrieve before diversity filtering (default: 10)
            target_count: Target number of items to return (default: 5)
            
        Returns:
            List of sample/post texts (up to target_count)
        """
        try:
            # Step 1: Embed input post (using async version to avoid blocking event loop)
            post_embedding = await self.embedder.aembed_single(post_text)
            if not post_embedding:
                logger.warning("Failed to generate embedding for post, falling back to random")
                random_items = await self._fallback_random_combined(session, advocate_id, board_id, target_count)
                return [text for _, text in random_items]
            
            # Step 2: Query both samples and published posts
            # Using UNION to combine results from both tables
            embedding_str = '[' + ','.join(map(str, post_embedding)) + ']'
            
            query = text("""
                (
                    SELECT id, sample as text, embedding,
                           1 - (embedding <=> CAST(:query_embedding AS vector)) / 2.0 as cosine_similarity,
                           'sample' as source_type
                    FROM samples
                    WHERE advocate_id = :advocate_id 
                      AND board_id = :board_id
                      AND embedding IS NOT NULL
                )
                UNION ALL
                (
                    SELECT id, text, embedding,
                           1 - (embedding <=> CAST(:query_embedding AS vector)) / 2.0 as cosine_similarity,
                           'published_post' as source_type
                    FROM published_posts
                    WHERE advocate_id = :advocate_id 
                      AND board_id = :board_id
                      AND embedding IS NOT NULL
                )
                ORDER BY cosine_similarity DESC
                LIMIT :top_k
            """)
            
            result = await session.execute(
                query,
                {
                    "query_embedding": embedding_str,
                    "advocate_id": advocate_id,
                    "board_id": board_id,
                    "top_k": top_k
                }
            )
            
            candidates = result.fetchall()
            
            if not candidates:
                logger.info("No samples/posts with embeddings found, falling back to random")
                random_items = await self._fallback_random_combined(session, advocate_id, board_id, target_count)
                return [text for _, text in random_items]
            
            # Step 3: Diversity filter
            diverse_items = self._apply_diversity_filter(
                candidates,
                post_embedding,
                target_count
            )
            # diverse_items is a list of tuples: [(id, text), ...]
            diverse_texts = [text for _, text in diverse_items]
            selected_ids = {item_id for item_id, _ in diverse_items}
            
            # Step 4: Return results (or fallback if < target_count)
            if len(diverse_texts) < target_count:
                logger.info(
                    f"Only found {len(diverse_texts)} diverse items, "
                    f"falling back to random for remaining {target_count - len(diverse_texts)}"
                )
                random_items = await self._fallback_random_combined(
                    session, advocate_id, board_id, target_count - len(diverse_texts)
                )
                # Avoid duplicates by comparing IDs
                for item_id, item_text in random_items:
                    if item_id not in selected_ids and len(diverse_texts) < target_count:
                        diverse_texts.append(item_text)
                        selected_ids.add(item_id)
            
            return diverse_texts[:target_count]
            
        except Exception as e:
            logger.error(f"Error in semantic retrieval: {e}", exc_info=True)
            random_items = await self._fallback_random_combined(session, advocate_id, board_id, target_count)
            return [text for _, text in random_items]
    
    def _apply_diversity_filter(
        self,
        candidates: List,
        query_embedding: List[float],
        target_count: int
    ) -> List[tuple[str, str]]:
        """
        Apply diversity filter to remove near-duplicates.
        
        Args:
            candidates: List of candidate results (Row objects with id, text/sample, embedding, cosine_similarity)
            query_embedding: Query embedding vector
            target_count: Target number of results
            
        Returns:
            List of tuples: [(id, text), ...] for diverse items
        """
        diverse_items = []
        selected_embeddings = []
        
        # Sort by similarity (descending) - candidates should already be sorted
        for candidate in candidates:
            if len(diverse_items) >= target_count:
                break
            
            # Get ID from candidate (Row object)
            candidate_id = getattr(candidate, 'id', None)
            if not candidate_id:
                continue
            
            # Get text from candidate (Row object)
            candidate_text = None
            if hasattr(candidate, 'text'):
                candidate_text = candidate.text
            elif hasattr(candidate, 'sample'):
                candidate_text = candidate.sample
            
            if not candidate_text:
                continue
            
            # Get embedding from candidate
            candidate_embedding = None
            if hasattr(candidate, 'embedding'):
                emb = candidate.embedding
                # Handle different embedding formats
                if isinstance(emb, list):
                    candidate_embedding = emb
                elif isinstance(emb, str):
                    # Parse string representation of vector (from raw SQL query)
                    # Format: "[0.1,0.2,0.3,...]" or "[0.1, 0.2, 0.3, ...]"
                    try:
                        # Remove brackets and split by comma
                        emb_str = emb.strip('[]')
                        candidate_embedding = [float(x.strip()) for x in emb_str.split(',') if x.strip()]
                    except (ValueError, AttributeError):
                        logger.warning(f"Failed to parse embedding string: {emb[:50]}...")
                        candidate_embedding = None
                elif hasattr(emb, 'tolist'):
                    candidate_embedding = emb.tolist()
                elif hasattr(emb, '__iter__') and not isinstance(emb, str):
                    candidate_embedding = list(emb)
            
            # Check cosine similarity with already selected items
            is_diverse = True
            if candidate_embedding:
                for selected_emb in selected_embeddings:
                    cosine_sim = self._cosine_similarity(candidate_embedding, selected_emb)
                    if cosine_sim > self.diversity_threshold:
                        is_diverse = False
                        break
            
            if is_diverse:
                diverse_items.append((candidate_id, candidate_text))
                if candidate_embedding:
                    selected_embeddings.append(candidate_embedding)
        
        return diverse_items
    
    @staticmethod
    def _cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
        """
        Calculate cosine similarity between two vectors using scikit-learn.
        
        Args:
            vec1: First vector
            vec2: Second vector
            
        Returns:
            Cosine similarity value between -1 and 1
        """
        if len(vec1) != len(vec2):
            return 0.0
        
        # scikit-learn's cosine_similarity expects 2D arrays, so we wrap the vectors in lists
        similarity_matrix = cosine_similarity([vec1], [vec2])
        return float(similarity_matrix[0][0])
    
    async def _fallback_random_samples(
        self,
        session: AsyncSession,
        advocate_id: str,
        board_id: str,
        limit: int
    ) -> List[tuple[str, str]]:
        """Fallback to random sample selection with IDs."""
        result = await session.execute(
            select(Sample.id, Sample.sample).where(
                Sample.advocate_id == advocate_id,
                Sample.board_id == board_id
            ).order_by(func.random()).limit(limit)
        )
        return [(row.id, row.sample) for row in result.fetchall()]
    
    async def _fallback_random_combined(
        self,
        session: AsyncSession,
        advocate_id: str,
        board_id: str,
        limit: int
    ) -> List[tuple[str, str]]:
        """Fallback to random sample and published post selection with IDs."""
        items = []
        
        # Try samples first
        samples_result = await session.execute(
            select(Sample.id, Sample.sample).where(
                Sample.advocate_id == advocate_id,
                Sample.board_id == board_id
            ).order_by(func.random()).limit(limit)
        )
        items.extend([(row.id, row.sample) for row in samples_result.fetchall()])
        
        # If not enough, add published posts
        if len(items) < limit:
            posts_result = await session.execute(
                select(PublishedPost.id, PublishedPost.text).where(
                    PublishedPost.advocate_id == advocate_id,
                    PublishedPost.board_id == board_id
                ).order_by(func.random()).limit(limit - len(items))
            )
            items.extend([(row.id, row.text) for row in posts_result.fetchall()])
        
        return items[:limit]

