from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from typing import List
import logging

logger = logging.getLogger(__name__)

# Global singleton for SBERT model
_SBERT_MODEL = None

class StyleScorer:
    """
    Style match scorer using SBERT embeddings (all-MiniLM-L6-v2).
    
    Calculates objective style similarity between sample posts and restyled post
    using cosine similarity of sentence embeddings.
    
    Technical Plan Reference: Section 10.4, Line 7528-7580
    """
    
    MODEL_NAME = "all-MiniLM-L6-v2"  # 384-dim, fast, accurate
    
    def __init__(self):
        """Initialize SBERT model (lazy loading on first use)."""
        pass
    
    def _get_model(self) -> SentenceTransformer:
        """Get or load global SBERT model instance."""
        global _SBERT_MODEL
        
        if _SBERT_MODEL is None:
            logger.info(f"Loading SBERT model: {self.MODEL_NAME}")
            _SBERT_MODEL = SentenceTransformer(self.MODEL_NAME)
            logger.info("SBERT model loaded successfully")
            
        return _SBERT_MODEL
    
    def calculate_style_match(
        self,
        sample_texts: List[str],
        restyled_text: str
    ) -> float:
        """
        Calculate style match score using SBERT embeddings.
        
        Process:
        1. Generate embeddings for all sample texts
        2. Generate embedding for restyled text
        3. Calculate pairwise cosine similarity between restyled and EACH sample
        4. Return the AVERAGE similarity (more robust than centroid for diverse samples)
        
        Args:
            sample_texts: List of original sample posts from advocate
            restyled_text: Generated/restyled post to evaluate
        
        Returns:
            Average cosine similarity score (0.0-1.0)
        """
        model = self._get_model()
        
        # Generate embeddings
        logger.debug(f"Encoding {len(sample_texts)} sample texts...")
        sample_embeddings = model.encode(sample_texts, convert_to_numpy=True)
        
        logger.debug("Encoding restyled text...")
        restyled_embedding = model.encode([restyled_text], convert_to_numpy=True)[0]
        
        # Calculate pairwise similarities
        similarities = []
        for sample_emb in sample_embeddings:
            sim = cosine_similarity(
                sample_emb.reshape(1, -1),
                restyled_embedding.reshape(1, -1)
            )[0][0]
            similarities.append(sim)
            
        avg_similarity = np.mean(similarities) if similarities else 0.0
        
        # Normalize SBERT score
        # Raw SBERT cosine similarity typically falls in 0.0-0.6 range for short texts
        # We normalize this to 0.0-1.0 to be comparable with other metrics
        # Mapping: 0.0 -> 0.0, 0.6 -> 1.0
        NORMALIZATION_FACTOR = 0.6
        normalized_score = min(max(avg_similarity / NORMALIZATION_FACTOR, 0.0), 1.0)
        
        logger.info(f"Style match score (SBERT avg pairwise): Raw={avg_similarity:.3f}, Normalized={normalized_score:.3f}")
        
        return float(normalized_score)
    
    def calculate_metric_similarity(
        self,
        sample_texts: List[str],
        restyled_text: str
    ) -> float:
        """
        Calculate style match using 22-dimensional metric vectors.
        
        Process:
        1. Calculate 22-dim vector for restyled text
        2. Calculate 22-dim vector for EACH sample text
        3. Compute pairwise cosine similarity
        4. Return AVERAGE similarity
        """
        from src.agent_pipeline.style_vector_calculator import StyleVectorCalculator
        
        # Lazy load calculator to avoid circular imports or heavy init
        if not hasattr(self, '_vector_calculator'):
            self._vector_calculator = StyleVectorCalculator()
            
        # Calculate vectors
        restyled_vec = self._vector_calculator.calculate_vector(restyled_text)
        sample_vecs = [self._vector_calculator.calculate_vector(s) for s in sample_texts]
        
        # Calculate pairwise similarities
        similarities = []
        for sample_vec in sample_vecs:
            sim = self._vector_calculator.calculate_cosine_similarity(restyled_vec, sample_vec)
            similarities.append(sim)
            
        avg_similarity = np.mean(similarities) if similarities else 0.0
        
        logger.info(f"Metric style match score (Vector avg pairwise): {avg_similarity:.3f}")
        
        return float(avg_similarity)

    def calculate_sample_consistency(
        self,
        sample_texts: List[str]
    ) -> float:
        """
        Calculate how consistent the writing style is across samples.
        """
        model = self._get_model()
        
        if len(sample_texts) < 2:
            return 1.0
        
        embeddings = model.encode(sample_texts, convert_to_numpy=True)
        
        similarities = []
        for i in range(len(embeddings)):
            for j in range(i + 1, len(embeddings)):
                sim = cosine_similarity(
                    embeddings[i].reshape(1, -1),
                    embeddings[j].reshape(1, -1)
                )[0][0]
                similarities.append(sim)
        
        avg_similarity = np.mean(similarities)
        
        logger.info(f"Sample consistency (avg pairwise similarity): {avg_similarity:.3f}")
        
        return float(avg_similarity)
