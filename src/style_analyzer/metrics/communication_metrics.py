from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional
import logging
import math
import os

from src.style_analyzer.nlp import nlp

logger = logging.getLogger(__name__)


class SentimentProfileMetric:
    """
    Lightweight sentiment profile using VADER (same dependency as SentimentMetric).
    Returns a distribution and dominant label with a simple intensity bucket.
    """

    key = "sentiment_profile"
    inferable = True
    default = {
        "dominant_sentiment": "Neutral",
        "positivity_ratio": 0.0,
        "negativity_ratio": 0.0,
        "emotional_intensity": "subtle",
    }

    def normalize(self, value: Any) -> Dict[str, Any]:
        if isinstance(value, dict):
            return {
                "dominant_sentiment": str(value.get("dominant_sentiment", "Neutral")),
                "positivity_ratio": float(value.get("positivity_ratio", 0.0)),
                "negativity_ratio": float(value.get("negativity_ratio", 0.0)),
                "emotional_intensity": str(value.get("emotional_intensity", "subtle")),
            }
        return self.default

    def _get_vader(self):
        try:
            import nltk
            from nltk.sentiment.vader import SentimentIntensityAnalyzer

            try:
                nltk.data.find("sentiment/vader_lexicon.zip")
            except LookupError:
                nltk.download("vader_lexicon", quiet=True)
            return SentimentIntensityAnalyzer()
        except Exception as e:
            logger.warning("Sentiment profile VADER load failed: %s", e)
            return None

    def infer(self, samples: List[str]) -> Optional[Dict[str, Any]]:
        if not samples:
            return None

        analyzer = self._get_vader()
        if analyzer is None:
            return self.default

        pos_total = neg_total = neu_total = 0.0
        intensities: List[float] = []

        for text in samples[:10]:  # cap work
            scores = analyzer.polarity_scores(text)
            pos_total += scores.get("pos", 0.0)
            neg_total += scores.get("neg", 0.0)
            neu_total += scores.get("neu", 0.0)
            intensities.append(abs(scores.get("compound", 0.0)))

        total = pos_total + neg_total + neu_total or 1.0
        positivity_ratio = pos_total / total
        negativity_ratio = neg_total / total
        dominant = "Neutral"
        if positivity_ratio > max(negativity_ratio, neu_total / total):
            dominant = "Positive"
        elif negativity_ratio > max(positivity_ratio, neu_total / total):
            dominant = "Negative"

        avg_intensity = sum(intensities) / max(len(intensities), 1)
        if avg_intensity < 0.25:
            intensity_bucket = "subtle"
        elif avg_intensity < 0.6:
            intensity_bucket = "moderate"
        else:
            intensity_bucket = "strong"

        return {
            "dominant_sentiment": dominant,
            "positivity_ratio": round(positivity_ratio, 3),
            "negativity_ratio": round(negativity_ratio, 3),
            "emotional_intensity": intensity_bucket,
        }

    def describe(self, value: Dict[str, Any]) -> str:
        """Generate human-readable description of sentiment profile."""
        if not isinstance(value, dict):
            return "The author's sentiment profile could not be determined."
        dominant = value.get("dominant_sentiment", "Neutral")
        intensity = value.get("emotional_intensity", "moderate")
        return f"The author predominantly expresses {dominant.lower()} sentiment with {intensity} emotional intensity."


class HedgingFrequencyMetric:
    key = "hedging_frequency"
    inferable = True
    default = "moderate"

    _hedging_terms = [
        "maybe",
        "perhaps",
        "possibly",
        "probably",
        "might",
        "could",
        "would",
        "seem",
        "appear",
        "tend",
        "often",
        "i think",
        "i believe",
        "in my opinion",
    ]

    def normalize(self, value: Any) -> str:
        if not value:
            return self.default
        value = str(value).lower()
        if value in ("low", "moderate", "high"):
            return value.capitalize()
        return self.default

    def infer(self, samples: List[str]) -> Optional[str]:
        if not samples:
            return None

        text = " ".join(samples).lower()
        word_count = max(len(text.split()), 1)
        hits = sum(text.count(term) for term in self._hedging_terms)
        density = hits / word_count

        if density < 0.005:
            return "Low"
        if density < 0.02:
            return "Moderate"
        return "High"

    def describe(self, value: str) -> str:
        """Generate human-readable description of hedging frequency."""
        descriptions = {
            "Low": "The author writes with confidence and conviction, rarely using hedging language like 'maybe' or 'perhaps'.",
            "Moderate": "The author balances definitive statements with occasional hedging, appearing both confident and open-minded.",
            "High": "The author frequently uses hedging language, preferring cautious phrasing and tentative statements.",
        }
        return descriptions.get(value, f"The author uses hedging language at a {value.lower()} frequency.")


class AssertivenessMetric:
    key = "assertiveness"
    inferable = True
    default = "Balanced"

    def normalize(self, value: Any) -> str:
        if not value:
            return self.default
        value = str(value).capitalize()
        if value in ("Assertive", "Balanced", "Cautious"):
            return value
        return self.default

    def infer(self, samples: List[str]) -> Optional[str]:
        if not samples:
            return None

        hedging = HedgingFrequencyMetric().infer(samples) or "Moderate"
        hedging = hedging.lower()
        if hedging == "low":
            return "Assertive"
        if hedging == "high":
            return "Cautious"
        return "Balanced"

    def describe(self, value: str) -> str:
        """Generate human-readable description of assertiveness level."""
        descriptions = {
            "Assertive": "The author communicates with strong conviction, making direct claims and confident statements.",
            "Balanced": "The author balances assertiveness with openness, expressing opinions while acknowledging other perspectives.",
            "Cautious": "The author tends toward diplomatic, measured communication, carefully qualifying statements.",
        }
        return descriptions.get(value, f"The author demonstrates {value.lower()} assertiveness in their communication.")


class FormalityScoreMetric:
    """
    Produces a simple formality score (0-1) and bucket based on readability and contractions.
    Not a transformer; keeps it lightweight.
    """

    key = "formality_score"
    inferable = True
    default = {"formality_score": 0.5, "formality_category": "neutral"}

    def normalize(self, value: Any) -> Dict[str, Any]:
        if isinstance(value, dict):
            return {
                "formality_score": float(value.get("formality_score", 0.5)),
                "formality_category": str(value.get("formality_category", "neutral")).lower(),
            }
        return self.default

    def infer(self, samples: List[str]) -> Optional[Dict[str, Any]]:
        if not samples:
            return None

        import re
        import textstat

        text = " ".join(samples)
        # Contraction density (lower = more formal)
        contractions = re.findall(r"\\b(\\w+)'(\\w+)\\b", text.lower())
        words = text.split()
        word_count = max(len(words), 1)
        contraction_density = len(contractions) / word_count

        # Readability: map Flesch Reading Ease to formality (higher ease -> less formal)
        try:
            fre = textstat.flesch_reading_ease(text)
        except Exception:
            fre = 60.0

        # Normalize: contraction_density expected small; fre 0-100
        score = 1.0 - min(0.5, contraction_density * 10)  # penalize many contractions
        score -= max(0.0, (fre - 70) / 200)  # easier text lowers formality a bit
        score = max(0.0, min(1.0, score))

        if score >= 0.67:
            category = "formal"
        elif score >= 0.4:
            category = "neutral"
        else:
            category = "informal"

        return {"formality_score": round(score, 3), "formality_category": category}

    def describe(self, value: Dict[str, Any]) -> str:
        """Generate human-readable description of formality score."""
        if not isinstance(value, dict):
            return "The author's formality level could not be determined."
        category = value.get("formality_category", "neutral")
        descriptions = {
            "formal": "The author maintains a formal writing style with professional vocabulary and minimal contractions.",
            "neutral": "The author writes in a neutral style that balances professionalism with accessibility.",
            "informal": "The author uses an informal, conversational style with contractions and casual language.",
        }
        return descriptions.get(category, f"The author writes in a {category} style.")


class TopicPreferenceMetric:
    """
    Extracts top topics using KeyBERT-style logic:
    1. Generate candidates (n-grams)
    2. Embed document and candidates (SBERT)
    3. Rank by Cosine Similarity
    4. Apply MMR (Maximal Marginal Relevance) for diversity
    """

    key = "topic_preferences"
    inferable = True
    default = []
    
    _model = None  # Class-level cache

    def normalize(self, value: Any) -> List[str]:
        if isinstance(value, list):
            return [str(v) for v in value]
        return []

    def infer(self, samples: List[str]) -> Optional[List[str]]:
        if not samples:
            return None
        
        try:
            from sklearn.feature_extraction.text import CountVectorizer
            from sklearn.metrics.pairwise import cosine_similarity
            from sentence_transformers import SentenceTransformer
            import numpy as np
        except ImportError as e:
            logger.warning(f"Topic extraction dependencies missing: {e}. Falling back to defaults.")
            return self.default

        # Combine samples into one document
        doc = " ".join(samples)
        
        # 1. Extract candidates (1-2 grams)
        # Remove stop words to avoid "the", "and", etc.
        try:
            vectorizer = CountVectorizer(ngram_range=(1, 2), stop_words="english")
            vectorizer.fit([doc])
            candidates = vectorizer.get_feature_names_out()
        except ValueError:
            # Empty vocabulary or stop words only
            return []

        if len(candidates) == 0:
            return []

        # 2. Embed document and candidates
        # Use cached model if available
        try:
            if TopicPreferenceMetric._model is None:
                TopicPreferenceMetric._model = SentenceTransformer("all-MiniLM-L6-v2")
            
            model = TopicPreferenceMetric._model
            doc_embedding = model.encode([doc])
            candidate_embeddings = model.encode(candidates)
        except Exception as e:
            logger.warning(f"SBERT encoding failed for topics: {e}")
            return []

        # 3. Calculate distances
        distances = cosine_similarity(doc_embedding, candidate_embeddings)
        
        # 4. MMR Selection (Maximal Marginal Relevance)
        # Selects keywords that are similar to doc but dissimilar to each other
        top_n = 5
        diversity = 0.7  # 0.0 = pure relevance, 1.0 = pure diversity
        
        keywords = self._mmr(doc_embedding, candidate_embeddings, candidates, top_n, diversity)
        return keywords

    def _mmr(self, doc_embedding, candidate_embeddings, candidates, top_n, diversity):
        """
        Maximal Marginal Relevance algorithm for diverse keyword selection.
        """
        from sklearn.metrics.pairwise import cosine_similarity
        import numpy as np

        # Extract similarity to document
        word_doc_similarity = cosine_similarity(candidate_embeddings, doc_embedding)
        word_similarity = cosine_similarity(candidate_embeddings)

        keywords_idx = [np.argmax(word_doc_similarity)]
        candidates_idx = [i for i in range(len(candidates)) if i != keywords_idx[0]]

        for _ in range(top_n - 1):
            if not candidates_idx:
                break
                
            # Calculate MMR for remaining candidates
            # MMR = (1-lambda) * Sim(doc) - lambda * max(Sim(selected))
            candidate_similarities = word_doc_similarity[candidates_idx, :]
            target_similarities = np.max(word_similarity[candidates_idx][:, keywords_idx], axis=1)

            # Reshape for broadcasting
            mmr = (1 - diversity) * candidate_similarities - diversity * target_similarities.reshape(-1, 1)
            mmr_idx = candidates_idx[np.argmax(mmr)]

            keywords_idx.append(mmr_idx)
            candidates_idx.remove(mmr_idx)

        return [candidates[idx] for idx in keywords_idx]

    def describe(self, value: List[str]) -> str:
        """Generate human-readable description of topic preferences."""
        if not value or not isinstance(value, list):
            return "The author does not show strong preferences for specific topics."
        topics = ", ".join(value[:5])
        return f"The author frequently writes about: {topics}."


class StyleEmbeddingMetric:
    """
    Produces a style embedding centroid using SBERT. Falls back to None on load issues.
    """

    key = "style_embedding"
    inferable = True
    default = None

    _MODEL_NAME = "all-MiniLM-L6-v2"
    _model = None

    def normalize(self, value: Any) -> Any:
        return value  # stored as-is (list of floats or None)

    def _get_model(self):
        # Default to lightweight embedding to avoid platform hangs; opt-in to SBERT via env
        if os.getenv("USE_SBERT_STYLE_EMBEDDING", "0") != "1":
            return "fallback"
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self._MODEL_NAME)
            except Exception as e:
                logger.warning("Style embedding model load failed: %s", e)
                self._model = "fallback"
        return self._model

    def infer(self, samples: List[str]) -> Optional[List[float]]:
        if not samples:
            return None
        model = self._get_model()
        if model not in (None, "fallback"):
            try:
                embs = model.encode(samples, convert_to_numpy=True)
                centroid = embs.mean(axis=0)
                return [float(x) for x in centroid]
            except Exception as e:
                logger.warning("Style embedding inference failed: %s", e)

        # Lightweight fallback: hashing trick over tokens
        return self._hash_embedding(samples)

    def _hash_embedding(self, samples: List[str], dim: int = 128) -> List[float]:
        vec = [0.0] * dim
        total = 0
        for text in samples:
            for tok in text.lower().split():
                total += 1
                vec[hash(tok) % dim] += 1.0
        if total:
            vec = [v / total for v in vec]
        return vec

    def describe(self, value: Any) -> str:
        """Generate human-readable description of style embedding."""
        # Style embeddings are numerical vectors, not directly describable
        if value is None:
            return "No style embedding available."
        return "A numerical representation of the author's writing style for semantic similarity matching."
