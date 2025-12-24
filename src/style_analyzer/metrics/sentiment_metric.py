from typing import Any, Optional, List
import logging

logger = logging.getLogger(__name__)

# Global singleton for VADER analyzer
_VADER_ANALYZER = None


def _get_vader():
    """Get VADER sentiment analyzer (lightweight, no download needed)."""
    global _VADER_ANALYZER
    
    if _VADER_ANALYZER is None:
        try:
            import nltk
            from nltk.sentiment.vader import SentimentIntensityAnalyzer
            
            # Ensure VADER lexicon is available
            try:
                nltk.data.find('sentiment/vader_lexicon.zip')
            except LookupError:
                nltk.download('vader_lexicon', quiet=True)
            
            _VADER_ANALYZER = SentimentIntensityAnalyzer()
            logger.info("VADER sentiment analyzer loaded")
        except Exception as e:
            logger.warning(f"Failed to load VADER: {e}")
            _VADER_ANALYZER = "fallback"
    
    return _VADER_ANALYZER


class SentimentMetric:
    """
    Analyzes the sentiment of the text using VADER (Valence Aware Dictionary).
    VADER is specifically attuned to social media sentiment - perfect for LinkedIn.
    Lightweight, fast, no heavy model downloads.
    """
    key = "sentiment"
    inferable = True
    default = "Neutral"

    def normalize(self, value: Any) -> str:
        if not value:
            return self.default
        
        value = str(value).lower()
        if "positive" in value:
            return "Positive"
        elif "negative" in value:
            return "Negative"
        return "Neutral"

    def infer(self, samples: List[str]) -> Optional[str]:
        """Infer sentiment using VADER (optimized for social media)."""
        if not samples:
            return None
        
        vader = _get_vader()
        
        if vader == "fallback" or vader is None:
            return self._keyword_sentiment(samples)
        
        try:
            compound_scores = []
            for sample in samples:
                scores = vader.polarity_scores(sample)
                compound_scores.append(scores['compound'])
            
            # Average compound score across all samples
            avg_compound = sum(compound_scores) / len(compound_scores)
            
            # VADER compound thresholds
            if avg_compound >= 0.05:
                return "Positive"
            elif avg_compound <= -0.05:
                return "Negative"
            return "Neutral"
                
        except Exception as e:
            logger.error(f"VADER analysis failed: {e}")
            return self._keyword_sentiment(samples)
    
    def _keyword_sentiment(self, samples: List[str]) -> str:
        """Fallback keyword-based sentiment analysis."""
        positive_words = ['great', 'excellent', 'amazing', 'wonderful', 'love', 'excited', 'happy', 'proud', 'thrilled']
        negative_words = ['bad', 'terrible', 'awful', 'hate', 'disappointed', 'sad', 'angry', 'frustrated']
        
        positive_count = 0
        negative_count = 0
        
        for sample in samples:
            text_lower = sample.lower()
            positive_count += sum(1 for word in positive_words if word in text_lower)
            negative_count += sum(1 for word in negative_words if word in text_lower)
        
        if positive_count > negative_count:
            return "Positive"
        elif negative_count > positive_count:
            return "Negative"
        return "Neutral"

    def describe(self, value: str) -> str:
        """Generate human-readable description of sentiment style."""
        descriptions = {
            "Positive": "The author writes with an optimistic, upbeat tone, frequently expressing enthusiasm, gratitude, and encouragement.",
            "Negative": "The author tends toward critical or somber content, often highlighting challenges, concerns, or areas for improvement.",
            "Neutral": "The author maintains a balanced, objective tone without strongly positive or negative emotional language.",
        }
        return descriptions.get(value, f"The author's writing reflects a {value.lower()} sentiment.")
