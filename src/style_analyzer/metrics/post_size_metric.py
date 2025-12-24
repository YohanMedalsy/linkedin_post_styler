from typing import List, Optional, Any
from statistics import mean
import asyncio
from src.style_analyzer.nlp import nlp
import logging

logger = logging.getLogger(__name__)

class PostSizeMetric:
    key = "post_size"
    inferable = True
    default = "moderate"

    _ALLOWED = {"concise", "moderate", "extensive"}

    def __init__(self) -> None:
        self.avg_sentences: Optional[float] = None
        self.avg_words: Optional[float] = None
        self.max_sentences: Optional[int] = None
        self.max_words: Optional[int] = None

    @classmethod
    def normalize(cls, value: Any) -> Any:
        if value is None:
            raise ValueError("post_size cannot be None")
        
        # Handle new dictionary format (already normalized)
        if isinstance(value, dict) and "category" in value:
            category = value["category"]
            if category not in cls._ALLOWED:
                logger.error(f"Unsupported post size category: {category!r}")
                raise ValueError(f"Unsupported post_size category: {category!r}")
            logger.debug(f"Successfully normalized post size dict to: {category}")
            return value
        
        # Handle legacy string format
        v = str(value).strip().lower()
        if v not in cls._ALLOWED:
            logger.error(f"Unsupported post size value: {value!r}")
            raise ValueError(f"Unsupported post_size: {value!r}")
        logger.debug(f"Successfully normalized post size to: {v}")
        return v

    async def infer(self, posts: List[str]) -> Optional[Any]:
        logger.debug(f"Starting post size inference on {len(posts)} posts")

        posts = [p for p in posts if p and p.strip()]
        if not posts:
            return None

        loop = asyncio.get_running_loop()

        def _process():
            sent_counts, word_counts = [], []
            for doc in nlp().pipe(posts):
                sentences = list(doc.sents)
                words = [t for t in doc if t.is_alpha]
                sent_counts.append(len(sentences))
                word_counts.append(len(words))
            return sent_counts, word_counts

        sent_counts, word_counts = await loop.run_in_executor(None, _process)

        self.avg_sentences = round(mean(sent_counts), 1) if sent_counts else 0.0
        self.avg_words = round(mean(word_counts), 1) if word_counts else 0.0
        self.max_sentences = max(sent_counts) if sent_counts else 0
        self.max_words = max(word_counts) if word_counts else 0

        category = self._bucket(self.avg_words)
        
        # Return canonical value with statistics for rich descriptions
        return {
            "category": category,
            "avg_sentences": self.avg_sentences,
            "avg_words": self.avg_words,
            "max_sentences": self.max_sentences,
            "max_words": self.max_words
        }

    def describe(self, value: str) -> str:
        # Handle both new format (dict with stats) and legacy format (string)
        if isinstance(value, dict) and "category" in value:
            # New format: extract stats from canonical value
            category = value["category"]
            avg_sentences = value.get("avg_sentences", 0)
            avg_words = value.get("avg_words", 0)
            max_sentences = value.get("max_sentences", 0)
            max_words = value.get("max_words", 0)
            
            return (
                f"The author writes posts with an average of {avg_sentences} sentences "
                f"and {avg_words} words. The longest post contains up to "
                f"{max_sentences} sentences and {max_words} words, indicating "
                f"{category} content length."
            )
        else:
            # Legacy format: simple string value
            return f"Post size preference: {value}"

    @classmethod
    def _bucket(cls, avg_words: float) -> str:
        if avg_words < 40:
            return "concise"
        if avg_words < 80:
            return "moderate"
        return "extensive"