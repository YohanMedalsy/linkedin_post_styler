# src/style_analyzer/metrics/sentence_length.py
from typing import Any, List, Optional, Tuple
import asyncio, statistics
from src.style_analyzer import consts
from src.style_analyzer.nlp import nlp
import logging

logger = logging.getLogger(__name__)

class SentenceLengthMetric:
    key = "sentence_length"
    inferable = True
    default = "moderate"
    _ALLOWED = {"short", "moderate", "long", "extended"}

    @classmethod
    def normalize(cls, value: Any) -> str:
        v = str(value).strip().lower() if value is not None else None
        if v not in cls._ALLOWED: raise ValueError(f"Unsupported sentence_length: {value!r}")
        return v

    async def infer(self, posts: List[str]) -> Optional[str]:
        logger.debug(f"Starting sentence length inference on {len(posts)} posts")

        posts = [p for p in posts if p and p.strip()]
        if not posts: return None

        loop = asyncio.get_running_loop()
        def _process() -> float:
            lens: List[int] = []
            for doc in nlp().pipe(posts):
                for sent in doc.sents:
                    lens.append(sum(1 for t in sent if t.is_alpha))
            return round(sum(lens)/len(lens), 2) if lens else 0.0

        asl = await loop.run_in_executor(None, _process)
        if asl < 10: return "short"
        if asl <= 17: return "moderate"
        if asl <= 25: return "long"
        return "extended"

    def describe(self, value: str) -> str:
        mapping = {
            "short": consts.ASL_SHORT_DESCRIPTION,
            "moderate": consts.ASL_MODERATE_DESCRIPTION,
            "long": consts.ASL_LONG_DESCRIPTION,
            "extended": consts.ASL_EXTENDED_DESCRIPTION,
        }
        return mapping.get(value, f"Sentence length preference: {value}")