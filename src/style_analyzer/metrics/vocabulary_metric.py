# src/style_analyzer/metrics/vocabulary.py
from typing import Any, List, Optional
from statistics import mean
from lexicalrichness import LexicalRichness
from src.style_analyzer import consts
import logging

logger = logging.getLogger(__name__)

class VocabularyMetric:
    key = "vocabulary"
    inferable = True
    default = "default"
    _ALLOWED = {"simple", "neutral", "advanced", "default"}

    @classmethod
    def normalize(cls, value: Any) -> str:
        v = str(value).strip().lower() if value is not None else None
        if v not in cls._ALLOWED: raise ValueError(f"Unsupported vocabulary: {value!r}")
        return v

    async def infer(self, posts: List[str]) -> Optional[str]:
        logger.debug(f"Starting vocabulary inference on {len(posts)} posts")

        texts = [p.strip() for p in posts if p and p.strip()]
        if not texts: return None

        ttr_vals = [LexicalRichness(p).ttr for p in texts]
        ttr = round(mean(ttr_vals), 3) if ttr_vals else 0.0
        full = " ".join(texts)
        mtld = round(LexicalRichness(full).mtld(), 1) if full else 0.0

        if mtld > 150 or (mtld > 120 and ttr >= 0.40): return "advanced"
        if mtld < 100 or ttr < 0.30: return "simple"
        return "neutral"

    def describe(self, value: str) -> str:
        if value == "advanced":
            return f"{consts.MTLD_OVER_150_DESCRIPTION} {consts.TTR_OVER_04_DESCRIPTION}"
        if value == "simple":
            return f"{consts.MTLD_UNDER_100_DESCRIPTION} {consts.TTR_UNDER_03_DESCRIPTION}"
        if value == "neutral":
            return f"{consts.MTLD_OVER_100_DESCRIPTION} {consts.TTR_UNDER_04_DESCRIPTION}"
        return "Vocabulary preference: default"