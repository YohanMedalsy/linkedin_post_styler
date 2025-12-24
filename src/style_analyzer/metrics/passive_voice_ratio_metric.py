from typing import Any

from src.style_analyzer import consts
from src.style_analyzer.nlp import nlp
import logging

logger = logging.getLogger(__name__)

class PassiveVoiceRatioMetric:
    key = "passive_voice_ratio"
    inferable = True
    default = "balanced"

    _ALLOWED = {"active", "passive", "balanced"}

    def __init__(self):
        self.active_count = 0
        self.passive_count = 0

    @classmethod
    def normalize(cls, value: Any) -> str:
        """
        Accept "active" | "balanced" | "passive" (case-insensitive, trims).
        Raise on anything else.
        """
        if value is None:
            raise ValueError("passive_voice_ratio cannot be None")
        v = str(value).strip().lower()
        if v not in cls._ALLOWED:
            raise ValueError(f"Unsupported passive_voice_ratio: {value!r}")
        return v

    async def infer(self, posts):
        logger.debug("Starting PassiveVoiceRatioMetric inference")
        for doc in nlp().pipe(posts):
            for sent in doc.sents:
                if any(tok.dep_ in {"nsubjpass", "auxpass"} for tok in sent):
                    self.passive_count += 1
                else:
                    self.active_count += 1

        total = self.active_count + self.passive_count
        if total == 0:
            return None

        ratio = self.passive_count / total
        if ratio > 0.5:
            return "passive"
        elif ratio < 0.2:
            return "active"
        return "balanced"

    def describe(self, value: str) -> str:
        mapping = {
            "active": consts.PASSIVE_VOICE_RATIO_ACTIVE_DESCRIPTION,
            "balanced": consts.PASSIVE_VOICE_RATIO_BALANCED_DESCRIPTION,
            "passive": consts.PASSIVE_VOICE_RATIO_PASSIVE_DESCRIPTION,
        }
        return mapping.get(value, f"Passive voice preference: {value}")