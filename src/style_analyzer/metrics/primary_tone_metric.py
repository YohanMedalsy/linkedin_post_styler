# src/style_analyzer/metrics/primary_tone.py

from typing import Any, List, Optional
from src.style_analyzer import consts

import logging

logger = logging.getLogger(__name__)

_TONE_MAP = {k.lower(): v for k, v in consts.TONE_DESCRIPTIONS.items()}
_ALLOWED_TONES = set(_TONE_MAP.keys())

class PrimaryToneMetric:
    key = "primary_tone"
    inferable = False
    default = None

    @classmethod
    def normalize(cls, value: Any) -> str:
        if value is None:
            logger.error("Primary tone value cannot be None")
            raise ValueError("Primary tone cannot be None")

        v = str(value).strip().lower()
        return consts.TONE_DESCRIPTIONS.get(v, v)

    async def infer(self, posts: List[str]) -> Optional[str]:
        return None

    def describe(self, value: str) -> str:
        return _TONE_MAP.get(value.lower(), value)