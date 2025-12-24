# src/style_analyzer/metrics/emoji_metric.py

from __future__ import annotations
import re
from collections import Counter
from typing import Any, List, Optional

import nltk
import logging

logger = logging.getLogger(__name__)

from src.style_analyzer import consts


class EmojiStyleMetric:
    """
    Canonical values returned by normalize() and infer():
      - "noemojis"
      - "rarely"
      - "occasionally"
      - "frequently"
    """

    key = "emoji_style"
    inferable = True
    default = "noemojis"

    # thresholds for categorization
    _NO_THRESHOLD = 0.0
    _RARE_THRESHOLD = 0.05
    _OCC_THRESHOLD = 0.20

    # mapping canonical values to human-readable descriptions
    _DESCRIPTIONS = {
        "noemojis": consts.EMOJI_STYLE_NO_EMOJIS,
        "rarely": consts.EMOJI_STYLE_RARELY,
        "occasionally": consts.EMOJI_STYLE_OCCASIONALLY,
        "frequently": consts.EMOJI_STYLE_FREQUENTLY,
    }

    # regex for extracting emojis from text
    EMOJI_PATTERN = re.compile(
        "["
        "\U0001F600-\U0001F64F"  # emoticons
        "\U0001F300-\U0001F5FF"  # symbols & pictograms
        "\U0001F680-\U0001F6FF"  # transport & map symbols
        "\U0001F1E0-\U0001F1FF"  # flags
        "\U00002700-\U000027BF"  # arrows, hearts, etc
        "\U0001F900-\U0001F9FF"  # supplemental symbols
        "\U00002600-\U000026FF"  # weather, misc symbols
        "]+",
        flags=re.UNICODE,
    )

    def __init__(self) -> None:
        logger.debug("EmojiStyleMetric initialized")
        # diagnostic attributes (not required for profile, useful for describe())
        self.emoji_counts: Counter[str] = Counter()
        self.total_emojis: int = 0
        self.emoji_rate: float = 0.0

    @staticmethod
    def normalize(value: Any) -> str:
        allowed = {"noemojis", "rarely", "occasionally", "frequently"}
        v = str(value).strip().lower()
        if v not in allowed:
            raise ValueError(f"Unsupported emoji_style: {value!r}")
        return v

    async def infer(self, posts: List[str]) -> Optional[str]:
        """
        Infer emoji usage category from a list of posts.
        """
        logger.debug("EmojiStyleMetric infer")
        if not posts:
            logger.warning("No posts were provided")
            return None

        self._reset_diagnostics()

        total_sentences = 0
        for post in posts:
            # requires nltk punkt tokenizer
            sentences = nltk.sent_tokenize(post)
            total_sentences += len(sentences)

            for token in post.split():
                for emoji in self._extract_emojis(token):
                    if self._is_valid_emoji_token(token):
                        self.emoji_counts[emoji] += 1
                        self.total_emojis += 1

        if total_sentences > 0:
            self.emoji_rate = self.total_emojis / total_sentences
        else:
            self.emoji_rate = 0.0

        # map numeric rate → canonical category
        if self.emoji_rate <= self._NO_THRESHOLD:
            return "noemojis"
        if self.emoji_rate < self._RARE_THRESHOLD:
            return "rarely"
        if self.emoji_rate < self._OCC_THRESHOLD:
            return "occasionally"
        return "frequently"

    def describe(self, value: str) -> str:
        """
        Return a human-readable description of emoji usage.
        Includes top emojis for diagnostic purposes when available (i.e., when inferred from samples).
        """
        desc = self._DESCRIPTIONS.get(value, value)
        
        # Only show diagnostic info if we have actual data (i.e., infer() was called)
        if self.total_emojis > 0 or self.emoji_rate > 0:
            top = self.emoji_counts.most_common(5)
            top_str = ", ".join(f"{e} ({c})" for e, c in top) if top else ""
            extra = f" Top emojis: {top_str}" if top_str else ""
            return f"Emoji usage is {desc} (rate: {self.emoji_rate:.2f} per sentence).{extra}"
        else:
            # For hard constraints or when no inference was performed
            return f"Emoji usage is {desc}."

    def _reset_diagnostics(self) -> None:
        self.emoji_counts.clear()
        self.total_emojis = 0
        self.emoji_rate = 0.0

    @classmethod
    def _extract_emojis(cls, token: str) -> List[str]:
        return cls.EMOJI_PATTERN.findall(token)

    @staticmethod
    def _is_valid_emoji_token(token: str) -> bool:
        # skip emojis inside @mentions or #hashtags
        return ("@" not in token) and ("#" not in token)