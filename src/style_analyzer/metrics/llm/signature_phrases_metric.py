# src/style_analyzer/metrics/signature_phrases.py
from __future__ import annotations
from typing import Any, List, Optional
import random
from deprecated import deprecated

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
import logging

from src.prompts import get_current_prompt
from src.prompts.fallback_templates import SIGNATURE_PHRASES_ANALYSIS_FALLBACK

logger = logging.getLogger(__name__)

_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)


@deprecated(version="3.0", reason="This metric is no longer used in voice profile analysis. It will be removed in a future version.")
class SignaturePhrasesMetric:
    """
    **DEPRECATED**: This metric is deprecated and will be removed in a future version.
    It is no longer used in the voice profile analysis.
    
    Canonical value = compact summary string (LLM-generated).
    This metric is non-deterministic and LLM-dependent.
    """

    key = "signature_phrases"
    inferable = True
    default = "No signature phrases identified."

    def __init__(self) -> None:
        self.response: Optional[str] = None

    @classmethod
    def normalize(cls, value: Any) -> str:
        """
        Accepts a user-provided string or None, returns canonical string.
        """
        if value is None:
            return cls.default
        if not isinstance(value, str):
            raise ValueError("signature_phrases must be a string")
        return value.strip() or cls.default

    async def infer(self, posts: List[str]) -> Optional[str]:
        """
        Sample up to 10 posts and query LLM to extract discourse patterns.
        Returns a compact summary string.
        """
        logger.debug(f"Starting SignaturePhrasesMetric inference on {len(posts)} posts")

        texts = [p for p in posts if p and p.strip()]
        if not texts:
            return None

        examples = "\n\n".join(random.sample(texts, min(len(texts), 10)))
        
        # Get prompt from Langfuse with current environment label, fallback to centralized template
        prompt_template = get_current_prompt("signature_phrases_analysis", SIGNATURE_PHRASES_ANALYSIS_FALLBACK)
        prompt = prompt_template.format(examples=examples)

        resp = await _llm.ainvoke([HumanMessage(content=prompt)])
        self.response = resp.content.strip()
        return self.response

    def describe(self, value: str) -> str:
        if not value or not isinstance(value, str):
            return self.default
        # sanitize formatting
        clean = value.strip()
        clean = clean.replace("\\n", " ")
        clean = clean.replace('"', "'")
        return clean