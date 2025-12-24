# src/style_analyzer/metrics/llm/formality_metric.py
from __future__ import annotations
from typing import Any, List, Optional
import random
import json
import asyncio

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage
import logging

from src.style_analyzer import consts
from src.prompts import get_current_prompt
from src.prompts.fallback_templates import FORMALITY_ANALYSIS_FALLBACK

logger = logging.getLogger(__name__)

try:
    # Use Claude Haiku 4.5 for formality analysis - fast and cost-efficient
    # See: https://www.anthropic.com/news/claude-haiku-4-5
    _llm = ChatAnthropic(
        model="claude-haiku-4-5-20251001",  # Claude Haiku 4.5 (Oct 2025)
        temperature=0.0,
        max_tokens=256,
    )
except Exception as e:
    logger.warning(f"Failed to initialize Anthropic client: {e}")
    _llm = None


class FormalityMetric:
    """
    Canonical values returned by normalize()/infer():
      - "formal"    (LLM classifies as "Formal")
      - "informal"  (LLM classifies as "Informal") 
      - "neutral"   (LLM classifies as "Neutral")

    This metric uses Claude 3.5 Haiku to classify text formality.
    Returns JSON response with label and score (1-7 Likert scale).
    """

    key = "formality"
    inferable = True
    default = "neutral"

    _ALLOWED = {"formal", "informal", "neutral"}
    _MAX_RETRIES = 3
    _RETRY_DELAY = 1.0  # seconds

    def __init__(self) -> None:
        self._last_score = None
        logger.debug("FormalityMetric (Claude Haiku) initialized")

    @classmethod
    def normalize(cls, value: Any) -> str:
        """
        Validate a user-provided canonical value.
        """
        logger.debug(f"Normalizing formality value: {value}")
        if value is None:
            logger.error("Formality value cannot be None")
            raise ValueError("formality cannot be None")
        v = str(value).strip().lower()
        if v not in cls._ALLOWED:
            logger.error(f"Unsupported formality value: {value!r}")
            raise ValueError(f"Unsupported formality: {value!r}")
        logger.debug(f"Successfully normalized formality to: {v}")
        return v

    async def infer(self, posts: List[str]) -> Optional[str]:
        """
        Use Claude 3.5 Haiku to classify formality of posts and return the dominant style.
        Returns None if no usable text is provided or if Claude is not available.
        """
        logger.debug(f"Starting formality inference on {len(posts)} posts using Claude Haiku")
        
        if _llm is None:
            logger.warning("Claude client not available, returning default formality")
            return self.default
            
        texts = [p for p in posts if p and p.strip()]
        if not texts:
            return None

        # Sample up to 10 posts for analysis
        sample_posts = random.sample(texts, min(len(texts), 10))
        
        try:
            classification = await self._classify_posts_batch(sample_posts)
            if classification:
                logger.debug(f"Formality classification result: {classification}")
                return classification
            else:
                logger.warning("Failed to get classification from Claude")
                return self.default
                
        except Exception as exc:
            logger.error(f"Error during formality classification: {exc}")
            return self.default

    async def _classify_posts_batch(self, posts: List[str]) -> Optional[str]:
        """
        Classify a batch of posts using Claude Haiku in a single request with retry mechanism.
        """
        if _llm is None:
            logger.warning("Claude client not available for classification")
            return None
            
        # Format posts for the prompt
        posts_text = "\n\n".join(f"Post {i+1}: {post}" for i, post in enumerate(posts))
        
        # Get prompt from local template with fallback
        prompt_template = get_current_prompt("formality_analysis", FORMALITY_ANALYSIS_FALLBACK)
        prompt = prompt_template.format(posts_text=posts_text)

        for attempt in range(self._MAX_RETRIES):
            try:
                logger.debug(f"Attempting classification (attempt {attempt + 1}/{self._MAX_RETRIES})")
                response = await _llm.ainvoke(
                    [HumanMessage(content=prompt)]
                )
                response_text = response.content.strip()
                
                # Try to parse JSON response
                import re
                try:
                    # First try direct parsing
                    try:
                        result = json.loads(response_text)
                    except json.JSONDecodeError:
                        # Try to find JSON object in text
                        json_match = re.search(r'\{[\s\S]*\}', response_text)
                        if json_match:
                            result = json.loads(json_match.group())
                        else:
                            raise ValueError("No JSON object found in response")

                    label = result.get("label", "").lower()
                    score = result.get("score", 4)
                    
                    # Store the score for potential debugging
                    self._last_score = score
                    
                    # Map OpenAI response to our canonical values
                    if label == "formal":
                        logger.debug(f"Classification successful: formal (score: {score})")
                        return "formal"
                    elif label == "informal":
                        logger.debug(f"Classification successful: informal (score: {score})")
                        return "informal"
                    elif label == "neutral":
                        logger.debug(f"Classification successful: neutral (score: {score})")
                        return "neutral"
                    else:
                        logger.warning(f"Unexpected label in JSON response: {label}")
                        return "neutral"
                        
                except json.JSONDecodeError as json_err:
                    logger.warning(f"Failed to parse JSON response (attempt {attempt + 1}): {json_err}")
                    logger.debug(f"Raw response: {response_text}")
                    
                    # Fallback: try to extract label from non-JSON response
                    response_lower = response_text.lower()
                    if '"informal"' in response_lower or "'informal'" in response_lower:
                        return "informal"
                    elif '"formal"' in response_lower or "'formal'" in response_lower:
                        return "formal"
                    elif '"neutral"' in response_lower or "'neutral'" in response_lower:
                        return "neutral"
                    else:
                        logger.warning(f"Could not extract label from response: {response_text}")
                        if attempt < self._MAX_RETRIES - 1:
                            await asyncio.sleep(self._RETRY_DELAY)
                            continue
                        return "neutral"
                
            except Exception as exc:
                logger.warning(f"Error in classification attempt {attempt + 1}: {exc}")
                if attempt < self._MAX_RETRIES - 1:
                    logger.debug(f"Retrying in {self._RETRY_DELAY} seconds...")
                    await asyncio.sleep(self._RETRY_DELAY)
                else:
                    logger.error(f"All {self._MAX_RETRIES} attempts failed")
                    return None
        
        return None

    def describe(self, value: str) -> str:
        mapping = {
            "formal": consts.FORMAL_DESCRIPTION,
            "informal": consts.CASUAL_DESCRIPTION,
            "neutral": consts.NEUTRAL_DESCRIPTION,
        }
        return mapping.get(value, f"Formality preference: {value}")
    
    def get_last_score(self) -> Optional[int]:
        """
        Get the last formality score (1-7) from the most recent classification.
        Returns None if no classification has been performed yet.
        """
        return self._last_score
