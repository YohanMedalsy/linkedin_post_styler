# src/style_analyzer/metrics/formality_metric.py
"""
DEPRECATED: This RoBERTa-based formality metric is deprecated.
Use src.style_analyzer.metrics.llm.formality_metric.FormalityMetric instead.
This file will be removed in a future version.
"""
from __future__ import annotations
from typing import Any, List, Optional
from collections import Counter
import threading
import asyncio
import torch
import logging

from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
from src.style_analyzer import consts

logger = logging.getLogger(__name__)

_PIPELINE = None
_PIPELINE_LOCK = threading.Lock()

def get_formality_pipeline():
    """
    Thread-safe lazy init of the HF pipeline.
    You can later move this to a shared module if you reuse elsewhere.
    """
    global _PIPELINE
    if _PIPELINE is not None:
        logger.debug("Returning existing formality pipeline instance")
        return _PIPELINE

    with _PIPELINE_LOCK:
        if _PIPELINE is not None:
            logger.debug("Formality pipeline already initialized in another thread")
            return _PIPELINE

        logger.debug("Initializing formality pipeline...")
        model_name = "s-nlp/roberta-base-formality-ranker"
        device = -1              # CPU
        torch_dtype = torch.float32

        try:
            logger.debug(f"Loading model: {model_name}")
            model = AutoModelForSequenceClassification.from_pretrained(
                model_name,
                torch_dtype=torch_dtype,
            )
            logger.debug("Model loaded successfully")
            
            logger.debug("Loading tokenizer...")
            tok = AutoTokenizer.from_pretrained(model_name)
            logger.debug("Tokenizer loaded successfully")

            logger.debug("Creating pipeline...")
            _PIPELINE = pipeline(
                task="text-classification",
                model=model,
                tokenizer=tok,
                function_to_apply="softmax",
                truncation=True,
                max_length=256,
                device=device,
            )
            logger.debug("Formality pipeline created successfully")
            return _PIPELINE
        except Exception as e:
            logger.error(f"Failed to initialize formality pipeline: {e}")
            raise


def _batched(xs: List[str], batch_size: int):
    for i in range(0, len(xs), batch_size):
        yield xs[i:i+batch_size]


class FormalityMetric:
    """
    DEPRECATED: This RoBERTa-based formality metric is deprecated.
    Use src.style_analyzer.metrics.llm.formality_metric.FormalityMetric instead.
    
    Canonical values returned by normalize()/infer():
      - "formal"    (P(formal) >= 0.60)
      - "informal"  (P(formal) <= 0.40)
      - "neutral"   (otherwise)

    Inference runs the ranker over posts, aggregates per-post buckets,
    then picks the dominant style with a ≥60% majority; otherwise "neutral".
    """

    key = "formality"
    inferable = True
    default = "neutral"

    _ALLOWED = {"formal", "informal", "neutral"}

    # bucket thresholds (aligned with your original logic)
    _FORMAL_MIN = 0.60
    _INFORMAL_MAX = 0.40

    def __init__(self) -> None:
        import warnings
        warnings.warn(
            "FormalityMetric (RoBERTa) is deprecated. Use src.style_analyzer.metrics.llm.formality_metric.FormalityMetric instead.",
            DeprecationWarning,
            stacklevel=2
        )
        # minimal diagnostics (kept simple for the "short" style)
        self._counts = Counter()
        self._total = 0
        logger.debug("FormalityMetric (deprecated) initialized")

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

    async def infer(self, posts: List[str], batch_size: int = 32) -> Optional[str]:
        """
        Run the formality ranker over posts and return a canonical label.
        Returns None if no usable text is provided.
        """
        logger.debug(f"Starting formality inference on {len(posts)} posts with batch_size={batch_size}")
        texts = [p for p in posts if p and p.strip()]
        if not texts:
            return None

        clf = get_formality_pipeline()

        def _run():
            counts = Counter()
            total = 0

            for chunk in _batched(texts, batch_size):
                # We request the top label per item.
                # Many rankers return labels like "formal" / "informal" (or "LABEL_0" etc.).
                # We convert to P(formal) as:
                #   - if top label is 'formal' → p_formal = score
                #   - if top label is 'informal' → p_formal = 1 - score
                # If labels are generic (e.g., LABEL_0/LABEL_1), you may need a mapping.
                results = clf(chunk, batch_size=batch_size, return_all_scores=False)

                logger.debug(f"Formality ranker results: {results}")

                total += len(results)
                for item in results:
                    label = str(item.get("label", "")).lower()
                    score = float(item.get("score", 0.0))
                    if "formal" in label:
                        p_formal = score
                    elif "informal" in label:
                        p_formal = 1.0 - score
                    else:
                        # Fallback: treat score as formality if label is unknown
                        p_formal = score

                    # bucket per thresholds
                    if p_formal >= self._FORMAL_MIN:
                        counts["formal"] += 1
                    elif p_formal <= self._INFORMAL_MAX:
                        counts["informal"] += 1
                    else:
                        counts["neutral"] += 1

            return counts, total

        # Offload CPU-bound HF inference to a thread to avoid blocking the event loop
        loop = asyncio.get_running_loop()
        self._counts, self._total = await loop.run_in_executor(None, _run)

        if self._total == 0:
            return None

        formal_ratio   = self._counts["formal"]   / self._total
        informal_ratio = self._counts["informal"] / self._total
        neutral_ratio  = self._counts["neutral"]  / self._total

        # majority rule (>= 60%), else neutral — matches your original heuristic
        if formal_ratio >= 0.60:
            return "formal"
        if informal_ratio >= 0.60:
            return "informal"
        if neutral_ratio >= 0.60:
            return "neutral"
        return "neutral"

    def describe(self, value: str) -> str:
        mapping = {
            "formal": consts.FORMAL_DESCRIPTION,
            "informal": consts.CASUAL_DESCRIPTION,
            "neutral": consts.NEUTRAL_DESCRIPTION,
        }
        return mapping.get(value, f"Formality preference: {value}")