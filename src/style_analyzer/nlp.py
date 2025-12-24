# src/style_analyzer/nlp.py
"""
Shared spaCy pipeline loader (singleton).
All metrics should import and call `nlp()` instead of loading spaCy themselves.

Why:
- Prevents multiple loads of "en_core_web_sm" (heavy, slow, memory-hungry).
- Centralizes config (model name, pipe setup).
- Safe to call from async code; loading happens once in a thread-safe way.

Usage:
    from src.style_analyzer.nlp import nlp
    doc = nlp()(text)
    for doc in nlp().pipe(texts): ...
"""

from __future__ import annotations
from typing import Optional
import threading
import spacy
import logging

logger = logging.getLogger(__name__)

# Default model can be overridden via set_model_name() before first use.
_DEFAULT_MODEL = "en_core_web_sm"

# Internal state
__NLP = None
__LOCK = threading.Lock()
__MODEL_NAME = _DEFAULT_MODEL


def set_model_name(model_name: str) -> None:
    """
    Optionally set a different spaCy model BEFORE the first call to nlp().
    Subsequent calls after the pipeline is created will ignore changes.
    """
    global __MODEL_NAME
    with __LOCK:
        if __NLP is None:
            logger.debug(f"Setting spaCy model name to: {model_name}")
            __MODEL_NAME = model_name
        else:
            logger.debug(f"Ignoring model name change to {model_name} - pipeline already initialized")
        # else: already initialized; ignore (or raise if you prefer strictness)


def nlp():
    """
    Return a singleton spaCy Language pipeline.
    Thread-safe lazy initialization.
    """
    global __NLP
    if __NLP is not None:
        logger.debug("Returning existing spaCy pipeline instance")
        return __NLP

    with __LOCK:
        if __NLP is None:
            logger.info(f"Initializing spaCy pipeline with model: {__MODEL_NAME}")
            try:
                __NLP = spacy.load(__MODEL_NAME)
                logger.info(f"Successfully loaded spaCy model: {__MODEL_NAME}")
                # Optional: light config for speed (tune as you wish)
                # e.g., disable NER if you don't need it:
                # __NLP.disable_pipes("ner")
                # Or enforce sentence segmentation on newlines:
                # __NLP.add_pipe("sentencizer", first=True)
            except Exception as e:
                logger.error(f"Failed to load spaCy model {__MODEL_NAME}: {e}")
                raise
        else:
            logger.debug("spaCy pipeline already initialized in another thread")

    return __NLP