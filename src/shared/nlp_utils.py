"""
Shared NLP utilities with globally cached models.
This module provides singleton instances of heavy NLP models to avoid repeated loading.
"""
import logging
import spacy

logger = logging.getLogger(__name__)

# Global singleton for spaCy model
_SPACY_MODEL = None

def get_spacy_model(model_name: str = "en_core_web_sm"):
    """Get or load global spaCy model instance.
    
    Uses singleton pattern to avoid loading the model multiple times.
    The model is loaded lazily on first use.
    
    Args:
        model_name: Name of the spaCy model to load (default: en_core_web_sm)
        
    Returns:
        Loaded spaCy model
    """
    global _SPACY_MODEL
    
    if _SPACY_MODEL is None:
        logger.info(f"Loading spaCy model: {model_name}")
        _SPACY_MODEL = spacy.load(model_name)
        logger.info("spaCy model loaded successfully")
        
    return _SPACY_MODEL
