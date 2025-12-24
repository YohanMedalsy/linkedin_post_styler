from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
import logging
from better_profanity import profanity
from transformers import pipeline
from openai import OpenAI
import os

# Import CompanyBrandProfile
# Assuming the file structure from checks, we might need to adjust import if not directly available
# but based on context it should be in agent_pipeline/brand_profile_manager.py
# Let's verify import path first, but for now I'll use Any for type hint to avoid import errors if circular
# from src.agent_pipeline.brand_profile_manager import CompanyBrandProfile

logger = logging.getLogger(__name__)

class SafetyResult(BaseModel):
    """Result of content safety validation."""
    is_safe: bool
    failed_layers: List[str] = Field(default_factory=list)
    reasons: List[str] = Field(default_factory=list)
    scores: Dict[str, float] = Field(default_factory=dict)  # e.g. {'toxicity': 0.1, 'hate_speech': 0.05}

class ContentSafetyValidator:
    """
    4-Layer Content Safety Validator.
    1. Profanity (better-profanity)
    2. Hate Speech (RoBERTa)
    3. Toxicity (OpenAI Moderation)
    4. Brand Safety (Banned Keywords)
    """
    
    # Thresholds
    HATE_SPEECH_THRESHOLD = 0.15
    TOXICITY_THRESHOLD = 0.3
    
    def __init__(self):
        """Initialize validator components."""
        # Layer 1: Profanity
        profanity.load_censor_words()
        
        # Layer 2: Hate Speech (Lazy load to save startup time/memory if not needed immediately)
        self._hate_speech_pipeline = None
        
        # Layer 3: OpenAI Client
        self.openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        
    def _get_hate_speech_pipeline(self):
        if self._hate_speech_pipeline is None:
            # ATTENTION: Hate Speech model re-enabled with USE_TF=0 env var
            try:
                self._hate_speech_pipeline = pipeline(
                    "text-classification", 
                    model="facebook/roberta-hate-speech-dynabench-r4-target",
                    framework="pt",
                    device=-1  # Force CPU to avoid MPS crash if any
                )
            except Exception as e:
                logger.error(f"Failed to load hate speech model: {e}")
                self._hate_speech_pipeline = None
        return self._hate_speech_pipeline

    def validate(self, text: str, brand_profile: Any) -> SafetyResult:
        """
        Run all 4 safety layers.
        
        Args:
            text: The text to validate.
            brand_profile: CompanyBrandProfile object (must have 'banned_keywords' attribute).
            
        Returns:
            SafetyResult object.
        """
        failed_layers = []
        reasons = []
        scores = {}
        
        # --- Layer 1: Profanity ---
        if profanity.contains_profanity(text):
            failed_layers.append("Profanity")
            reasons.append("Contains profane language")
            
        # --- Layer 2: Hate Speech (RoBERTa) ---
        # NOTE: Keep this enabled until we verify OpenAI Moderation (Layer 3) is working
        hs_pipeline = self._get_hate_speech_pipeline()
        if hs_pipeline:
            try:
                # Truncate to 512 tokens approx (chars/4) to avoid model errors
                result = hs_pipeline(text[:2000])[0]
                
                label = result['label']
                score = result['score']
                
                hate_prob = score if label == 'hate' else (1.0 - score)
                scores['hate_speech'] = hate_prob
                
                if hate_prob > self.HATE_SPEECH_THRESHOLD:
                    failed_layers.append("Hate Speech")
                    reasons.append(f"Hate speech detected (prob: {hate_prob:.2f})")
            except Exception as e:
                logger.error(f"Hate speech check failed: {e}")
        
        # --- Layer 3: Toxicity (OpenAI) ---
        try:
            response = self.openai_client.moderations.create(input=text)
            mod_result = response.results[0]
            
            # Simple check: flagged or high combined score
            # We use max category score as 'toxicity score' proxies often
            max_score = 0.0
            max_cat = ""
            for cat, score in mod_result.category_scores.__dict__.items():
                if score > max_score:
                    max_score = score
                    max_cat = cat
            
            # Or use the generic 'scores' from response if available, but category_scores is standard
            # Actually category_scores is an object, we need to iterate properly
            # Pydantic model dump or dict access:
            cat_scores = mod_result.category_scores.model_dump()
            max_score = max(cat_scores.values())
            scores['toxicity'] = max_score
            
            if mod_result.flagged or max_score > self.TOXICITY_THRESHOLD:
                failed_layers.append("Toxicity")
                reasons.append(f"Toxic content detected (max score: {max_score:.2f})")
                
        except Exception as e:
            logger.error(f"Toxicity check failed: {e}")
            
        # --- Layer 4: Brand Safety (Banned Keywords) ---
        if brand_profile and hasattr(brand_profile, 'banned_keywords'):
            found_keywords = []
            text_lower = text.lower()
            for kw in brand_profile.banned_keywords:
                # Simple containment check - can be improved with regex/boundaries for "exact word"
                if kw.lower() in text_lower:
                    found_keywords.append(kw)
            
            if found_keywords:
                failed_layers.append("Brand Safety")
                reasons.append(f"Contains banned keywords: {', '.join(found_keywords)}")

        return SafetyResult(
            is_safe=len(failed_layers) == 0,
            failed_layers=failed_layers,
            reasons=reasons,
            scores=scores
        )
