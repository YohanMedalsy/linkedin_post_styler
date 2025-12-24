from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import logging
from typing import Optional

logger = logging.getLogger(__name__)

class AIDetectionMetric:
    """
    Detects if text is likely AI-generated using a pre-trained local model.
    Uses 'Hello-SimpleAI/chatgpt-detector-roberta'.
    Free, runs locally, no API key required.
    """
    
    MODEL_NAME = "Hello-SimpleAI/chatgpt-detector-roberta"
    
    def __init__(self):
        self._tokenizer = None
        self._model = None
        
    def _load_model(self):
        if self._model is None:
            try:
                logger.info(f"Loading AI detection model: {self.MODEL_NAME}")
                self._tokenizer = AutoTokenizer.from_pretrained(self.MODEL_NAME)
                self._model = AutoModelForSequenceClassification.from_pretrained(self.MODEL_NAME)
                logger.info("AI detection model loaded successfully")
            except Exception as e:
                logger.error(f"Failed to load AI detection model: {e}")
                raise
                
    def detect(self, text: str) -> Optional[float]:
        """
        Returns probability that text is AI-generated (0.0 - 1.0).
        Returns None if detection fails.
        """
        try:
            self._load_model()
            
            inputs = self._tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
            
            with torch.no_grad():
                outputs = self._model(**inputs)
                probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)
                
            # Model output: [Human, AI] or [AI, Human]? 
            # For Hello-SimpleAI/chatgpt-detector-roberta:
            # Label 0: Human
            # Label 1: ChatGPT
            
            ai_probability = probabilities[0][1].item()
            logger.info(f"AI Detection Probability: {ai_probability:.3f}")
            
            return ai_probability
            
        except Exception as e:
            logger.error(f"AI detection failed: {e}")
            return None
