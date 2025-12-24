from __future__ import annotations

from typing import Any, Dict, List, Optional
import logging
import statistics

from src.style_analyzer.nlp import nlp

logger = logging.getLogger(__name__)

class WritingQualityMetric:
    """
    Evaluates writing quality (grammatical acceptability) using a CoLA-finetuned Transformer.
    Model: textattack/roberta-base-CoLA
    Score: 0.0 (Unacceptable) to 1.0 (Acceptable)
    """

    key = "writing_quality"
    inferable = True
    default = 0.8  # Assume decent quality by default
    
    _pipeline = None  # Class-level cache

    def normalize(self, value: Any) -> float:
        try:
            val = float(value)
            return max(0.0, min(1.0, val))
        except (ValueError, TypeError):
            return self.default

    def infer(self, samples: List[str]) -> Optional[float]:
        if not samples:
            return None

        pipeline = self._get_pipeline()
        if pipeline is None:
            return self.default

        all_scores = []
        
        # Process each sample
        for text in samples:
            # Split into sentences for granular scoring
            doc = nlp()(text)
            sentences = [sent.text.strip() for sent in doc.sents if len(sent.text.strip()) > 3]
            
            if not sentences:
                continue

            try:
                # Batch inference for sentences
                # Truncation=True to handle long sentences, though unlikely to exceed 512 tokens
                results = pipeline(sentences, truncation=True, batch_size=8)
                
                for res in results:
                    # CoLA models usually output LABEL_1 for Acceptable, LABEL_0 for Unacceptable
                    # We want the probability of Acceptable
                    label = res['label']
                    score = res['score']
                    
                    if label == 'LABEL_1': # Acceptable
                        all_scores.append(score)
                    else: # Unacceptable (LABEL_0)
                        # If label is Unacceptable with 0.9 confidence, quality is 0.1
                        all_scores.append(1.0 - score)
                        
            except Exception as e:
                logger.warning(f"Writing quality inference failed for sample: {e}")
                continue

        if not all_scores:
            return None

        return round(statistics.mean(all_scores), 3)

    def describe(self, value: float) -> str:
        """Generate human-readable description of writing quality score."""
        if value >= 0.8:
            return "The author writes with high grammatical quality and linguistic acceptability, demonstrating strong command of language structure and syntax."
        elif value >= 0.6:
            return "The author writes with moderate grammatical quality, with generally acceptable language structure with occasional minor issues."
        elif value >= 0.4:
            return "The author's writing shows some grammatical issues and may have problems with linguistic acceptability that affect clarity."
        else:
            return "The author's writing has significant grammatical problems and low linguistic acceptability, which may substantially impact readability and comprehension."

    @classmethod
    def _get_pipeline(cls):
        if cls._pipeline is not None:
            return cls._pipeline

        try:
            from transformers import pipeline
            # Use a specialized model for linguistic acceptability
            model_name = "textattack/roberta-base-CoLA"
            cls._pipeline = pipeline("text-classification", model=model_name, device=-1) # CPU by default
            return cls._pipeline
        except Exception as e:
            logger.warning(f"Failed to load writing quality model: {e}")
            return None
