# analyzer.py
import inspect
from typing import Tuple, Optional, Type, Any, Dict, Set, List
import asyncio
import logging

from src.style_analyzer import consts
from src.style_analyzer.metrics import (
    pronoun_metric,
    vocabulary_metric,
    sentence_length_metric,
    post_size_metric,
    passive_voice_ratio_metric,
    emoji_metric,
    primary_tone_metric,
    secondary_tone_metric,
    punctuation_metric,
    logical_connector_metric,  # DEPRECATED
    sentiment_metric,
    readability_metric,
    quality_metric,
    structural_metrics,
    communication_metrics,
)

from src.style_analyzer.metrics.llm import formality_metric, signature_phrases_metric, tone_inference  # signature_phrases_metric is DEPRECATED


logger = logging.getLogger(__name__)

MetricSpec = Tuple[Optional[Type], Any]

_SPECIAL_FIELDS: Set[str] = {"samples", "advocate_id", "board_id"}

# DEPRECATED: These metrics are deprecated and excluded by default
_DEPRECATED_METRICS: Set[str] = {"punctuation_usage", "logical_connectors", "signature_phrases_metric"}


class StyleAnalyzer:
    @classmethod
    def preload_models(cls) -> None:
        pass
        #logger.debug("Attempting to preload formality pipeline...")
        #try:
        #    from src.style_analyzer.metrics.formality_metric import get_formality_pipeline
        #    get_formality_pipeline()
        #    logger.info("Formality pipeline preloaded (CPU).")
        #except Exception as e:
        #    logger.warning(f"Preload skipped (will lazy-load): {e}")

    def __init__(self, input_data: dict):
        logger.debug(f"Initializing StyleAnalyzer with input data keys: {list(input_data.keys()) if input_data else 'None'}")
        self.input_data = input_data
        self.voice_profile = {}

        # Define metric specs with their wrapper classes for custom behavior
        self.METRIC_SPECS = {
            "primary_tone": primary_tone_metric.PrimaryToneMetric(),
            "secondary_tone": secondary_tone_metric.SecondaryToneMetric(),
            "pronoun_usage": pronoun_metric.PronounUsageMetric(),
            "formality": formality_metric.FormalityMetric(),
            "emoji_style": emoji_metric.EmojiStyleMetric(),
            "vocabulary": vocabulary_metric.VocabularyMetric(),
            "sentence_length": sentence_length_metric.SentenceLengthMetric(),
            "post_size": post_size_metric.PostSizeMetric(),
            "passive_voice_ratio": passive_voice_ratio_metric.PassiveVoiceRatioMetric(),
            
            # NEW METRICS (7)
            "sentiment": sentiment_metric.SentimentMetric(),
            "readability": readability_metric.ReadabilityMetric(),
            "writing_quality": quality_metric.WritingQualityMetric(),
            "hashtag_frequency": structural_metrics.HashtagFrequencyMetric(),
            "link_frequency": structural_metrics.LinkFrequencyMetric(),
            "mention_frequency": structural_metrics.MentionFrequencyMetric(),
            "formatting_style": structural_metrics.FormattingMetric(),
            "cta_style": structural_metrics.CTAMetric(),
            "sentiment_profile": communication_metrics.SentimentProfileMetric(),
            "hedging_frequency": communication_metrics.HedgingFrequencyMetric(),
            "assertiveness": communication_metrics.AssertivenessMetric(),
            "formality_score": communication_metrics.FormalityScoreMetric(),
            "topic_preferences": communication_metrics.TopicPreferenceMetric(),
            "style_embedding": communication_metrics.StyleEmbeddingMetric(),

            # DEPRECATED metrics (kept for backwards compatibility, excluded by default)
            "punctuation_usage": punctuation_metric.PunctuationMetric(),
            "logical_connectors": logical_connector_metric.LogicalConnectorMetric(),
            "signature_phrases_metric": signature_phrases_metric.SignaturePhrasesMetric()
        }
        logger.debug(f"Initialized {len(self.METRIC_SPECS)} metrics: {list(self.METRIC_SPECS.keys())}")

    async def run(self, skip_fields: Optional[Set[str]] = None) -> Dict[str, Dict[str, Any]]:
        """
        Build voice_profile with canonical values only:
          - hard_constraints: user-provided values normalized by metric.normalize()
          - soft_constraints: inferred from samples; if not available → metric.default
        
        Note: Deprecated metrics are automatically skipped unless explicitly included in input_data.
        """
        if skip_fields is None:
            skip_fields = set()
        
        # Auto-skip deprecated metrics unless explicitly provided in input
        skip_fields = skip_fields | (_DEPRECATED_METRICS - set(self.input_data.keys()))

        logger.debug(f"Starting style analysis with skip_fields: {skip_fields}")
        
        data: Dict[str, Any] = self.input_data or {}
        samples: List[str] = (data.get("samples") or [])
        
        logger.debug(f"Processing {len(samples)} samples for analysis")

        # init buckets
        self.voice_profile = {"hard_constraints": {}, "soft_constraints": {}}
        hard = self.voice_profile["hard_constraints"]
        soft = self.voice_profile["soft_constraints"]

        # user inputs → HARD (normalize all metric fields present in input)
        logger.debug("Processing hard constraints from user input...")
        for key, metric in self.METRIC_SPECS.items():
            if key in data and data[key] is not None:
                logger.debug(f"Normalizing hard constraint for {key}: {data[key]}")
                try:
                    hard[key] = metric.normalize(data[key])
                    logger.debug(f"Successfully normalized {key} to: {hard[key]}")
                except Exception as e:
                    logger.error(f"Failed to normalize {key} with value {data[key]}: {e}")
                    raise ValueError(f"Invalid value for {key}: {e}")

            # explicit removal (value is None) — strip from hard if present
            if key in data and data[key] is None:
                logger.debug(f"Explicitly removing {key} from hard constraints")
                hard.pop(key, None)

        logger.debug(f"Hard constraints after processing: {list(hard.keys())}")

        # SOFT inference / defaults
        if samples:
            logger.debug("Processing soft constraints from samples...")
            
            # Special handling for Tone Inference (Primary & Secondary)
            # We do this before the generic loop to avoid double LLM calls
            if ("primary_tone" not in hard and "primary_tone" not in skip_fields) or \
               ("secondary_tone" not in hard and "secondary_tone" not in skip_fields):
                logger.debug("Inferring tones using ToneAnalyzer...")
                try:
                    tone_analyzer = tone_inference.ToneAnalyzer()
                    # We await it since it's async
                    p_tone, s_tone, dialect = await tone_analyzer.analyze_tone(samples)
                    
                    if "primary_tone" not in hard and "primary_tone" not in skip_fields:
                        soft["primary_tone"] = self.METRIC_SPECS["primary_tone"].normalize(p_tone)
                        logger.debug(f"Inferred primary_tone: {soft['primary_tone']}")
                        
                    if "secondary_tone" not in hard and "secondary_tone" not in skip_fields:
                        soft["secondary_tone"] = self.METRIC_SPECS["secondary_tone"].normalize(s_tone)
                        logger.debug(f"Inferred secondary_tone: {soft['secondary_tone']}")

                    # Store dialect in soft constraints (no metric wrapper needed, just a string)
                    soft["dialect"] = dialect
                    logger.debug(f"Inferred dialect: {soft['dialect']}")
                        
                except Exception as e:
                    logger.warning(f"Tone inference failed: {e}")

            # try inferring for inferable metrics not set in HARD and not skipped
            for key, metric in self.METRIC_SPECS.items():
                if key in hard or key in skip_fields:
                    logger.debug(f"Skipping {key} for inference (in hard: {key in hard}, in skip: {key in skip_fields})")
                    continue
                
                if getattr(metric, "inferable", False):
                    logger.debug(f"Attempting to infer {key} from {len(samples)} samples")
                    inferred = None
                    try:
                        inferred = metric.infer(samples)
                        if inspect.isawaitable(inferred):
                            inferred = await inferred
                        if inferred is not None:
                            soft[key] = inferred
                            logger.debug(f"Successfully inferred {key}: {inferred}")
                        else:
                            logger.debug(f"Inference for {key} returned None")
                    except Exception as e:
                        logger.warning(f"Failed to infer {key}: {e}")
                else:
                    logger.debug(f"Metric {key} is not inferable")

            # fill remaining gaps with defaults (covers non-inferable and failed inference)
            logger.debug("Filling remaining gaps with defaults...")
            for key, metric in self.METRIC_SPECS.items():
                if key in hard or key in soft or key in skip_fields:
                    logger.debug(f"Skipping {key} for default (in hard: {key in hard}, in soft: {key in soft}, in skip: {key in skip_fields})")
                    continue
                
                default = getattr(metric, "default", None)
                if default is not None and default != "default":
                    logger.debug(f"Applying default for {key}: {default}")
                    try:
                        soft[key] = metric.normalize(default)
                        logger.debug(f"Successfully applied default for {key}: {soft[key]}")
                    except Exception as e:
                        logger.warning(f"Failed to apply default for {key}: {e}")
                        # developer mistake in default; ignore silently
                        pass
        else:
            logger.debug("No samples provided, applying defaults for all non-hard metrics...")
            # no samples → put defaults for every metric not set in HARD
            for key, metric in self.METRIC_SPECS.items():
                if key in hard or key in skip_fields:
                    logger.debug(f"Skipping {key} for default (in hard: {key in hard}, in skip: {key in skip_fields})")
                    continue
                
                default = getattr(metric, "default", None)
                if default is not None and default != "default":
                    logger.debug(f"Applying default for {key}: {default}")
                    try:
                        soft[key] = metric.normalize(default)
                        logger.debug(f"Successfully applied default for {key}: {soft[key]}")
                    except Exception as e:
                        logger.warning(f"Failed to apply default for {key}: {e}")
                        pass

        logger.debug(f"Final voice profile - Hard constraints: {list(hard.keys())}, Soft constraints: {list(soft.keys())}")
        return self.voice_profile

    def verbalize_summary(self):
        logger.debug("Generating verbal summary of voice profile")
        # Combine hard_constraints and soft_constraints for display purposes
        combined = {}
        if "hard_constraints" in self.voice_profile:
            combined.update(self.voice_profile["hard_constraints"])
        if "soft_constraints" in self.voice_profile:
            combined.update(self.voice_profile["soft_constraints"])

        logger.debug(f"Combined constraints for summary: {list(combined.keys())}")

        # Get values with safe fallbacks
        #formality = combined.get('formality', 'Not specified')
        voice = combined.get('passive_voice_ratio', 'Not specified')
        pronouns = combined.get('pronoun_usage', 'Not specified')
        vocabulary = combined.get('vocabulary', 'Not specified')
        sentence_length = combined.get('sentence_length', 'Not specified')
        post_size = combined.get('post_size', 'Not specified')
        emoji = combined.get('emoji_style', 'Not specified')
        primary_tone = combined.get('primary_tone', 'Not specified')
        secondary_tone = combined.get('secondary_tone', 'Not specified')

        summary = (
            f"**Style Summary**\n\n"
            f"• Primary Tone: {primary_tone}\n"
            f"• Secondary Tone: {secondary_tone}\n"
            f"• Voice: {voice}\n"
            f"• Pronouns: {pronouns}\n"
            f"• Vocabulary: {vocabulary}\n"
            f"• Sentence Length: {sentence_length}\n"
            f"• Post Size: {post_size}\n"
            f"• Emoji Usage: {emoji}\n"
            f"• Sentiment: {combined.get('sentiment', 'N/A')}\n"
            f"• Readability: {combined.get('readability', 'N/A')}\n"
            f"• Hashtags: {combined.get('hashtag_frequency', 'N/A')}\n"
            f"• Links: {combined.get('link_frequency', 'N/A')}\n"
            f"• Mentions: {combined.get('mention_frequency', 'N/A')}\n"
            f"• Formatting: {combined.get('formatting_style', 'N/A')}\n"
            f"• CTA: {combined.get('cta_style', 'N/A')}\n"
            f"• Hedging: {combined.get('hedging_frequency', 'N/A')}\n"
            f"• Assertiveness: {combined.get('assertiveness', 'N/A')}\n"
            f"• Formality Score: {combined.get('formality_score', {}).get('formality_score', 'N/A')}\n"
        )
        
        logger.debug("Verbal summary generated successfully")
        return summary


try:
    logger.debug("Attempting to preload models during module import")
    StyleAnalyzer.preload_models()
except Exception as _e:
    logging.getLogger(__name__).warning(f"Autopreload failed: {_e}")


if __name__ == "__main__":

    #import pandas as pd

    #df = pd.read_csv("mocks/chris_posts.csv")
    #posts = df["posts"].dropna().tolist()

    user_input_custom_voice = {
        "primary_tone": "friendly",
        "secondary_tone": "warm",
        #"pronoun_usage": "",
        #"formality_level": "",
        #"emoji_style": "",
        "samples": ["I love advocacy agent", "I made a beautiful code"]
    }

    logger.info("Running StyleAnalyzer in main block")
    analyzer = StyleAnalyzer(user_input_custom_voice)
    analyzer.run()

    print(analyzer.voice_profile)
