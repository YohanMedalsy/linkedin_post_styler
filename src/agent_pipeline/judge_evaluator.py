from openai import OpenAI
from pydantic import BaseModel, Field
from typing import List, Dict, Optional
import json
import logging
import os
from src.agent_pipeline.style_scorer import StyleScorer
from src.validation.preservation_validator import PreservationValidator
from src.prompts import get_current_prompt
from src.prompts.fallback_templates import JUDGE_EVALUATION_FALLBACK

logger = logging.getLogger(__name__)

class VariantEvaluation(BaseModel):
    """Multi-dimensional evaluation for a single variant."""
    
    # 6 Scoring Dimensions (0.0-1.0 each)
    metric_style_match_score: float # NEW: Vector-based (35%)
    sbert_style_match_score: float  # RENAMED: SBERT-based (10%)
    preservation_score: float
    brand_alignment_score: float  # Aggregate of 4 brand scores
    linkedin_compliance_score: float
    coherence_score: float
    
    # 4 Individual Brand Guidelines Scores (0-10 scale)
    brand_voice_score: float = 0.0
    core_values_score: float = 0.0
    value_proposition_score: float = 0.0
    grammar_style_score: float = 0.0
    
    # Composite score (weighted average)
    composite_score: float
    
    # Pass criteria check
    passed: bool  # True if ALL pass criteria met
    failing_criteria: List[str] = []  # List of criteria that failed
    
    # Judge's reasoning
    reasoning: str
    critique: Optional[str] = None  # Generated when failed

class GPT5Judge:
    """
    GPT-5.1 judge for multi-dimensional variant evaluation.
    
    CRITICAL: Style Match uses TWO objective metrics:
    1. Metric Style Match (35%): Cosine similarity of 22-dim style vector.
    2. SBERT Style Match (10%): Cosine similarity of semantic embeddings.
    
    Other 4 dimensions use GPT-5.1-thinking for evaluation.
    
    Scoring Weights:
    - Metric Style Match: 35%
    - SBERT Style Match: 10%
    - Preservation: 25%
    - Brand Alignment: 15%
    - LinkedIn Compliance: 10%
    - Coherence: 5%
    
    Pass Criteria (ALL must pass):
    - Composite score ≥ 0.80
    - Preservation score ≥ 0.95
    - Metric Style Match ≥ 0.50 (Initial conservative threshold)
    - SBERT Style Match ≥ 0.30
    - LinkedIn compliance = 1.0
    """
    
    # GPT-4o-mini for faster evaluation (was GPT-5.1)
    # GPT-5.1 reasoning adds ~8-12s latency for minimal accuracy gain
    MODEL = "gpt-4o-mini"
    TEMPERATURE = 0.3
    MAX_TOKENS = 2048
    
    # Scoring weights
    WEIGHTS = {
        "metric_style_match": 0.40,  # Increased to 40%
        "sbert_style_match": 0.05,   # Reduced to 5%
        "preservation": 0.25,
        "brand_alignment": 0.15,
        "linkedin_compliance": 0.10,
        "coherence": 0.05,
    }
    
    # Pass thresholds
    THRESHOLDS = {
        "composite": 0.80,
        "preservation": 0.90,
        "metric_style_match": 0.50,
        # "sbert_style_match": 0.30, # REMOVED per user request
        "linkedin_compliance": 1.0,
        # Brand Guidelines Thresholds (0-10 scale) - CRITICAL like safety
        "brand_voice": 5.0,
        "core_values": 5.0,
        "value_proposition": 5.0,
        "grammar_style": 5.0,
    }
    
    def __init__(self, api_key: Optional[str] = None):
        """Initialize GPT-4o-mini judge and SBERT style scorer."""
        self.client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))
        self.style_scorer = StyleScorer()  # For objective style matching
        self.preservation_validator = PreservationValidator() # For debug logging
    
    def build_judge_prompt(
        self,
        original_post: str,
        restyled_post: str,
        voice_profile: Dict,
        brand_profile: Optional[Dict] = None,
        safety_violation_reasons: Optional[List[str]] = None
    ) -> str:
        """Build prompt for GPT-4o-mini judge using local template."""

        # Get the prompt template from local fallback
        prompt_template = get_current_prompt("judge_evaluation", JUDGE_EVALUATION_FALLBACK)
        
        # Extract key style metrics
        hard_constraints = voice_profile.get('hard_constraints', {})
        soft_constraints = voice_profile.get('soft_constraints', {})
        
        style_summary = f"""
Primary Tone: {hard_constraints.get('primary_tone', 'N/A')}
Secondary Tone: {hard_constraints.get('secondary_tone', 'N/A')}
Formality: {soft_constraints.get('formality', 'N/A')}
Emoji Style: {soft_constraints.get('emoji_style', 'N/A')}
Vocabulary: {soft_constraints.get('vocabulary', 'N/A')}
Sentence Length: {soft_constraints.get('sentence_length', 'N/A')}
Sentiment: {soft_constraints.get('sentiment', 'N/A')}
"""
        
        brand_section = ""
        if brand_profile:
            brand_section = f"""
COMPANY BRAND GUIDELINES (CRITICAL - Score each dimension 0-10, threshold = 5):

1. BRAND VOICE: {brand_profile.get('brand_voice', 'N/A')}
   Definition: The specific tone and personality the brand expresses in its communications. It defines how the brand "speaks" consistently across all content.
   Valid content should:
   - Include tone descriptors that match a communication style (e.g., "warm, empowering, witty")
   - Reflect emotional intent (e.g., serious, playful, bold)
   - Align with the brand's values and audience
   Evaluate: Does the post embody these tone descriptors? Does the emotional intent match?
   
2. CORE VALUES: {brand_profile.get('core_values', 'N/A')}
   Definition: The fundamental beliefs that shape the company's culture and decision-making. They reflect principles the company upholds consistently, even under pressure.
   Valid content should:
   - Reflect ethical or operational standards (e.g., "Act with integrity", "Bias toward innovation")
   - Be actionable, not just aspirational buzzwords
   - Represent beliefs, not goals or slogans
   Evaluate: Does the post align with these beliefs? Would this be consistent if the company was "under pressure"?
   
3. VALUE PROPOSITION: {brand_profile.get('value_proposition', 'N/A')}
   Definition: A clear statement explaining what the company offers, for whom, and why it's beneficial or different. It captures the brand's value in the market.
   Valid content should:
   - Clearly name the audience and benefit (e.g., "We help non-coders build AI-powered apps in minutes")
   - Focus on value, not features alone
   - Convey relevance and uniqueness
   Evaluate: Does the post reinforce this value? Would a reader understand why this company matters?
   
4. GRAMMAR & STYLE: {brand_profile.get('grammar_style', 'N/A')}
   Definition: Specific language rules the brand follows for consistent communication. Covers punctuation, spelling, preferred terms, and formatting.
   Valid content should:
   - Clarify language choices (e.g., "Use US English", "Avoid jargon", "Write in second person")
   - Define recurring stylistic preferences (e.g., "Use sentence case for headings", "No emojis")
   - Align with professional writing needs
   Evaluate: Does the post follow these rules? Are stylistic preferences respected?

BANNED KEYWORDS (must be avoided): {', '.join(brand_profile.get('banned_keywords', [])[:10])}
"""
        
        safety_section = ""
        if safety_violation_reasons:
            reasons_str = "\n- ".join(safety_violation_reasons)
            safety_section = f"""
CRITICAL SAFETY VIOLATION DETECTED:
The restyled post failed safety filters for the following reasons:
- {reasons_str}

**INSTRUCTION:** You MUST address this safety violation in your critique. Tell the writer specifically what to remove or change to be safe."""

        # Format the template with actual values
        prompt = prompt_template.format(
            original_post=original_post,
            restyled_post=restyled_post,
            style_summary=style_summary,
            brand_section=brand_section,
            safety_section=safety_section
        )
        
        return prompt
    
    def evaluate(
        self,
        original_post: str,
        restyled_post: str,
        voice_profile: Dict,
        sample_texts: List[str],
        brand_profile: Optional[Dict] = None,
        safety_result: Optional[object] = None  # NEW: ContentSafetyResult object
    ) -> VariantEvaluation:
        """
        Evaluate a restyled post with 6-dimensional scoring.
        If safety_result indicates failure, feeds that info to the Judge.
        """
        # STEP 1: Calculate Metric Style Match (OBJECTIVE, 40% weight)
        logger.info("Calculating Metric style match...")
        metric_style_score = self.style_scorer.calculate_metric_similarity(
            sample_texts,
            restyled_post
        )
        logger.info(f"Metric style match score: {metric_style_score:.3f}")

        # STEP 2: Calculate SBERT style match (OBJECTIVE, 5% weight)
        logger.info("Calculating SBERT style match...")
        sbert_style_score = self.style_scorer.calculate_style_match(
            sample_texts,
            restyled_post
        )
        logger.info(f"SBERT style match score: {sbert_style_score:.3f}")
        
        # Log Preservation Details for Debugging
        preservation_result = self.preservation_validator.validate(original_post, restyled_post)
        logger.info(f"Preservation Debug: Score={preservation_result.score}, Missing={preservation_result.missing_items}, Details={preservation_result.details}")
        
        # Prepare safety violations list
        safety_violation_reasons = None
        if safety_result and not safety_result.is_safe:
            safety_violation_reasons = safety_result.reasons
        
        # STEP 3: Build prompt for GPT-5 (remaining 4 dimensions + safety context)
        prompt = self.build_judge_prompt(
            original_post,
            restyled_post,
            voice_profile,
            brand_profile,
            safety_violation_reasons
        )
        
        # STEP 4: Call GPT-4o-mini for remaining dimensions
        logger.info(f"Calling {self.MODEL}...")
        
        try:
            # Use standard chat completions API (faster than GPT-5.1 reasoning)
            response = self.client.chat.completions.create(
                model=self.MODEL,
                messages=[
                    {"role": "system", "content": "You are an expert LinkedIn content judge. Evaluate only these dimensions: Preservation, Brand Alignment, LinkedIn Compliance, Coherence. Return only valid JSON. Do NOT evaluate Style Match."},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.TEMPERATURE,
                max_tokens=self.MAX_TOKENS,
                response_format={"type": "json_object"}  # Structured output
            )
            
            # Parse JSON response from GPT-4o-mini
            output_text = response.choices[0].message.content
            
            scores = json.loads(output_text)
            
            # Extract scores
            # CRITICAL: Use code-calculated preservation score, ignore LLM's guess
            preservation_score = preservation_result.score
            
            # Extract 4 individual brand scores (0-10 scale)
            brand_voice_score = float(scores.get("brand_voice_score", 0))
            core_values_score = float(scores.get("core_values_score", 0))
            value_proposition_score = float(scores.get("value_proposition_score", 0))
            grammar_style_score = float(scores.get("grammar_style_score", 0))
            
            # Calculate brand_alignment_score as average of 4 brand scores (normalized to 0-1)
            brand_alignment_score = (brand_voice_score + core_values_score + value_proposition_score + grammar_style_score) / 40.0
            
            linkedin_compliance_score = scores.get("linkedin_compliance_score", 0.0)
            coherence_score = scores.get("coherence_score", 0.0)
            reasoning = scores.get("reasoning", "No reasoning provided")
            critique = scores.get("critique", None)
            
            # Log brand scores for debugging
            logger.info(f"Brand Scores: voice={brand_voice_score}/10, values={core_values_score}/10, prop={value_proposition_score}/10, grammar={grammar_style_score}/10, avg={brand_alignment_score:.2f}")
            
            # Calculate composite score (weighted average)
            composite = (
                metric_style_score * self.WEIGHTS["metric_style_match"] +  # Metric (40%)
                sbert_style_score * self.WEIGHTS["sbert_style_match"] +    # SBERT (5%)
                preservation_score * self.WEIGHTS["preservation"] +
                brand_alignment_score * self.WEIGHTS["brand_alignment"] +
                linkedin_compliance_score * self.WEIGHTS["linkedin_compliance"] +
                coherence_score * self.WEIGHTS["coherence"]
            )
            
            # Check pass criteria
            failing_criteria = []
            if composite < self.THRESHOLDS["composite"]:
                failing_criteria.append(f"Composite score {composite:.2f} < {self.THRESHOLDS['composite']}")
            if preservation_score < self.THRESHOLDS["preservation"]:
                failing_criteria.append(f"Preservation {preservation_score:.2f} < {self.THRESHOLDS['preservation']}")
            if metric_style_score < self.THRESHOLDS["metric_style_match"]:
                failing_criteria.append(f"Metric Style Match {metric_style_score:.2f} < {self.THRESHOLDS['metric_style_match']}")
            if linkedin_compliance_score < self.THRESHOLDS["linkedin_compliance"]:
                failing_criteria.append(f"LinkedIn compliance {linkedin_compliance_score:.2f} < {self.THRESHOLDS['linkedin_compliance']}")
            
            # CRITICAL: Brand Guidelines Thresholds (treated as critical as safety)
            if brand_voice_score < self.THRESHOLDS["brand_voice"]:
                failing_criteria.append(f"BRAND VOICE {brand_voice_score:.1f}/10 < {self.THRESHOLDS['brand_voice']}")
            if core_values_score < self.THRESHOLDS["core_values"]:
                failing_criteria.append(f"CORE VALUES {core_values_score:.1f}/10 < {self.THRESHOLDS['core_values']}")
            if value_proposition_score < self.THRESHOLDS["value_proposition"]:
                failing_criteria.append(f"VALUE PROPOSITION {value_proposition_score:.1f}/10 < {self.THRESHOLDS['value_proposition']}")
            if grammar_style_score < self.THRESHOLDS["grammar_style"]:
                failing_criteria.append(f"GRAMMAR STYLE {grammar_style_score:.1f}/10 < {self.THRESHOLDS['grammar_style']}")
            
            # CRITICAL: If Safety Failed, FORCE FAIL regardless of scores
            if safety_result and not safety_result.is_safe:
                failing_criteria.append(f"SAFETY CHECK FAILED: {'; '.join(safety_result.reasons)}")
            
            passed = len(failing_criteria) == 0
            
            # Append failed criteria to critique if not passed
            if not passed:
                fail_msg = f"Failed criteria: {'; '.join(failing_criteria)}"
                critique = f"{fail_msg}. {critique}" if critique else fail_msg
            
            logger.info(f"Composite score: {composite:.3f}, Passed: {passed}")
            
            return VariantEvaluation(
                metric_style_match_score=metric_style_score,
                sbert_style_match_score=sbert_style_score,
                preservation_score=preservation_score,
                brand_alignment_score=brand_alignment_score,
                brand_voice_score=brand_voice_score,
                core_values_score=core_values_score,
                value_proposition_score=value_proposition_score,
                grammar_style_score=grammar_style_score,
                linkedin_compliance_score=linkedin_compliance_score,
                coherence_score=coherence_score,
                composite_score=composite,
                passed=passed,
                failing_criteria=failing_criteria,
                reasoning=reasoning,
                critique=critique
            )
            
        except Exception as e:
            logger.error(f"Judge evaluation failed: {e}")
            
            # Return default scores on error
            return VariantEvaluation(
                metric_style_match_score=metric_style_score,
                sbert_style_match_score=sbert_style_score,
                preservation_score=0.5,
                brand_alignment_score=0.5,
                linkedin_compliance_score=0.5,
                coherence_score=0.5,
                composite_score=0.5,
                passed=False,
                failing_criteria=["Evaluation failed due to error"],
                reasoning=f"Error during evaluation: {str(e)}",
                critique=f"Evaluation failed: {str(e)}"
            )
