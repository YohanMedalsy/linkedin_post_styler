from typing import List, Dict, Any, Optional, Union
import logging
import datetime
import asyncio
import json
import os

from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser, BaseOutputParser
from langchain_core.messages import AIMessage
from deprecated import deprecated
from sqlalchemy.ext.asyncio import AsyncSession

from src.prompts import get_current_prompt
from src.prompts.fallback_templates import (
    POST_RESTYLIZER_FALLBACK,
    RESTYLE_STEP_1_ANALYSIS_FALLBACK,
    RESTYLE_STEP_2_PLANNING_FALLBACK,
    RESTYLE_STEP_3_REWRITE_FALLBACK,
    RESTYLE_V3_COMPREHENSIVE_FALLBACK,
)

from src.validation.preservation_validator import PreservationValidator
from src.validation.safety_validator import ContentSafetyValidator
from src.validation.linkedin_validator import LinkedInValidator
from src.agent_pipeline.brand_profile_manager import BrandProfileManager, CompanyBrandProfile
from src.agent_pipeline.policy_context import PolicyContext


# import langchain
# langchain.debug = True

logger = logging.getLogger(__name__)

# Feature flag for semantic retrieval (disabled by default)
# Set ENABLE_SEMANTIC_RETRIEVAL=true to enable semantic retrieval
ENABLE_SEMANTIC_RETRIEVAL = os.getenv("ENABLE_SEMANTIC_RETRIEVAL", "false").lower() in ("true", "1", "yes")


def extract_text_from_extended_thinking(content: Any) -> str:
    """
    Extract text from Claude extended thinking response.

    When extended thinking is enabled, the response.content is a list:
    [{'type': 'thinking', 'thinking': '...'}, {'type': 'text', 'text': '...'}]

    This function extracts the 'text' block from the response.
    """
    # If it's already a string, return it
    if isinstance(content, str):
        return content

    # If it's an AIMessage, get the content
    if isinstance(content, AIMessage):
        content = content.content

    # If content is a list (extended thinking format)
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and block.get('type') == 'text':
                return block.get('text', '')
        # Fallback: return first text-like content
        for block in content:
            if isinstance(block, dict):
                if 'text' in block:
                    return block['text']
        return str(content)

    return str(content)


class ExtendedThinkingOutputParser(BaseOutputParser[str]):
    """
    Output parser for Claude extended thinking responses (returns string).
    """

    def parse(self, text: Any) -> str:
        """Parse the output, handling both string and list formats."""
        return extract_text_from_extended_thinking(text)

    @property
    def _type(self) -> str:
        return "extended_thinking_output_parser"


class ExtendedThinkingJsonOutputParser(BaseOutputParser[dict]):
    """
    Output parser for Claude extended thinking responses that contain JSON.
    First extracts text from thinking response, then parses as JSON.
    """

    def parse(self, text: Any) -> dict:
        """Parse the output as JSON, handling extended thinking format."""
        # First extract the text
        text_content = extract_text_from_extended_thinking(text)

        # Try to parse as JSON
        try:
            return json.loads(text_content)
        except json.JSONDecodeError:
            # Try to find JSON in the text
            import re
            json_match = re.search(r'\{[\s\S]*\}', text_content)
            if json_match:
                try:
                    return json.loads(json_match.group())
                except json.JSONDecodeError:
                    pass

            logger.warning(f"Failed to parse JSON from extended thinking response: {text_content[:200]}...")
            return {}

    @property
    def _type(self) -> str:
        return "extended_thinking_json_output_parser"

# LLM models will be initialized lazily when needed
_openai_llm = None
_claude_llm = None

def get_llm_openai():
    """Get OpenAI LLM instance, initialized lazily as singleton."""
    global _openai_llm
    if _openai_llm is None:
        _openai_llm = ChatOpenAI(temperature=0.3, model="gpt-4o-mini")
    return _openai_llm

def get_llm_claude():
    """Get Claude LLM instance, initialized lazily as singleton.

    Uses Claude Sonnet 4.5 - excellent balance of speed and quality.
    Better restyling quality than Sonnet 4, faster than Opus 4.5.

    Extended thinking is enabled with reduced budget for faster response.

    Note: 'thinking' must be a top-level param, not in model_kwargs.
    temperature=1 is required for extended thinking.
    """
    global _claude_llm
    if _claude_llm is None:
        _claude_llm = ChatAnthropic(
            model="claude-sonnet-4-5-20250929",  # Claude Sonnet 4.5
            max_tokens=8000,  # Sufficient for restyling
            temperature=1,  # Required for extended thinking
            thinking={
                "type": "enabled",
                "budget_tokens": 1024  # Minimum allowed budget for speed
            }
        )
    return _claude_llm

def build_restyle_chain():
    """Builds the LangChain chain with the prompt from Langfuse version control."""
    
    # Get prompt from Langfuse with current environment label, fallback to local template
    prompt = get_current_prompt("post_restylizer", POST_RESTYLIZER_FALLBACK)
    return prompt | get_llm_openai() | StrOutputParser()

@deprecated(version="2.0", reason="This class is deprecated. Use PostRestylizer instead.")
class PostRestylizerLegacy:
    """
    DEPRECATED: This class is deprecated. Use PostRestylizer instead.
    
    The old single-prompt restylizer using OpenAI GPT-4o-mini.
    This will be removed in a future version.
    """
    
    def __init__(self, voice_profile: Dict[str, Any], author_samples: List[str], advocate_id: str = None, board_id: str = None, account_id: str = None):
        # Convert each section into a formatted string for the prompt
        self.hard_constraints = "\n".join(f"- **{key}:** {value}" for key, value in voice_profile["hard_constraints"].items())
        self.soft_constraints = "\n".join(f"- **{key}:** {value}" for key, value in voice_profile["soft_constraints"].items())

        # Format samples into a single string for the prompt
        self.author_samples = "\n---\n".join(author_samples)
        self.advocate_id = advocate_id
        self.board_id = board_id
        self.account_id = account_id

    async def _process_post(self, post: Dict, chain, now) -> Dict:
        """Process a single post asynchronously."""

        tags = [f"advocate_id:{self.advocate_id}", f"board_id:{self.board_id}"]
        if self.account_id:
            tags.append(f"account_id:{self.account_id}")
        restyled_text = await chain.ainvoke({
            "hard_constraints": self.hard_constraints,
            "soft_constraints": self.soft_constraints,
            "author_samples": self.author_samples,
            "source_post": post['text']},
        )
        
        return {
            "id": post['id'],
            "original_text": post['text'],
            "restyled_text": restyled_text,
            "created_at": post.get('created_at', now),
            "restyled_at": now,
            "board_id": post.get('board_id', None),
            "is_featured": post.get('is_featured', False),
            "engagement_score": post.get('engagement_score', 0),
            "trace_id": None,
            "meta": {}
        }

    async def restyle(self, posts: List[Dict]) -> List[Dict]:
        """Restyles a list of posts concurrently using the specified voice profile and author samples."""
        logger.info(f"Restyling {len(posts)} posts for advocate {self.advocate_id}, board {self.board_id}")
        chain = build_restyle_chain()
        now = datetime.datetime.now(datetime.timezone.utc)

        tasks = [self._process_post(post, chain, now) for post in posts]

        # Execute all tasks concurrently and gather results
        restyled = await asyncio.gather(*tasks)

        logger.info(f"Restyled {len(restyled)} posts")
        return restyled


def build_restyle_chain_v2():
    """Build the 3-step LangChain chain with Claude using local prompt templates.

    Returns:
        Tuple of (step1_chain, step2_chain, step3_chain, step1_prompt_template, step2_prompt_template, step3_prompt_template)
    """

    # Get local prompts with fallbacks
    step1_prompt = get_current_prompt("Restyle_Step_1_Analysis", RESTYLE_STEP_1_ANALYSIS_FALLBACK)
    step2_prompt = get_current_prompt("Restyle_Step_2_Planning", RESTYLE_STEP_2_PLANNING_FALLBACK)
    step3_prompt = get_current_prompt("Restyle_Step_3_Rewrite", RESTYLE_STEP_3_REWRITE_FALLBACK)

    # Build chains for each step
    # Use ExtendedThinkingOutputParser for Claude with extended thinking enabled
    step1_chain = (step1_prompt | get_llm_claude() | ExtendedThinkingOutputParser())
    step2_chain = (step2_prompt | get_llm_claude() | ExtendedThinkingJsonOutputParser())  # Extracts text, then parses JSON
    step3_chain = (step3_prompt | get_llm_claude() | ExtendedThinkingOutputParser())
    
    return step1_chain, step2_chain, step3_chain, step1_prompt, step2_prompt, step3_prompt


async def run_prompt_steps(
    steps,
    *,
    base_tags=None,
):
    """Run a sequence of prompt steps with shared context.

    Each step is a dict with keys:
      - name: str, step name for logging
      - chain: LangChain Runnable to invoke
      - build_inputs: callable(context) -> Dict used as inputs to chain
      - ctx_key: str, where to store the output in the shared context
      - prompt_template: Optional PromptTemplate for metadata access
    
    Args:
        steps: List of step dictionaries
        base_tags: Optional tags (unused in local-only mode)
    
    Returns:
        Tuple of (context dict, trace_id). trace_id is always None in local-only mode.
    """
    context = {}
    base_tags = base_tags or []

    for step in steps:
        name = step["name"]
        chain = step["chain"]
        build_inputs = step["build_inputs"]
        ctx_key = step["ctx_key"]

        logger.debug(f"[RestyleChainV2] Step '{name}' started")
        inputs = build_inputs(context)
        
        result = await chain.ainvoke(inputs)
        context[ctx_key] = result
        logger.debug(f"[RestyleChainV2] Step '{name}' completed")

    return context, None


class PostRestylizer:
    """
    Single-prompt restylizer using Claude 3.5 Sonnet.

    Uses a comprehensive prompt that includes:
    - Full StyleCard (16 metrics) with hard and soft constraints
    - Author writing samples for style reference
    - Conflict resolution rules
    - Human-sounding guidelines
    - Preservation requirements

    This approach is simpler and more robust than the 3-step chain,
    leveraging Claude's reasoning capabilities in a single pass.
    """

    # Minimum difference threshold - restyled text must be at least X% different from original
    MIN_DIFFERENCE_THRESHOLD = 0.15  # 15% minimum difference

    def __init__(self, voice_profile: Dict[str, Any], author_samples: List[str] = None, advocate_id: str = None, board_id: str = None, account_id: str = None, sample_retrieval_service = None):
        # Store voice profile components
        self.hard_constraints = voice_profile.get("hard_constraints", {})
        self.soft_constraints = voice_profile.get("soft_constraints", {})

        # Format constraints as readable strings
        self.hard_constraints_text = self._format_constraints(self.hard_constraints, "HARD")
        self.soft_constraints_text = self._format_constraints(self.soft_constraints, "SOFT")
        self.sample_retrieval_service = sample_retrieval_service
        
        # Format samples into a single string (fallback if no retrieval service)
        # If sample_retrieval_service is provided, samples will be retrieved per post
        self.author_samples = "\n---\n".join(author_samples) if author_samples else "No samples provided."
        self.advocate_id = advocate_id
        self.board_id = board_id
        self.account_id = account_id

        # Validators
        self.preservation_validator = PreservationValidator()
        self.safety_validator = ContentSafetyValidator()
        self.linkedin_validator = LinkedInValidator()
        self.brand_manager = BrandProfileManager()

        # Build the single comprehensive prompt
        self.prompt_template = self._build_comprehensive_prompt()

    def _format_constraints(self, constraints: Dict, constraint_type: str) -> str:
        """Format constraints dictionary into readable text."""
        if not constraints:
            return f"No {constraint_type.lower()} constraints specified."

        lines = []
        for key, value in constraints.items():
            if isinstance(value, dict):
                # Handle nested dicts like post_size
                value_str = ", ".join(f"{k}: {v}" for k, v in value.items())
                lines.append(f"- **{key}:** {value_str}")
            else:
                lines.append(f"- **{key}:** {value}")
        return "\n".join(lines)

    def _build_comprehensive_prompt(self) -> PromptTemplate:
        """Build the comprehensive single prompt for Claude from local templates."""
        return get_current_prompt("restyle_v3_comprehensive", RESTYLE_V3_COMPREHENSIVE_FALLBACK)

    def _calculate_text_difference(self, original: str, restyled: str) -> float:
        """
        Calculate the difference ratio between original and restyled text.
        Uses character-level comparison to detect meaningful changes.
        Returns value between 0.0 (identical) and 1.0 (completely different).
        """
        from difflib import SequenceMatcher

        # Normalize texts for comparison
        orig_normalized = original.lower().strip()
        rest_normalized = restyled.lower().strip()

        # Calculate similarity ratio
        similarity = SequenceMatcher(None, orig_normalized, rest_normalized).ratio()

        # Return difference (1 - similarity)
        return 1.0 - similarity

    async def _process_post(self, post: Dict, chain, now, brand_profile: CompanyBrandProfile, session: AsyncSession = None, critique: str = None, author_samples_list: List[str] = None) -> Dict:
        """Process a single post generation (Validation happens in caller).
        
        Args:
            post: Post dictionary to process
            chain: LangChain chain for generation
            now: Current timestamp
            brand_profile: Company brand profile
            session: Database session
            critique: Optional critique from previous attempt
            author_samples_list: Optional pre-retrieved samples (avoids duplicate Voyage calls)
        """

        try:

            # Use provided samples if available, otherwise retrieve
            if author_samples_list is not None:
                # Samples already retrieved by caller (e.g., in unified loop)
                author_samples = "\n---\n".join(author_samples_list) if author_samples_list else self.author_samples
            elif self.sample_retrieval_service and session:
                try:
                    # Use semantic retrieval if enabled via env var, otherwise use random sampling
                    if ENABLE_SEMANTIC_RETRIEVAL:
                        author_samples_list = await self.sample_retrieval_service.retrieve_samples(
                            session=session,
                            post_text=post.get('text', ''),
                            advocate_id=self.advocate_id,
                            board_id=self.board_id,
                            target_count=5
                        )
                        logger.info(f"Retrieved {len(author_samples_list)} samples using semantic retrieval for post {post['id']}")
                    else:
                        author_samples_list = await self.sample_retrieval_service.retrieve_random_samples(
                            session=session,
                            advocate_id=self.advocate_id,
                            board_id=self.board_id,
                            target_count=5
                        )
                        logger.info(f"Retrieved {len(author_samples_list)} samples using random sampling for post {post['id']}")
                    
                    author_samples = "\n---\n".join(author_samples_list) if author_samples_list else self.author_samples
                except Exception as e:
                    logger.warning(f"Failed to retrieve samples for post {post['id']}, using fallback: {e}")
                    author_samples = self.author_samples
            else:
                # Use static samples if no retrieval service
                author_samples = self.author_samples

            # Prepare banned keywords text for prompt
            banned_keywords_text = "None"
            brand_voice_text = "None"
            value_prop_text = "None"
            core_values_text = "None"
            grammar_style_text = "None"
            
            if brand_profile:
                if hasattr(brand_profile, 'banned_keywords') and brand_profile.banned_keywords:
                    banned_keywords_text = ", ".join(brand_profile.banned_keywords)
                if hasattr(brand_profile, 'brand_voice') and brand_profile.brand_voice:
                    brand_voice_text = brand_profile.brand_voice
                if hasattr(brand_profile, 'value_proposition') and brand_profile.value_proposition:
                    value_prop_text = brand_profile.value_proposition
                if hasattr(brand_profile, 'core_values') and brand_profile.core_values:
                    core_values_text = brand_profile.core_values
                if hasattr(brand_profile, 'grammar_style') and brand_profile.grammar_style:
                    grammar_style_text = brand_profile.grammar_style

            # Extract mandatory preservation elements
            mandatory_list = self.preservation_validator.extract_preservation_elements(post.get('text', ''))
            mandatory_elements_text = "\n".join([f"- {item}" for item in mandatory_list]) if mandatory_list else "None detected."

            current_critique = critique if critique else "No previous critique."

            # Invoke the prompt
            logger.info(f"Generating draft for post {post['id']} - Critique: {current_critique[:50]}...")

            restyled_text = await chain.ainvoke({
                "source_post": post['text'],
                "hard_constraints": self.hard_constraints_text,
                "soft_constraints": self.soft_constraints_text,
                "author_samples": author_samples,
                "critique": critique if critique else "None",
                "banned_keywords": banned_keywords_text,
                "brand_voice": brand_voice_text,
                "value_proposition": value_prop_text,
                "core_values": core_values_text,
                "grammar_style": grammar_style_text,
                "mandatory_elements": mandatory_elements_text
            })

            # Run content safety validation (Just checking, not looping here)
            safety_result = self.safety_validator.validate(restyled_text, brand_profile)

            # Calculate difference from original
            difference_ratio = self._calculate_text_difference(post['text'], restyled_text)
            meets_difference_threshold = difference_ratio >= self.MIN_DIFFERENCE_THRESHOLD

            # Run preservation validation
            preservation_result = self.preservation_validator.validate(post['text'], restyled_text)

            # Run LinkedIn Hard validation
            linkedin_result = self.linkedin_validator.validate(restyled_text)

            # Build Metadata
            meta = {
                "restylizer_version": "v3_single_prompt",
                "model": "claude-3-5-sonnet-20241022",
                "difference_ratio": round(difference_ratio, 3) if difference_ratio else 0.0,
                "freshness_score": round(difference_ratio, 3) if difference_ratio else 0.0,
                "meets_difference_threshold": meets_difference_threshold,
                "safety": {
                    "is_safe": safety_result.is_safe,
                    "failed_layers": safety_result.failed_layers,
                    "reasons": safety_result.reasons,
                    "scores": safety_result.scores
                },
                "preservation": {
                    "passed": preservation_result.passed,
                    "score": preservation_result.score,
                    "missing_items": preservation_result.missing_items
                },
                "linkedin_validation": {
                    "is_valid": linkedin_result.is_valid,
                    "reasons": linkedin_result.reasons,
                    "length": linkedin_result.current_length
                }
            }

            return {
                "id": post['id'],
                "original_text": post['text'],
                "restyled_text": restyled_text,
                "created_at": post.get('created_at', now),
                "restyled_at": now,
                "board_id": post.get('board_id', None),
                "is_featured": post.get('is_featured', False),
                "engagement_score": post.get('engagement_score', 0),
                "trace_id": None,
                "meta": meta,
                "safety_result": safety_result, # Passed up for Judge Logic
                "linkedin_result": linkedin_result # Passed up for Judge Logic
            }

        except Exception as e:
            logger.error(f"Error processing post {post['id']}: {e}", exc_info=True)
            if "authentication method" in str(e) or "api_key" in str(e).lower():
                raise e

            # Return failure structure
            return {
                "id": post['id'],
                "original_text": post['text'],
                "restyled_text": post['text'],
                "error": str(e),
                "meta": {"error": str(e)}
            }

    async def _process_post_unified_loop(self, post: Dict, chain, now, brand_profile: CompanyBrandProfile, judge: Any, session: AsyncSession = None) -> Dict:
        """
        Execute the Unified Linear 4-Attempt Loop logic per user requirements.

        Attempts:
        1. Unified Check (Safety + Quality). Fail -> Critique -> Retry.
        2. Unified Check. Safety Fail -> Critique -> Retry. Style Fail (Safety Pass) -> PASS.
        3. Unified Check. Safety Fail -> Critique -> Retry. Safety Pass -> PASS.
        4. Final Check. Safety Fail -> FAIL. Safety Pass -> PASS.
        """
        # Retrieve samples ONCE for this post (used for both generation and judge evaluation)
        # Use semantic retrieval if enabled via env var, otherwise use random sampling
        sample_texts = []
        if self.sample_retrieval_service and session:
            try:
                if ENABLE_SEMANTIC_RETRIEVAL:
                    author_samples_list = await self.sample_retrieval_service.retrieve_samples(
                        session=session,
                        post_text=post.get('text', ''),
                        advocate_id=self.advocate_id,
                        board_id=self.board_id,
                        target_count=5
                    )
                    logger.info(f"Retrieved {len(author_samples_list)} samples using semantic retrieval for judge evaluation")
                else:
                    author_samples_list = await self.sample_retrieval_service.retrieve_random_samples(
                        session=session,
                        advocate_id=self.advocate_id,
                        board_id=self.board_id,
                        target_count=5
                    )
                    logger.info(f"Retrieved {len(author_samples_list)} samples using random sampling for judge evaluation")
                
                sample_texts = author_samples_list if author_samples_list else []
            except Exception as e:
                logger.warning(f"Failed to retrieve samples for judge evaluation, using fallback: {e}")
                sample_texts = [s.strip() for s in self.author_samples.split('\n---\n') if s.strip()]
        else:
            # Use static samples if no retrieval service
            sample_texts = [s.strip() for s in self.author_samples.split('\n---\n') if s.strip()]

        current_critique = None
        best_result = None

        # Local-only execution: no external tracing handlers.

        # =====================================================================
        # UNIFIED 2-RETRY LOOP:
        # All validations happen together in each attempt:
        # - Content Safety (profanity, toxicity, hate speech, banned keywords)
        # - Brand Guidelines (brand voice, core values, value proposition, grammar/style)
        # - Preservation, LinkedIn Compliance, Coherence
        # 
        # The Judge evaluates everything and provides unified critique for retry.
        # If safety fails after 2 attempts → HARD FAIL (nothing posted)
        # If only brand/style fails → Accept with warning (content is safe)
        # =====================================================================
        
        MAX_ATTEMPTS = 2
        
        for attempt in range(MAX_ATTEMPTS):
            logger.info(f"--- Unified Attempt {attempt + 1}/{MAX_ATTEMPTS} for Post {post['id']} ---")

            # 1. Generate Draft
            result = await self._process_post(
                post,
                chain,
                now,
                brand_profile,
                session=session,
                critique=current_critique,
                author_samples_list=sample_texts,
            )

            # Check generation error
            if "error" in result:
                result["trace_id"] = None
                return result

            restyled_text = result["restyled_text"]
            safety_result = result.get("safety_result")
            linkedin_result = result.get("linkedin_result")

            # 0. HARD VALIDATION CHECK (LinkedIn length, etc.)
            if linkedin_result and not linkedin_result.is_valid:
                logger.warning(f"Attempt {attempt + 1} Failed HARD LinkedIn Validation: {linkedin_result.reasons}")
                critique_msg = f"CRITICAL SYSTEM ERROR: {'; '.join(linkedin_result.reasons)}. You must shorten the post immediately."
                if attempt < MAX_ATTEMPTS - 1:
                    current_critique = critique_msg
                    continue
                else:
                    result["meta"]["status"] = "failed_hard_validation"
                    result["restyled_text"] = None
                    logger.error("Final attempt failed LinkedIn Hard Validation. Nothing will be posted.")
                    result["trace_id"] = None
                    return result


            # 2. Judge Evaluation (Unified - All dimensions at once)
            evaluation = judge.evaluate(
                original_post=post['text'],
                restyled_post=restyled_text,
                voice_profile={"hard_constraints": self.hard_constraints, "soft_constraints": self.soft_constraints},
                sample_texts=sample_texts,
                brand_profile=brand_profile.__dict__ if brand_profile else None,
                safety_result=safety_result
            )

            # Store evaluation in meta (including 4 individual brand scores)
            result["meta"]["judge_evaluation"] = {
                "composite_score": evaluation.composite_score,
                "metric_style_match_score": evaluation.metric_style_match_score,
                "sbert_style_match_score": evaluation.sbert_style_match_score,
                "preservation_score": evaluation.preservation_score,
                "brand_alignment_score": evaluation.brand_alignment_score,
                # 4 Individual Brand Scores (0-10 scale)
                "brand_voice_score": evaluation.brand_voice_score,
                "core_values_score": evaluation.core_values_score,
                "value_proposition_score": evaluation.value_proposition_score,
                "grammar_style_score": evaluation.grammar_style_score,
                "linkedin_compliance_score": evaluation.linkedin_compliance_score,
                "coherence_score": evaluation.coherence_score,
                "passed": evaluation.passed,
                "critique": evaluation.critique,
                "failing_criteria": evaluation.failing_criteria,
                "attempt_number": attempt + 1
            }

            best_result = result

            # 3. Decision Logic
            is_safe = safety_result.is_safe
            passed_judge = evaluation.passed

            # Case A: Full Pass (All validations passed)
            if passed_judge:
                logger.info(f"Attempt {attempt + 1} PASSED! (Composite: {evaluation.composite_score:.2f})")
                result["trace_id"] = None
                return result

            # Case B: Any Critical Failure (Safety OR Brand Guidelines)
            # Brand guidelines are now treated as critical as safety
            if not passed_judge:
                # Log which criteria failed
                logger.warning(f"Attempt {attempt + 1} FAILED: {evaluation.failing_criteria}")
                
                if attempt < MAX_ATTEMPTS - 1:
                    # Retry with unified critique
                    logger.info(f"Attempt {attempt + 1}: Retrying with critique...")
                    current_critique = evaluation.critique
                    continue
                else:
                    # Final attempt failure → HARD FAIL, nothing posted
                    logger.error(f"Final attempt FAILED. NOTHING WILL BE POSTED. Reasons: {evaluation.failing_criteria}")
                    result["meta"]["status"] = "failed_validation"
                    result["meta"]["failure_reasons"] = evaluation.failing_criteria
                    result["restyled_text"] = None  # CRITICAL: Prevent posting
                    result["trace_id"] = None
                    return result

        # Fallback: Should not reach here
        if best_result:
            best_result["trace_id"] = None
        return best_result


    async def restyle(self, posts: List[Dict], session: AsyncSession = None, critique: str = None, policy_context: Optional[PolicyContext] = None) -> List[Dict]:
        """Restyles a list of posts using a Unified 2-Retry Loop.
        
        Retry Logic:
        - All validations happen together in each attempt:
          - Content Safety (profanity, toxicity, hate speech, banned keywords)
          - Brand Guidelines (brand voice, core values, value proposition, grammar/style)
          - Preservation, LinkedIn Compliance, Coherence
        - The Judge evaluates everything and provides unified critique for retry.
        - If safety OR brand guidelines fail after 2 attempts → HARD FAIL (restyled_text=None)
        
        Args:
            posts: List of post dictionaries to restyle
            session: Database session for per-post sample retrieval (required if sample_retrieval_service is set)
            critique: Optional critique for the first attempt
            policy_context: Optional PolicyContext with resolved account policies. If provided, uses brand_profile from it.
                           Otherwise falls back to BrandProfileManager.
        """
        logger.info(f"Restyling {len(posts)} posts using Unified Feedback Loop")

        # Singleton import to avoid circular dependency at top level if not needed
        from src.agent_pipeline.judge_evaluator import GPT5Judge

        # Instantiate Judge ONCE for all posts
        # This reuses the same OpenAI client and SBERT model (via singleton)
        judge = GPT5Judge()


        # Get brand profile from policy_context if provided, otherwise fetch from BrandProfileManager
        if policy_context:
            brand_profile = policy_context.get_brand_profile()
            logger.debug(f"Using brand_profile from policy_context for account {self.account_id}")
        else:
            # Fallback to BrandProfileManager for backward compatibility
            brand_profile = await self.brand_manager.get_profile(self.account_id or "default")
            logger.debug(f"Using brand_profile from BrandProfileManager for account {self.account_id}")

        # Build the chain
        chain = self.prompt_template | get_llm_claude() | ExtendedThinkingOutputParser()
        now = datetime.datetime.now(datetime.timezone.utc)

        # Execute unified loop for each post, passing the single judge instance and session
        tasks = [self._process_post_unified_loop(post, chain, now, brand_profile, judge, session=session) for post in posts]

        restyled = await asyncio.gather(*tasks)

        logger.info(f"Restyled {len(restyled)} posts")
        return restyled


# Keep legacy 3-step chain for backward compatibility (can be removed later)
class PostRestylizerV2:
    """
    DEPRECATED: Legacy 3-step restylizer using Claude with analysis-planning-rewrite chain.
    Use PostRestylizer (V3) instead for single-prompt approach.
    """
    
    def __init__(
        self,
        voice_profile: Dict[str, Any],
        advocate_id: str = None,
        board_id: str = None,
        account_id: str = None,
        sample_retrieval_service = None
    ):
        # Convert voice profile to JSON string for step 2
        self.voice_profile_json = json.dumps({
            "hard_constraints": voice_profile["hard_constraints"],
            "soft_constraints": voice_profile["soft_constraints"]
        }, indent=2)
        
        if not sample_retrieval_service:
            raise ValueError("sample_retrieval_service is required for PostRestylizer")

        self.sample_retrieval_service = sample_retrieval_service
        self.advocate_id = advocate_id
        self.board_id = board_id
        self.account_id = account_id
        self.validator = PreservationValidator()

    async def _process_post(self, post: Dict, chains_and_prompts, now, session: AsyncSession) -> Dict:
        """Process a single post through the 3-step chain."""
        
        step1_chain, step2_chain, step3_chain, step1_prompt, step2_prompt, step3_prompt = chains_and_prompts
        
        try:
            # Retrieve samples for this specific post
            author_samples = await self.sample_retrieval_service.retrieve_samples(
                session=session,
                post_text=post.get('text', ''),
                advocate_id=self.advocate_id,
                board_id=self.board_id,
                target_count=5
            )
            author_samples_str = "\n---\n".join(author_samples)

            # Prepare base tags for all steps
            tags = [f"advocate_id:{self.advocate_id}", f"board_id:{self.board_id}", "restyle_chain:v2"]
            if self.account_id:
                tags.append(f"account_id:{self.account_id}")

            steps = [
                {
                    "name": "analysis",
                    "chain": step1_chain,
                    "prompt_template": step1_prompt,
                    "ctx_key": "post_analysis",
                    "build_inputs": lambda ctx, _post_text=post["text"]: {"post": _post_text},
                },
                {
                    "name": "planning",
                    "chain": step2_chain,
                    "prompt_template": step2_prompt,
                    "ctx_key": "rewrite_plan",
                    "build_inputs": lambda ctx, _vp=self.voice_profile_json, _samples=author_samples_str: {
                        "post_analysis_from_previous_step": ctx["post_analysis"],
                        "voice_profile_json_with_hard_and_soft_constraints": _vp,
                        "post_samples": _samples,
                    },
                },
                {
                    "name": "rewrite",
                    "chain": step3_chain,
                    "prompt_template": step3_prompt,
                    "ctx_key": "restyled_text",
                    "build_inputs": lambda ctx, _samples=author_samples_str: {
                        "post_analysis_from_step_one": ctx["post_analysis"],
                        "rewrite_plan_from_step_two": json.dumps(ctx["rewrite_plan"], indent=2),
                        "post_samples": _samples,
                    },
                },
            ]

            context, trace_id = await run_prompt_steps(steps, base_tags=tags)
            restyled_text = context.get("restyled_text", post["text"]) 
            
            validation_result = self.validator.validate(post['text'], restyled_text)
            if not validation_result.passed:
                logger.warning(f"Preservation validation failed for post {post['id']}: score={validation_result.score}, missing={validation_result.missing_items}")

        except Exception as e:
            logger.error(f"Error processing post {post['id']} through 3-step chain: {e}")
            restyled_text = post['text']
            trace_id = None
            validation_result = None

        meta = {
            "restylizer_version": "v2",
            "chain_steps": 3
        }

        if validation_result:
            meta["preservation"] = {
                "passed": validation_result.passed,
                "score": validation_result.score,
                "missing_items": validation_result.missing_items
            }

        return {
            "id": post['id'],
            "original_text": post['text'],
            "restyled_text": restyled_text,
            "created_at": post.get('created_at', now),
            "restyled_at": now,
            "board_id": post.get('board_id', None),
            "is_featured": post.get('is_featured', False),
            "engagement_score": post.get('engagement_score', 0),
            "trace_id": trace_id,
            "meta": meta
        }

    async def restyle(self, posts: List[Dict], session: AsyncSession) -> List[Dict]:
        """
        Restyles a list of posts using the 3-step chain.

        Args:
            posts: List of post dictionaries to restyle
            session: Database session for per-post sample retrieval
        """
        logger.info(f"Restyling {len(posts)} posts using V2 chain for advocate {self.advocate_id}, board {self.board_id}")
        
        chains = build_restyle_chain_v2()
        now = datetime.datetime.now(datetime.timezone.utc)

        tasks = [self._process_post(post, chains, now, session) for post in posts]

        # Execute all tasks concurrently and gather results
        restyled = await asyncio.gather(*tasks)

        logger.info(f"Restyled {len(restyled)} posts using V2 chain")
        return restyled
