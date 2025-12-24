import logging
import asyncio
from typing import List, Dict, Optional, Any
import datetime

from src.agent_pipeline.post_restylizer import PostRestylizer
from src.agent_pipeline.judge_evaluator import GPT5Judge, VariantEvaluation
from src.agent_pipeline.retrieval_service import SemanticRetrievalService
from src.agent_pipeline.brand_profile_manager import BrandProfileManager, CompanyBrandProfile

logger = logging.getLogger(__name__)

class Orchestrator:
    """
    Main controller for the AI Ghostwriting Pipeline.
    
    Coordinates:
    1. Retrieval of relevant samples (SemanticRetrievalService)
    2. Fetching of brand constraints (BrandProfileManager)
    3. Generation of restyled content (PostRestylizer)
    4. Evaluation and feedback loop (GPT5Judge)
    """
    
    def __init__(self):
        self.retrieval_service = SemanticRetrievalService()
        self.brand_manager = BrandProfileManager()
        self.judge = GPT5Judge()
        
        # We initialize Restylizer per request usually, but can keep a reference if needed
        # For now, we'll instantiate it inside process_post to pass specific profiles
        
    async def process_post(
        self,
        post: Dict[str, Any],
        voice_profile: Dict[str, Any],
        all_samples: List[str],
        advocate_id: str,
        board_id: str,
        company_id: str,
        account_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Process a single post through the full pipeline with feedback loop.
        """
        logger.info(f"Orchestrator processing post {post.get('id')} for advocate {advocate_id}")
        
        # 1. Fetch Company Brand Profile
        brand_profile = await self.brand_manager.get_profile(company_id)
        
        # 2. Retrieve Relevant Samples (Top-5)
        # If retrieval service is active, it uses embeddings. Otherwise falls back to random/all.
        relevant_samples = await self.retrieval_service.retrieve_relevant_samples(
            query_text=post['text'],
            advocate_id=advocate_id,
            limit=5,
            all_samples=all_samples
        )
        logger.info(f"Selected {len(relevant_samples)} relevant samples")
        
        # 3. Initialize Restylizer with specific context
        # Note: We might want to merge brand constraints into voice_profile here
        # For now, we pass them as is, assuming Restylizer might be updated to handle them
        # or we inject them into hard_constraints.
        
        # Inject brand constraints into hard constraints for the restylizer
        if brand_profile.banned_keywords:
            voice_profile.setdefault('hard_constraints', {})
            voice_profile['hard_constraints']['banned_keywords'] = ", ".join(brand_profile.banned_keywords)
            
        restylizer = PostRestylizer(
            voice_profile=voice_profile,
            author_samples=relevant_samples,
            advocate_id=advocate_id,
            board_id=board_id,
            account_id=account_id
        )
        
        # 4. Generation & Evaluation Loop (Max 1 retry)
        max_retries = 1
        current_try = 0
        best_result = None
        best_score = -1.0
        
        while current_try <= max_retries:
            logger.info(f"Generation attempt {current_try + 1}/{max_retries + 1}...")
            
            # Generate (pass critique if retrying)
            critique = None
            if current_try > 0 and best_result and best_result.get('evaluation'):
                critique = best_result['evaluation'].get('critique')
                logger.info(f"Retrying with critique: {critique}")

            results = await restylizer.restyle([post], critique=critique)
            result = results[0]
            restyled_text = result['restyled_text']
            
            # Evaluate
            logger.info("Evaluating variant...")
            evaluation = self.judge.evaluate(
                original_post=post['text'],
                restyled_post=restyled_text,
                voice_profile=voice_profile,
                sample_texts=relevant_samples,
                brand_profile=brand_profile.to_dict()
            )
            
            # Track best result
            if evaluation.composite_score > best_score:
                best_score = evaluation.composite_score
                best_result = result
                # Attach evaluation to result
                best_result['evaluation'] = {
                    "passed": evaluation.passed,
                    "composite_score": evaluation.composite_score,
                    "scores": {
                        "metric_style_match": evaluation.metric_style_match_score,
                        "sbert_style_match": evaluation.sbert_style_match_score,
                        "preservation": evaluation.preservation_score,
                        "brand_alignment": evaluation.brand_alignment_score,
                        "linkedin_compliance": evaluation.linkedin_compliance_score,
                        "engagement": evaluation.engagement_score,
                        "coherence": evaluation.coherence_score
                    },
                    "critique": evaluation.critique
                }
            
            if evaluation.passed:
                logger.info(f"Variant passed with score {evaluation.composite_score:.2f}")
                return best_result
                
            # If failed, log and retry if possible
            logger.info(f"Variant failed (Score: {evaluation.composite_score:.2f}). Critique: {evaluation.critique}")
            current_try += 1
            
        logger.info(f"Max retries reached. Returning best result (Score: {best_score:.2f})")
        return best_result
            
        # 7. Finalize Result
        result['evaluation'] = {
            "passed": evaluation.passed,
            "composite_score": evaluation.composite_score,
            "scores": {
                "metric_style_match": evaluation.metric_style_match_score,
                "sbert_style_match": evaluation.sbert_style_match_score,
                "preservation": evaluation.preservation_score,
                "brand_alignment": evaluation.brand_alignment_score,
                "linkedin_compliance": evaluation.linkedin_compliance_score,
                "engagement": evaluation.engagement_score,
                "coherence": evaluation.coherence_score
            },
            "critique": evaluation.critique
        }
        
        return result

    async def run_batch(self, posts: List[Dict], **kwargs) -> List[Dict]:
        """Run batch processing concurrently."""
        tasks = [self.process_post(post, **kwargs) for post in posts]
        return await asyncio.gather(*tasks)
