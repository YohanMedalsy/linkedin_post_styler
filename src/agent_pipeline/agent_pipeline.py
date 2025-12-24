from src.agent_pipeline.post_selector import PostSelector
from src.agent_pipeline.post_restylizer import PostRestylizer
from src.agent_pipeline.post_storage import PostStorage
from src.agent_pipeline.policy_context import PolicyContext
from src.services.sample_retrieval_service import SampleRetrievalService

from src.sqlalchemy_models import VoiceProfile
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from typing import List, Dict, Optional
import logging
from fastapi import HTTPException

logger = logging.getLogger(__name__)

class AgentPipeline:
    def __init__(
        self, 
        post_selector: PostSelector, 
        post_storage: PostStorage,
        sample_retrieval_service: SampleRetrievalService
    ):
        self.post_selector = post_selector
        self.post_storage = post_storage
        self.sample_retrieval_service = sample_retrieval_service

    async def run(self, session: AsyncSession, advocate_id: str, board_id: str, output_posts_limit: int, posts: List[Dict], account_id: str = None, policy_context: Optional[PolicyContext] = None) -> List[Dict]:
        try:
            logger.info(f"Starting pipeline run for advocate {advocate_id}")
            
            # Fetch user's voice profile
            vp_result = await session.execute(
                select(VoiceProfile).where(
                    VoiceProfile.advocate_id == advocate_id,
                    VoiceProfile.board_id == board_id
                )
            )
            voice_profile = vp_result.scalar_one_or_none()
            if not voice_profile:
                raise HTTPException(status_code=404, detail="Voice profile not found")

            selected = self.post_selector.select(posts, output_posts_limit)
            logger.info(f"Selected {len(selected)} posts for advocate {advocate_id}")
            
            # Disabled NewPostsDetector - always process posts
            # has_new = await self.new_posts_detector.has_new_posts(session, selected)
            # if not has_new:
            #     logger.info(f"No new posts to process for advocate {advocate_id}. Skipping restyle and store.")
            #     return []

            # Create restylizer with sample_retrieval_service for per-post retrieval
            restylizer = PostRestylizer(
                voice_profile=voice_profile.voice_profile,
                advocate_id=advocate_id,
                board_id=board_id,
                account_id=account_id,
                sample_retrieval_service=self.sample_retrieval_service
            )
            # Samples will be retrieved per-post inside _process_post
            restyled = await restylizer.restyle(selected, session=session, policy_context=policy_context)
            logger.info(f"Restyled {len(restyled)} posts for advocate {advocate_id}")
            await self.post_storage.store(session, advocate_id, board_id, restyled)
            logger.info(f"Stored restyled posts in DB for advocate {advocate_id}")
            return restyled
            
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Error in run: {e}")
            raise HTTPException(status_code=500, detail=str(e))



