from src.sqlalchemy_models import RestyledPost
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from dateutil import parser as date_parser
import datetime
from typing import List, Dict
import logging

logger = logging.getLogger(__name__)

class PostStorage:
    def __init__(self):
        pass

    async def store(self, session: AsyncSession, advocate_id: str, board_id: str, posts: List[Dict]):
        logger.info(f"Upserting {len(posts)} restyled posts in DB for advocate {advocate_id} and board {board_id}")
        
        # Store/update posts with selection_rank
        for idx, r in enumerate(posts):
            created_at_value = r["created_at"]
            try:
                if isinstance(created_at_value, str):
                    dt = date_parser.isoparse(created_at_value)
                elif isinstance(created_at_value, datetime.datetime):
                    dt = created_at_value
                else:
                    logger.warning(f"Invalid created_at type for post {r.get('id', 'unknown')}: {type(created_at_value)}. Using current time.")
                    dt = datetime.datetime.utcnow()
                
                if dt.tzinfo is not None:
                    dt = dt.astimezone(datetime.timezone.utc).replace(tzinfo=None)
                
                created_at = dt
            except (ValueError, TypeError) as e:
                logger.warning(f"Failed to parse created_at for post {r.get('id', 'unknown')}: {e}. Using current time.")
                created_at = datetime.datetime.utcnow()
            
            restyled_at = datetime.datetime.utcnow()
            
            # Check if post already exists
            existing_post = await session.execute(
                select(RestyledPost).where(
                    RestyledPost.advocate_id == advocate_id,
                    RestyledPost.board_id == board_id,
                    RestyledPost.source_post_id == str(r["id"])
                )
            )
            existing_post = existing_post.scalar_one_or_none()
            
            if existing_post:
                # Update existing post
                existing_post.selection_rank = idx
                existing_post.original_text = r["original_text"]
                existing_post.restyled_text = r["restyled_text"]
                existing_post.restyled_at = restyled_at
                existing_post.is_featured = r.get("is_featured", False)
                existing_post.engagement_score = r.get("engagement_score")
                existing_post.trace_id = r.get("trace_id")
                existing_post.meta = {}
                logger.debug(f"Updated existing post {r['id']} for advocate {advocate_id}")
            else:
                # Create new post
                db_obj = RestyledPost(
                    advocate_id=advocate_id,
                    board_id=board_id,
                    source_post_id=str(r["id"]),
                    selection_rank=idx,
                    original_text=r["original_text"],
                    restyled_text=r["restyled_text"],
                    created_at=created_at,
                    restyled_at=restyled_at,
                    is_featured=r.get("is_featured", False),
                    engagement_score=r.get("engagement_score"),
                    trace_id=r.get("trace_id"),
                    meta={},
                )
                session.add(db_obj)
                logger.debug(f"Created new post {r['id']} for advocate {advocate_id}")
        
        await session.commit()
        logger.info("Committed posts to DB") 
