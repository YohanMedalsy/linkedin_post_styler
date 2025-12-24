from src.sqlalchemy_models import RestyledPost
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from typing import List, Dict
import logging

logger = logging.getLogger(__name__)

class NewPostsDetector:
    def __init__(self):
        pass

    async def has_new_posts(self, session: AsyncSession, posts: List[Dict]) -> bool:
        result = await session.execute(select(RestyledPost.source_post_id))
        existing_ids = set(row[0] for row in result.fetchall())
        new_ids = set(str(p["id"]) for p in posts)
        has_new = not new_ids.issubset(existing_ids)
        logger.info(f"Change detection: {len(new_ids - existing_ids)} new posts detected" if has_new else "No new posts detected")
        return has_new 