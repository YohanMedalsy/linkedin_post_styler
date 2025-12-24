from typing import List, Dict
import logging

logger = logging.getLogger(__name__)

class PostSelector:
    def __init__(self, posting_limit: int):
        self.posting_limit = posting_limit

    def select(self, posts: List[Dict], output_posts_limit: int) -> List[Dict]:
        logger.info(f"Selecting up to {output_posts_limit} posts from {len(posts)} candidates")

        featured = [p for p in posts if p.get("is_featured")]
        non_featured = [p for p in posts if not p.get("is_featured")]

        featured_sorted = sorted(featured, key=lambda x: x["created_at"], reverse=True)
        selected = featured_sorted[:output_posts_limit]

        if len(selected) < output_posts_limit:
            remaining = output_posts_limit - len(selected)
            non_featured_sorted = sorted(non_featured, key=lambda x: (x["created_at"], x["engagement_score"]), reverse=True)
            selected += non_featured_sorted[:remaining]

        logger.info(f"Selected {len(selected)} posts")

        return selected