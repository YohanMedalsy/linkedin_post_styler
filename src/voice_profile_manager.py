import logging
import uuid
import datetime
from typing import Dict, Any, List, Optional
from fastapi import HTTPException, BackgroundTasks
from sqlalchemy import select, func, desc
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.exc import IntegrityError

from src.sqlalchemy_models import VoiceProfile, Sample, PublishedPost, RestyledPost
from src.models import VoiceRequest, VoiceProfileOut, LearnRequest
from src.style_analyzer.analyzer import StyleAnalyzer
from src.style_analyzer.utils import describe_profile
from src.services.embedding_service import EmbeddingService
from src.db import async_session

logger = logging.getLogger(__name__)


async def _generate_embeddings_background(
    item_type: str,  # "sample" or "published_post"
    items: List[Dict[str, Any]]  # List of dicts with id, text, advocate_id, board_id
):
    """
    Background task to generate embeddings for samples or published posts.
    
    Args:
        item_type: Type of item ("sample" or "published_post")
        items: List of items to generate embeddings for, each with:
            - id: Item ID
            - text: Text to embed
            - advocate_id: Advocate ID
            - board_id: Board ID
    """
    if not items:
        return
    
    # Create a new session for the background task
    async with async_session() as session:
        try:
            for item in items:
                try:
                    # Generate embedding
                    embedding = await EmbeddingService.generate_embedding_async(
                        item["text"],
                        item["id"],
                        item_type
                    )
                    
                    if embedding:
                        # Update the database record with the embedding
                        if item_type == "sample":
                            result = await session.execute(
                                select(Sample).where(Sample.id == item["id"])
                            )
                            sample = result.scalar_one_or_none()
                            if sample:
                                sample.embedding = embedding
                                logger.info(f"Updated embedding for sample {item['id']}")
                        elif item_type == "published_post":
                            result = await session.execute(
                                select(PublishedPost).where(PublishedPost.id == item["id"])
                            )
                            post = result.scalar_one_or_none()
                            if post:
                                post.embedding = embedding
                                logger.info(f"Updated embedding for published_post {item['id']}")
                    else:
                        logger.warning(f"Failed to generate embedding for {item_type} {item['id']}")
                except Exception as e:
                    logger.error(f"Error generating embedding for {item_type} {item['id']}: {e}")
                    continue
            
            # Commit all updates
            await session.commit()
            logger.info(f"Completed background embedding generation for {len(items)} {item_type}(s)")
        except Exception as e:
            logger.error(f"Error in background embedding generation task: {e}")
            await session.rollback()


class VoiceProfileManager:
    """Service class for managing voice profile operations."""
    
    def __init__(self, learning_text_limit: int):
        self.learning_text_limit = learning_text_limit
    
    def schedule_embedding_generation(
        self,
        background_tasks: BackgroundTasks,
        samples: Optional[List] = None,
        published_posts: Optional[List] = None,
        advocate_id: str = None,
        board_id: str = None
    ):
        """
        Schedule background tasks to generate embeddings for samples and/or published posts.
        
        Args:
            background_tasks: FastAPI BackgroundTasks instance
            samples: Optional list of sample objects with id and text attributes
            published_posts: Optional list of published post objects with id and text attributes
            advocate_id: Advocate ID (required if samples or published_posts provided)
            board_id: Board ID (required if samples or published_posts provided)
        """
        if samples:
            items = [
                {
                    "id": s.id,
                    "text": s.text,
                    "advocate_id": advocate_id,
                    "board_id": board_id
                }
                for s in samples
            ]
            background_tasks.add_task(
                _generate_embeddings_background,
                "sample",
                items
            )
            logger.debug(f"Scheduled background embedding generation for {len(items)} samples")
        
        if published_posts:
            items = [
                {
                    "id": p.id,
                    "text": p.text,
                    "advocate_id": advocate_id,
                    "board_id": board_id
                }
                for p in published_posts
            ]
            background_tasks.add_task(
                _generate_embeddings_background,
                "published_post",
                items
            )
            logger.debug(f"Scheduled background embedding generation for {len(items)} published posts")
    
    async def create_voice_profile(
        self,
        data: VoiceRequest,
        session: AsyncSession
    ) -> VoiceProfileOut:
        """Create a new voice profile for an advocate and board combination."""
        # Validate there is no existing profile for this advocate and board
        async with session.begin():
            result = await session.execute(
                select(VoiceProfile).where(
                    VoiceProfile.advocate_id == data.advocate_id,
                    VoiceProfile.board_id == data.board_id
                )
            )
            voice_profile = result.scalar_one_or_none()

        if voice_profile:
            raise HTTPException(
                status_code=409,
                detail="Voice profile already exists for this advocate and board combination"
            )

        input_data = data.model_dump(exclude_unset=True)
        samples_texts = [sample.text for sample in data.samples] if data.samples else []
        if samples_texts:
            input_data["samples"] = samples_texts

        # Instantiate StyleAnalyzer and run analysis
        analyzer = StyleAnalyzer(input_data)
        await analyzer.run()

        profile_id = str(uuid.uuid4())

        voice_profile = VoiceProfile(
            id=profile_id,
            advocate_id=data.advocate_id,
            board_id=data.board_id,
            voice_profile=analyzer.voice_profile
        )

        samples = []
        if data.samples:
            for s in data.samples:
                # Create new sample without embedding (will be generated in background)
                samples.append(Sample(
                    id=s.id,
                    advocate_id=data.advocate_id,
                    board_id=data.board_id,
                    sample=s.text,
                    embedding=None,  # Will be generated in background
                ))

        try:
            async with session.begin():
                session.add(voice_profile)
                if samples:
                    session.add_all(samples)
        except IntegrityError as e:
            if getattr(e.orig, "pgcode", None) == "23505":  # unique violation
                raise HTTPException(
                    status_code=409,
                    detail="VoiceProfile with this advocate_id and board_id already exists",
                )
            raise

        logger.info(f"Created voice profile for advocate {data.advocate_id} with ID {profile_id}")

        return VoiceProfileOut(
            id=profile_id,
            advocate_id=data.advocate_id,
            board_id=data.board_id,
            voice_profile=describe_profile(analyzer.voice_profile, analyzer.METRIC_SPECS)
        )

    async def update_voice_profile(
        self,
        data: VoiceRequest,
        session: AsyncSession
    ) -> VoiceProfileOut:
        """Update an existing voice profile for an advocate and board combination."""
        result = await session.execute(
            select(VoiceProfile).where(
                VoiceProfile.advocate_id == data.advocate_id,
                VoiceProfile.board_id == data.board_id,
            )
        )
        vp_row = result.scalar_one_or_none()
        if not vp_row:
            raise HTTPException(
                status_code=404,
                detail="Voice profile not found for this advocate and board combination",
            )

        existing_profile: Dict[str, Any] = vp_row.voice_profile or {}

        input_data = data.model_dump(exclude_unset=True)
        sample_texts = [s.text for s in (data.samples or [])]

        metrics_registry: Dict[str, Any] = StyleAnalyzer({}).METRIC_SPECS

        voice_updates: Dict[str, Any] = {k: v for k, v in input_data.items() if k in metrics_registry}

        # If legacy (no buckets), rebuild fresh to the new structure
        is_legacy = not isinstance(existing_profile, dict) or (
            "hard_constraints" not in existing_profile and "soft_constraints" not in existing_profile
        )

        if is_legacy:
            # Normalize provided metric values → hard; then infer soft from samples
            normalized_hard: Dict[str, Any] = {}
            for key, value in voice_updates.items():
                metric = metrics_registry[key]
                if value is None:
                    continue
                try:
                    normalized_hard[key] = metric.normalize(value)
                except Exception as e:
                    raise HTTPException(status_code=422, detail=f"Invalid value for {key}: {e}")

            analyzer_input = {"samples": sample_texts, **normalized_hard}
            analyzer = StyleAnalyzer(analyzer_input)
            try:
                vp_canonical = await analyzer.run(skip_fields=set(normalized_hard.keys()))
            except ValueError as e:
                raise HTTPException(status_code=422, detail=str(e))

        else:
            # Patch current hard constraints:
            #  - value is None  → remove key from hard
            #  - otherwise      → normalize and set
            current_hard: Dict[str, Any] = dict(existing_profile.get("hard_constraints") or {})
            for key, value in voice_updates.items():
                metric = metrics_registry[key]
                if value is None:
                    current_hard.pop(key, None)
                else:
                    try:
                        current_hard[key] = metric.normalize(value)
                    except Exception as e:
                        raise HTTPException(status_code=422, detail=f"Invalid value for {key}: {e}")

            # Build analyzer input: current hard + new samples
            analyzer_input = {"samples": sample_texts, **current_hard}
            analyzer = StyleAnalyzer(analyzer_input)

            # Re-infer soft only for fields not present in hard
            try:
                vp_canonical = await analyzer.run(skip_fields=set(current_hard.keys()))
            except ValueError as e:
                raise HTTPException(status_code=422, detail=str(e))

        # Replace samples in DB (clear + insert new ones if provided)
        await session.execute(
            Sample.__table__.delete().where(
                Sample.advocate_id == data.advocate_id,
                Sample.board_id == data.board_id,
            )
        )
        if data.samples:
            for s in data.samples:
                # Create sample without embedding (will be generated in background)
                session.add(
                    Sample(
                        id=s.id,
                        advocate_id=data.advocate_id,
                        board_id=data.board_id,
                        sample=s.text,
                        embedding=None,  # Will be generated in background
                    )
                )

        # Persist canonical profile
        vp_row.voice_profile = vp_canonical
        await session.commit()

        logger.info(f"Updated voice profile for advocate {data.advocate_id} with ID {vp_row.id}")

        return VoiceProfileOut(
            id=vp_row.id,
            advocate_id=data.advocate_id,
            board_id=data.board_id,
            voice_profile=describe_profile(vp_canonical, analyzer.METRIC_SPECS),
        )

    async def learn_from_posts(
        self,
        data: LearnRequest,
        session: AsyncSession
    ) -> VoiceProfileOut:
        """Learn from published posts to refine the soft constraints of a voice profile."""

        logger.debug(f"Learn from posts request: {data}")
        # Fetch the existing voice profile
        result = await session.execute(
            select(VoiceProfile).where(
                VoiceProfile.advocate_id == data.advocate_id,
                VoiceProfile.board_id == data.board_id,
            )
        )

        vp_row = result.scalar_one_or_none()
        if not vp_row:
            raise HTTPException(
                status_code=404,
                detail="Voice profile not found for this advocate and board combination",
            )

        # Sequentially gather texts for analysis up to the defined limit.
        texts_for_analysis = []

        # Priority 1: Fetch all writing samples.
        samples_res = await session.execute(
            select(Sample.sample).where(
                Sample.advocate_id == data.advocate_id,
                Sample.board_id == data.board_id
            )
        )
        texts_for_analysis.extend(samples_res.scalars().all())

        # Priority 2: If needed, add new posts from the request payload.
        if len(texts_for_analysis) < self.learning_text_limit:
            needed = self.learning_text_limit - len(texts_for_analysis)
            new_posts_from_request = [p.text for p in data.published_posts]
            texts_for_analysis.extend(new_posts_from_request[:needed])

        # Priority 3: If still needed, add the most recent published posts from the DB.
        if len(texts_for_analysis) < self.learning_text_limit:
            needed = self.learning_text_limit - len(texts_for_analysis)
            db_posts_res = await session.execute(
                select(PublishedPost.text)
                .where(
                    PublishedPost.advocate_id == data.advocate_id,
                    PublishedPost.board_id == data.board_id
                )
                .order_by(desc(PublishedPost.created_at))
                .limit(needed)
            )
            texts_for_analysis.extend(db_posts_res.scalars().all())

        if not texts_for_analysis:
            raise HTTPException(status_code=400,
                                detail="No content available to learn from (no samples or published posts).")

        # Build analyzer input: current hard + texts for analysis
        existing_profile: Dict[str, Any] = vp_row.voice_profile or {}
        current_hard: Dict[str, Any] = dict(existing_profile.get("hard_constraints") or {})
        analyzer_input = {"samples": texts_for_analysis, **current_hard}
        analyzer = StyleAnalyzer(analyzer_input)

        # Re-infer soft only for fields not present in hard
        try:
            vp_canonical = await analyzer.run(skip_fields=set(current_hard.keys()))
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e))

        vp_row.voice_profile = vp_canonical

        # Store new published posts from the request payload
        for post_in in data.published_posts:
            # Create published post without embedding (will be generated in background)
            await session.merge(PublishedPost(
                id=post_in.id,
                advocate_id=data.advocate_id,
                board_id=data.board_id,
                text=post_in.text,
                created_at=datetime.datetime.utcnow(),
                embedding=None  # Will be generated in background
            ))

        # Commit all changes to the database.
        await session.commit()

        logger.info(f"Learned and updated voice profile for advocate {data.advocate_id}")

        return VoiceProfileOut(
            id=vp_row.id,
            advocate_id=data.advocate_id,
            board_id=data.board_id,
            voice_profile=describe_profile(vp_canonical, analyzer.METRIC_SPECS)
        )

    async def delete_voice_profile(
        self,
        advocate_id: str,
        board_id: str,
        session: AsyncSession
    ) -> dict:
        """Delete a voice profile and all associated data for an advocate and board combination."""
        # Check if voice profile exists
        result = await session.execute(
            select(VoiceProfile).where(
                VoiceProfile.advocate_id == advocate_id,
                VoiceProfile.board_id == board_id,
            )
        )
        vp_row = result.scalar_one_or_none()
        if not vp_row:
            raise HTTPException(
                status_code=404,
                detail="Voice profile not found for this advocate and board combination",
            )

        # Delete all associated data in the correct order
        # First delete dependent records, then the voice profile itself
        
        # Delete RestyledPosts
        restyled_posts_deleted = await session.execute(
            RestyledPost.__table__.delete().where(
                RestyledPost.advocate_id == advocate_id,
                RestyledPost.board_id == board_id
            )
        )
        restyled_count = restyled_posts_deleted.rowcount
        
        # Delete PublishedPosts
        published_posts_deleted = await session.execute(
            PublishedPost.__table__.delete().where(
                PublishedPost.advocate_id == advocate_id,
                PublishedPost.board_id == board_id
            )
        )
        published_count = published_posts_deleted.rowcount
        
        # Delete Samples
        samples_deleted = await session.execute(
            Sample.__table__.delete().where(
                Sample.advocate_id == advocate_id,
                Sample.board_id == board_id
            )
        )
        samples_count = samples_deleted.rowcount
        
        # Finally, delete the VoiceProfile
        await session.delete(vp_row)
        await session.commit()

        logger.info(
            f"Deleted voice profile for advocate {advocate_id}, board {board_id}. "
            f"Removed: {restyled_count} restyled posts, {published_count} published posts, {samples_count} samples"
        )

        return {
            "status": "success",
            "message": "Voice profile and all associated data deleted successfully",
            "advocate_id": advocate_id,
            "board_id": board_id,
            "deleted_counts": {
                "restyled_posts": restyled_count,
                "published_posts": published_count,
                "samples": samples_count
            }
        }
