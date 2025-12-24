import pytest
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
from src.agent_pipeline.post_storage import PostStorage
from src.sqlalchemy_models import Base, RestyledPost
import datetime

@pytest.mark.asyncio
async def test_store_upsertPosts_dbContainsUpsertedPosts_forAdvocate():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    async_session = sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)
    async with async_session() as session:
        # Add an old post for advocate 'alice' and board 'board1'
        old_post = RestyledPost(
            advocate_id="alice",
            board_id="board1",
            source_post_id="old",
            selection_rank=0,
            original_text="Old",
            restyled_text="Old restyled",
            created_at=datetime.datetime.utcnow(),
            restyled_at=datetime.datetime.utcnow(),
            is_featured=False,
            engagement_score=0,
            meta={}
        )
        session.add(old_post)
        await session.commit()
        # Store new posts for advocate 'alice' and board 'board1'
        storage = PostStorage()
        new_posts = [
            {"id": "1", "original_text": "A", "restyled_text": "A*", "created_at": "2025-07-14T11:30:00Z", "is_featured": False, "engagement_score": 0},
            {"id": "2", "original_text": "B", "restyled_text": "B*", "created_at": "2025-07-14T11:30:00Z", "is_featured": False, "engagement_score": 0}
        ]
        await storage.store(session, "alice", "board1", new_posts)
        # Check DB for advocate 'alice' and board 'board1'
        result = await session.execute(RestyledPost.__table__.select().where(
            RestyledPost.advocate_id == "alice",
            RestyledPost.board_id == "board1"
        ))
        rows = result.fetchall()
        assert len(rows) == 3  # old post + 2 new posts
        ids = {row.source_post_id for row in rows}
        assert ids == {"old", "1", "2"}
        # Check DB for other advocate is empty
        result = await session.execute(RestyledPost.__table__.select().where(
            RestyledPost.advocate_id == "bob",
            RestyledPost.board_id == "board1"
        ))
        rows = result.fetchall()
        assert len(rows) == 0 