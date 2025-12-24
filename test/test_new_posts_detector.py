import pytest
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
from sqlalchemy import Column, Integer, String
import asyncio
from src.agent_pipeline.new_posts_detector import NewPostsDetector
from src.sqlalchemy_models import Base, RestyledPost

import datetime

@pytest.mark.asyncio
async def test_has_new_posts_newId_returnsTrue():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    async_session = sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)
    async with async_session() as session:
        # Add one post to DB for advocate 'alice' and board 'board1'
        post = RestyledPost(
            advocate_id="alice",
            board_id="board1",
            source_post_id="1",
            selection_rank=0,
            original_text="A",
            restyled_text="B",
            created_at=datetime.datetime.utcnow(),
            restyled_at=datetime.datetime.utcnow(),
            is_featured=False,
            engagement_score=0,
            meta={}
        )
        session.add(post)
        await session.commit()
        detector = NewPostsDetector()
        # New post with id '2' (not in DB)
        posts = [{"id": "2"}]
        result = await detector.has_new_posts(session, posts)
        assert result is True

@pytest.mark.asyncio
async def test_has_new_posts_allIdsExist_returnsFalse():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    async_session = sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)
    async with async_session() as session:
        # Add two posts to DB for advocate 'alice' and board 'board1'
        post1 = RestyledPost(
            advocate_id="alice",
            board_id="board1",
            source_post_id="1",
            selection_rank=0,
            original_text="A",
            restyled_text="B",
            created_at=datetime.datetime.utcnow(),
            restyled_at=datetime.datetime.utcnow(),
            is_featured=False,
            engagement_score=0,
            meta={}
        )
        post2 = RestyledPost(
            advocate_id="alice",
            board_id="board1",
            source_post_id="2",
            selection_rank=1,
            original_text="C",
            restyled_text="D",
            created_at=datetime.datetime.utcnow(),
            restyled_at=datetime.datetime.utcnow(),
            is_featured=False,
            engagement_score=0,
            meta={}
        )
        session.add_all([post1, post2])
        await session.commit()
        detector = NewPostsDetector()
        posts = [{"id": "1"}, {"id": "2"}]
        result = await detector.has_new_posts(session, posts)
        assert result is False 