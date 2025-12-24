import pytest
from unittest.mock import MagicMock, AsyncMock, ANY, patch

# The conftest.py file handles mocking the dependencies
from src.agent_pipeline import AgentPipeline
from src.services.sample_retrieval_service import SampleRetrievalService

@pytest.mark.asyncio
async def test_run_restylizeAndStoreCalled():
    post_selector = MagicMock()
    post_storage = AsyncMock()
    sample_retrieval_service = AsyncMock(spec=SampleRetrievalService)

    # Setup mocks
    posts = [
        {"id": "1", "text": "A"},
        {"id": "2", "text": "B"}
    ]
    post_selector.select.return_value = [{"id": "1", "text": "A"}]

    # Create a mock PostRestylizer
    mock_restyled_posts = [{"id": "1", "text": "A", "restyled_text": "Restyled A"}]
    mock_restylizer_instance = AsyncMock()
    mock_restylizer_instance.restyle.return_value = mock_restyled_posts

    # Mock the session.execute for voice profile query
    mock_session = AsyncMock()
    
    # Mock voice profile query
    mock_voice_profile = MagicMock()
    mock_voice_profile.scalar_one_or_none.return_value = MagicMock()
    mock_voice_profile.scalar_one_or_none.return_value.voice_profile = {"hard_constraints": {"formality": "Friendly"}, "soft_constraints": {"tone": "warm"}}
    
    mock_session.execute.return_value = mock_voice_profile

    with patch('src.agent_pipeline.agent_pipeline.PostRestylizer', return_value=mock_restylizer_instance):
        pipeline = AgentPipeline(post_selector, post_storage, sample_retrieval_service)
        result = await pipeline.run(mock_session, advocate_id="alice", board_id="board1", output_posts_limit=5, posts=posts)

        # Assert the PostRestylizer was created with the correct parameters
        from src.agent_pipeline.agent_pipeline import PostRestylizer
        PostRestylizer.assert_called_once_with(
            voice_profile={"hard_constraints": {"formality": "Friendly"}, "soft_constraints": {"tone": "warm"}},
            advocate_id="alice",
            board_id="board1",
            account_id=None,
            sample_retrieval_service=sample_retrieval_service
        )

        # Assert the restyle method was called with the selected posts and session
        mock_restylizer_instance.restyle.assert_awaited_once_with([{"id": "1", "text": "A"}], session=mock_session, policy_context=ANY)

        # Assert post_storage.store was called with the restyled posts
        post_storage.store.assert_awaited_once_with(mock_session, "alice", "board1", mock_restyled_posts)

        # Assert the result is the list of restyled posts
        assert result == mock_restyled_posts

@pytest.mark.asyncio
async def test_run_voiceProfileNotFound_raisesHttpException():
    post_selector = MagicMock()
    post_storage = AsyncMock()
    sample_retrieval_service = AsyncMock(spec=SampleRetrievalService)

    posts = [{"id": "1", "text": "A"}]
    post_selector.select.return_value = [{"id": "1", "text": "A"}]

    # Mock the session.execute for voice profile query to return None (not found)
    mock_session = AsyncMock()
    mock_voice_profile = MagicMock()
    mock_voice_profile.scalar_one_or_none.return_value = None
    mock_session.execute.return_value = mock_voice_profile

    pipeline = AgentPipeline(post_selector, post_storage, sample_retrieval_service)
    
    # Should raise HTTPException when voice profile is not found
    from fastapi import HTTPException
    with pytest.raises(HTTPException) as exc_info:
        await pipeline.run(mock_session, advocate_id="alice", board_id="board1", output_posts_limit=5, posts=posts)
    
    assert exc_info.value.status_code == 404
    assert "Voice profile not found" in str(exc_info.value.detail)


@pytest.mark.asyncio
async def test_run_generalException_raisesHttpException():
    post_selector = MagicMock()
    post_storage = AsyncMock()
    sample_retrieval_service = AsyncMock(spec=SampleRetrievalService)

    posts = [{"id": "1", "text": "A"}]
    post_selector.select.side_effect = Exception("Database error")

    # Mock the session.execute for voice profile query
    mock_session = AsyncMock()
    mock_voice_profile = MagicMock()
    mock_voice_profile.scalar_one_or_none.return_value = MagicMock()
    mock_voice_profile.scalar_one_or_none.return_value.voice_profile = {"hard_constraints": {"formality": "Friendly"}, "soft_constraints": {"tone": "warm"}}
    mock_session.execute.return_value = mock_voice_profile

    pipeline = AgentPipeline(post_selector, post_storage, sample_retrieval_service)
    
    # Should raise HTTPException when general exception occurs
    from fastapi import HTTPException
    with pytest.raises(HTTPException) as exc_info:
        await pipeline.run(mock_session, advocate_id="alice", board_id="board1", output_posts_limit=5, posts=posts)
    
    assert exc_info.value.status_code == 500
    assert "Database error" in str(exc_info.value.detail)
