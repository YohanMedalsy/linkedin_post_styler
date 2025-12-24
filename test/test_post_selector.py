import pytest
from src.agent_pipeline.post_selector import PostSelector

def test_select_featuredPosts_limitLessThanFeatured_returnsMostRecentFeatured():
    posts = [
        {"id": "1", "user_id": "alice", "is_featured": True, "created_at": "2025-07-14T11:30:00Z"},
        {"id": "2", "user_id": "alice", "is_featured": True, "created_at": "2025-07-13T16:05:00Z"},
        {"id": "3", "user_id": "alice", "is_featured": True, "created_at": "2025-07-12T08:45:00Z"},
        {"id": "4", "user_id": "alice", "is_featured": False, "created_at": "2025-07-11T14:20:00Z"}
    ]
    selector = PostSelector(2)
    selected = selector.select(posts, 2)
    assert len(selected) == 2
    assert selected[0]["id"] == "1"
    assert selected[1]["id"] == "2"

def test_select_notEnoughFeatured_fillsWithRecentNonFeatured():
    posts = [
        {"id": "1", "user_id": "alice", "is_featured": True, "created_at": "2025-07-14T11:30:00Z"},
        {"id": "2", "user_id": "alice", "is_featured": False, "created_at": "2025-07-13T16:05:00Z", "engagement_score": 5},
        {"id": "3", "user_id": "alice", "is_featured": False, "created_at": "2025-07-12T08:45:00Z", "engagement_score": 10}
    ]
    selector = PostSelector(3)
    selected = selector.select(posts, 3)
    assert len(selected) == 3
    assert selected[0]["id"] == "1"
    assert selected[1]["id"] == "2"
    assert selected[2]["id"] == "3"

def test_select_noFeatured_returnsMostRecentByRecencyAndEngagement():
    posts = [
        {"id": "1", "user_id": "bob", "is_featured": False, "created_at": "2025-07-14T11:30:00Z", "engagement_score": 1},
        {"id": "2", "user_id": "bob", "is_featured": False, "created_at": "2025-07-13T16:05:00Z", "engagement_score": 10},
        {"id": "3", "user_id": "bob", "is_featured": False, "created_at": "2025-07-12T08:45:00Z", "engagement_score": 5}
    ]
    selector = PostSelector(2)
    selected = selector.select(posts, 2)
    assert len(selected) == 2
    assert selected[0]["id"] == "1"
    assert selected[1]["id"] == "2"

def test_select_emptyList_returnsEmptyList():
    selector = PostSelector(2)
    selected = selector.select([], 2)
    assert selected == [] 