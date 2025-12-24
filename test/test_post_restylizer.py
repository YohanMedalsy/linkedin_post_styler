import pytest
import datetime
from unittest.mock import AsyncMock, MagicMock, patch

# The conftest.py file handles mocking the dependencies
from src.agent_pipeline.post_restylizer import PostRestylizer
from src.services.sample_retrieval_service import SampleRetrievalService
from src.agent_pipeline.judge_evaluator import VariantEvaluation

# Mock result classes
class MockSafetyResult:
    def __init__(self, is_safe=True, reasons=None, failed_layers=None, scores=None):
        self.is_safe = is_safe
        self.reasons = reasons or []
        self.failed_layers = failed_layers or []
        self.scores = scores or {}

class MockPreservationResult:
    def __init__(self, passed=True, score=1.0, missing_items=None):
        self.passed = passed
        self.score = score
        self.missing_items = missing_items or []

class MockLinkedInResult:
    def __init__(self, is_valid=True, reasons=None, current_length=100):
        self.is_valid = is_valid
        self.reasons = reasons or []
        self.current_length = current_length

# Helper to create a mock chain that supports pipe operator
def create_mock_chain(return_value="Restyled text"):
    """Create a mock chain that supports | operator and ainvoke"""
    class MockChain:
        def __init__(self, return_value):
            self._return_value = return_value
            self.ainvoke = AsyncMock(return_value=return_value)
        
        def __or__(self, other):
            # When piped, return self (so it can be piped again)
            return self
    
    return MockChain(return_value)

# Helper to create all mock validators
def create_mock_validators():
    """Create mock validators with default passing results"""
    mock_safety_validator = MagicMock()
    mock_safety_validator.validate = MagicMock(return_value=MockSafetyResult(is_safe=True))
    
    mock_preservation_validator = MagicMock()
    mock_preservation_validator.validate = MagicMock(return_value=MockPreservationResult(passed=True, score=1.0))
    
    mock_linkedin_validator = MagicMock()
    mock_linkedin_validator.validate = MagicMock(return_value=MockLinkedInResult(is_valid=True))
    
    return mock_safety_validator, mock_preservation_validator, mock_linkedin_validator

# Helper to create mock brand manager
def create_mock_brand_manager():
    """Create mock brand profile manager"""
    mock_brand_profile = MagicMock()
    mock_brand_profile.banned_keywords = []
    mock_brand_manager_instance = AsyncMock()
    mock_brand_manager_instance.get_profile = AsyncMock(return_value=mock_brand_profile)
    return mock_brand_manager_instance

# Helper to create mock judge
def create_mock_judge(passed=True, composite_score=0.88):
    """Create mock judge with evaluation"""
    mock_evaluation = VariantEvaluation(
        metric_style_match_score=0.8,
        sbert_style_match_score=0.7,
        preservation_score=1.0,
        brand_alignment_score=0.9,
        linkedin_compliance_score=1.0,
        coherence_score=0.9,
        composite_score=composite_score,
        passed=passed,
        failing_criteria=[],
        reasoning="Good match",
        critique=None
    )
    
    mock_judge = MagicMock()
    mock_judge.evaluate = MagicMock(return_value=mock_evaluation)
    return mock_judge

# Helper to patch prompt template
def patch_prompt_template(restylizer, mock_chain):
    """Patch the prompt template to return the mock chain when piped"""
    class IntermediateChain:
        def __or__(self, other):
            return mock_chain
    restylizer.prompt_template.__or__ = lambda self, other: IntermediateChain()

# Helper to create all patches
def create_restylizer_patches(mock_safety_validator, mock_preservation_validator, 
                              mock_linkedin_validator, mock_brand_manager_instance, mock_judge,
                              fixed_now=None):
    """Create all patches needed for PostRestylizer tests"""
    mock_llm = MagicMock()
    mock_parser = MagicMock()
    
    patches = [
        patch('src.agent_pipeline.post_restylizer.get_llm_claude', return_value=mock_llm),
        patch('src.agent_pipeline.post_restylizer.ExtendedThinkingOutputParser', return_value=mock_parser),
        patch('src.agent_pipeline.post_restylizer.ContentSafetyValidator', return_value=mock_safety_validator),
        patch('src.agent_pipeline.post_restylizer.PreservationValidator', return_value=mock_preservation_validator),
        patch('src.agent_pipeline.post_restylizer.LinkedInValidator', return_value=mock_linkedin_validator),
        patch('src.agent_pipeline.post_restylizer.BrandProfileManager', return_value=mock_brand_manager_instance),
        patch('src.agent_pipeline.judge_evaluator.GPT5Judge', return_value=mock_judge),
    ]
    
    if fixed_now:
        # Patch datetime in the module where it's used
        mock_datetime_patch = patch('src.agent_pipeline.post_restylizer.datetime.datetime')
        patches.append(mock_datetime_patch)
    
    return patches

# Fixtures
@pytest.fixture
def mock_sample_service():
    """Create a mock sample retrieval service"""
    mock_service = AsyncMock(spec=SampleRetrievalService)
    mock_service.retrieve_random_samples = AsyncMock(return_value=["a sample"])
    return mock_service

@pytest.fixture
def mock_session():
    """Create a mock database session"""
    return AsyncMock()

@pytest.fixture
def default_voice_profile():
    """Default voice profile for tests"""
    return {
        "hard_constraints": {"formality": "Professional"},
        "soft_constraints": {"tone": "formal", "authoritative": True}
    }

@pytest.mark.asyncio
async def test_restyle_validPosts_restylesAllPosts(mock_sample_service, mock_session):
    mock_chain = create_mock_chain("Restyled: Hello world")
    mock_safety_validator, mock_preservation_validator, mock_linkedin_validator = create_mock_validators()
    mock_brand_manager_instance = create_mock_brand_manager()
    mock_judge = create_mock_judge()
    
    patches = create_restylizer_patches(
        mock_safety_validator, mock_preservation_validator,
        mock_linkedin_validator, mock_brand_manager_instance, mock_judge
    )
    with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
        posts = [
            {"id": "1", "text": "Hello world"},
            {"id": "2", "text": "Another post"}
        ]
        voice_profile = {
            "hard_constraints": {"formality": "Friendly", "emoji_level": "Low"},
            "soft_constraints": {"tone": "warm", "approachable": True}
        }
        restylizer = PostRestylizer(
            voice_profile=voice_profile,
            sample_retrieval_service=mock_sample_service,
            advocate_id="test_advocate",
            board_id="test_board"
        )
        
        patch_prompt_template(restylizer, mock_chain)
        restyled = await restylizer.restyle(posts, session=mock_session)

        # Verify results
        assert len(restyled) == 2
        assert restyled[0]["id"] == "1"
        assert restyled[0]["original_text"] == "Hello world"
        assert "restyled_text" in restyled[0]
        assert restyled[1]["id"] == "2"
        assert restyled[1]["original_text"] == "Another post"

@pytest.mark.asyncio
async def test_restyle_emptyList_returnsEmptyList(mock_sample_service, mock_session, default_voice_profile):
    restylizer = PostRestylizer(
        default_voice_profile,
        sample_retrieval_service=mock_sample_service,
        advocate_id="test_advocate",
        board_id="test_board"
    )
    restyled = await restylizer.restyle([], session=mock_session)
    assert restyled == []

@pytest.mark.asyncio
async def test_restyle_preservesPostMetadata(mock_sample_service, mock_session):
    fixed_now = datetime.datetime(2025, 7, 28, 12, 0, 0, tzinfo=datetime.timezone.utc)
    mock_chain = create_mock_chain("Restyled content")
    mock_safety_validator, mock_preservation_validator, mock_linkedin_validator = create_mock_validators()
    mock_brand_manager_instance = create_mock_brand_manager()
    mock_judge = create_mock_judge()
    
    patches = create_restylizer_patches(
        mock_safety_validator, mock_preservation_validator,
        mock_linkedin_validator, mock_brand_manager_instance, mock_judge,
        fixed_now=fixed_now
    )
    with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
        with patches[7] as mock_datetime:
            # Configure now() to return fixed_now regardless of arguments
            mock_datetime.now = MagicMock(return_value=fixed_now)
            # Also need to preserve timezone.utc for the code that uses datetime.timezone.utc
            import datetime as dt
            mock_datetime.timezone = dt.timezone
            # Create a post with metadata
            post_date = datetime.datetime(2025, 7, 27, tzinfo=datetime.timezone.utc)
            post = {
                "id": "123",
                "text": "Original text",
                "created_at": post_date,
                "board_id": "board-xyz",
                "is_featured": True,
                "engagement_score": 42
            }

            voice_profile = {
                "hard_constraints": {"formality": "Casual"},
                "soft_constraints": {"tone": "relaxed", "conversational": True}
            }
            restylizer = PostRestylizer(
                voice_profile,
                sample_retrieval_service=mock_sample_service,
                advocate_id="test_advocate",
                board_id="test_board"
            )
            
            patch_prompt_template(restylizer, mock_chain)
            restyled = await restylizer.restyle([post], session=mock_session)

            # Check that all metadata was preserved
            assert len(restyled) == 1
            result = restyled[0]
            assert result["id"] == "123"
            assert result["original_text"] == "Original text"
            assert result["restyled_text"] == "Restyled content"
            assert result["created_at"] == post_date
            assert result["restyled_at"] == fixed_now
            assert result["board_id"] == "board-xyz"
            assert result["is_featured"] == True
            assert result["engagement_score"] == 42
            assert "restylizer_version" in result["meta"]
            assert result["meta"]["restylizer_version"] == "v3_single_prompt"

@pytest.mark.asyncio
async def test_restyle_handlesDefaultValues(mock_sample_service, mock_session):
    fixed_now = datetime.datetime(2025, 7, 28, 12, 0, 0, tzinfo=datetime.timezone.utc)
    mock_chain = create_mock_chain("Restyled minimal post")
    mock_safety_validator, mock_preservation_validator, mock_linkedin_validator = create_mock_validators()
    mock_brand_manager_instance = create_mock_brand_manager()
    mock_judge = create_mock_judge()
    
    patches = create_restylizer_patches(
        mock_safety_validator, mock_preservation_validator,
        mock_linkedin_validator, mock_brand_manager_instance, mock_judge,
        fixed_now=fixed_now
    )
    with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
        with patches[7] as mock_datetime:
            # Configure now() to return fixed_now regardless of arguments
            mock_datetime.now = MagicMock(return_value=fixed_now)
            # Also need to preserve timezone.utc for the code that uses datetime.timezone.utc
            import datetime as dt
            mock_datetime.timezone = dt.timezone
            # Create a minimal post with no metadata
            post = {
                "id": "99",
                "text": "Minimal post"
            }

            voice_profile = {
                "hard_constraints": {"formality": "Formal"},
                "soft_constraints": {"tone": "precise", "structured": True}
            }
            restylizer = PostRestylizer(
                voice_profile=voice_profile,
                sample_retrieval_service=mock_sample_service,
                advocate_id="test_advocate",
                board_id="test_board"
            )
            
            patch_prompt_template(restylizer, mock_chain)
            restyled = await restylizer.restyle([post], session=mock_session)

            # Check that default values were applied
            assert len(restyled) == 1
            result = restyled[0]
            assert result["id"] == "99"
            assert result["original_text"] == "Minimal post"
            assert result["restyled_text"] == "Restyled minimal post"
            assert result["created_at"] == fixed_now  # Default is current time
            assert result["restyled_at"] == fixed_now
            assert result["board_id"] is None
            assert result["is_featured"] is False
            assert result["engagement_score"] == 0
            assert "restylizer_version" in result["meta"]
            assert result["meta"]["restylizer_version"] == "v3_single_prompt"
