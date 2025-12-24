import pytest
import uuid
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi import HTTPException
from sqlalchemy.exc import IntegrityError
from pydantic import ValidationError

from src.models import VoiceRequest, SampleIn, VoiceProfileOut, LearnRequest, PublishedPostIn
from src.sqlalchemy_models import VoiceProfile, Sample, PublishedPost


class MockAsyncContextManager:
    """Mock async context manager for database session.begin() operations."""
    def __init__(self, session):
        self.session = session
    
    async def __aenter__(self):
        return self.session
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        return None


class TestPydanticModels:
    """Test suite for Pydantic model validation - these test the models themselves."""

    def test_voice_request_pydantic_validation(self):
        """Test VoiceRequest Pydantic model validation."""
        # Test valid request
        request = VoiceRequest(
            advocate_id="test_advocate",
            board_id="test_board",
            primary_tone="Friendly",
            secondary_tone="Warm"
        )
        assert request.advocate_id == "test_advocate"
        assert request.board_id == "test_board"
        assert request.primary_tone == "Friendly"
        assert request.secondary_tone == "Warm"
        assert request.pronoun_usage is None
        assert request.formality_level is None
        assert request.emoji_style is None
        assert request.samples is None

    def test_voice_request_pydantic_validation_required_fields(self):
        """Test VoiceRequest Pydantic validation for required fields."""
        # Test missing required fields
        with pytest.raises(ValidationError) as exc_info:
            VoiceRequest(
                advocate_id="test_advocate",
                # Missing board_id
                primary_tone="Friendly",
                secondary_tone="Warm"
            )
        assert "board_id" in str(exc_info.value)

        with pytest.raises(ValidationError) as exc_info:
            VoiceRequest(
                advocate_id="test_advocate",
                board_id="test_board",
                # Missing primary_tone
                secondary_tone="Warm"
            )
        assert "primary_tone" in str(exc_info.value)

        with pytest.raises(ValidationError) as exc_info:
            VoiceRequest(
                advocate_id="test_advocate",
                board_id="test_board",
                primary_tone="Friendly",
                # Missing secondary_tone
            )
        assert "secondary_tone" in str(exc_info.value)

    def test_voice_request_pydantic_validation_field_types(self):
        """Test VoiceRequest Pydantic validation for field types."""
        # Test invalid field types
        with pytest.raises(ValidationError) as exc_info:
            VoiceRequest(
                advocate_id=123,  # Should be string
                board_id="test_board",
                primary_tone="Friendly",
                secondary_tone="Warm"
            )
        assert "advocate_id" in str(exc_info.value)

        with pytest.raises(ValidationError) as exc_info:
            VoiceRequest(
                advocate_id="test_advocate",
                board_id="test_board",
                primary_tone=["Friendly"],  # Should be string
                secondary_tone="Warm"
            )
        assert "primary_tone" in str(exc_info.value)

    def test_voice_request_pydantic_validation_optional_fields(self):
        """Test VoiceRequest Pydantic validation for optional fields."""
        # Test that optional fields can be None
        request = VoiceRequest(
            advocate_id="test_advocate",
            board_id="test_board",
            primary_tone="Friendly",
            secondary_tone="Warm",
            pronoun_usage=None,
            formality_level=None,
            emoji_style=None,
            samples=None
        )
        assert request.pronoun_usage is None
        assert request.formality_level is None
        assert request.emoji_style is None
        assert request.samples is None

        # Test that optional fields accept valid values
        request_with_values = VoiceRequest(
            advocate_id="test_advocate",
            board_id="test_board",
            primary_tone="Friendly",
            secondary_tone="Warm",
            pronoun_usage="first_person",
            formality_level="informal",
            emoji_style="occasionally"
        )
        assert request_with_values.pronoun_usage == "first_person"
        assert request_with_values.formality_level == "informal"
        assert request_with_values.emoji_style == "occasionally"

    def test_voice_request_pydantic_validation_extra_fields(self):
        """Test VoiceRequest Pydantic validation with extra fields (model_config allows extra)."""
        # Test that extra fields are allowed due to model_config = {"extra": "allow"}
        request = VoiceRequest(
            advocate_id="test_advocate",
            board_id="test_board",
            primary_tone="Friendly",
            secondary_tone="Warm",
            extra_field="should_be_allowed"  # Extra field
        )
        assert hasattr(request, 'extra_field')
        assert request.extra_field == "should_be_allowed"

    def test_sample_in_pydantic_validation(self):
        """Test SampleIn Pydantic model validation."""
        # Test valid sample
        sample = SampleIn(text="This is a sample text")
        assert sample.text == "This is a sample text"
        assert sample.id is not None  # Should have auto-generated ID
        assert isinstance(sample.id, str)

        # Test with explicit ID
        sample_with_id = SampleIn(id="custom_id", text="Another sample")
        assert sample_with_id.id == "custom_id"
        assert sample_with_id.text == "Another sample"

    def test_sample_in_pydantic_validation_required_fields(self):
        """Test SampleIn Pydantic validation for required fields."""
        # Test missing required text field
        with pytest.raises(ValidationError) as exc_info:
            SampleIn()  # Missing text field
        assert "text" in str(exc_info.value)

        with pytest.raises(ValidationError) as exc_info:
            SampleIn(id="test_id")  # Missing text field
        assert "text" in str(exc_info.value)

    def test_sample_in_pydantic_validation_field_types(self):
        """Test SampleIn Pydantic validation for field types."""
        # Test invalid field types
        with pytest.raises(ValidationError) as exc_info:
            SampleIn(text=123)  # Should be string
        assert "text" in str(exc_info.value)

        with pytest.raises(ValidationError) as exc_info:
            SampleIn(id=123, text="test")  # ID should be string
        assert "id" in str(exc_info.value)

    def test_sample_in_pydantic_validation_empty_text(self):
        """Test SampleIn Pydantic validation with empty text."""
        # Test empty string text
        sample = SampleIn(text="")
        assert sample.text == ""
        assert sample.id is not None

        # Test whitespace-only text
        sample_whitespace = SampleIn(text="   ")
        assert sample_whitespace.text == "   "
        assert sample_whitespace.id is not None

    def test_voice_profile_out_model(self):
        """Test VoiceProfileOut model validation."""
        profile_out = VoiceProfileOut(
            id="profile_id",
            advocate_id="test_advocate",
            board_id="test_board",
            voice_profile={"test": "profile"}
        )
        assert profile_out.id == "profile_id"
        assert profile_out.advocate_id == "test_advocate"
        assert profile_out.board_id == "test_board"
        assert profile_out.voice_profile == {"test": "profile"}


class TestSQLAlchemyModels:
    """Test suite for SQLAlchemy model validation - these test the database models."""

    def test_voice_profile_sqlalchemy_model(self):
        """Test VoiceProfile SQLAlchemy model."""
        profile = VoiceProfile(
            id="test_id",
            advocate_id="test_advocate",
            board_id="test_board",
            voice_profile={"hard_constraints": {}, "soft_constraints": {}}
        )
        assert profile.id == "test_id"
        assert profile.advocate_id == "test_advocate"
        assert profile.board_id == "test_board"
        assert profile.voice_profile == {"hard_constraints": {}, "soft_constraints": {}}

    def test_sample_sqlalchemy_model(self):
        """Test Sample SQLAlchemy model."""
        sample = Sample(
            id="sample_id",
            advocate_id="test_advocate",
            board_id="test_board",
            sample="This is a sample text"
        )
        assert sample.id == "sample_id"
        assert sample.advocate_id == "test_advocate"
        assert sample.board_id == "test_board"
        assert sample.sample == "This is a sample text"


class TestVoiceProfileManager:
    """Tests that actually call VoiceProfileManager with mocked StyleAnalyzer."""

    @pytest.fixture
    def mock_session(self):
        """Create a mock database session."""
        session = AsyncMock()
        
        # Mock the async context manager for session.begin()
        session.begin = MagicMock(return_value=MockAsyncContextManager(session))
        
        # Mock session.execute to return proper result objects
        mock_result = AsyncMock()
        mock_result.scalar_one_or_none.return_value = None
        mock_result.scalars.return_value.all.return_value = []
        session.execute = AsyncMock(return_value=mock_result)
        
        session.commit = AsyncMock()
        session.add = MagicMock()
        session.add_all = MagicMock()
        return session

    @pytest.fixture
    def mock_style_analyzer(self):
        """Create a mock StyleAnalyzer that behaves like the real one."""
        analyzer = MagicMock()
        analyzer.run = AsyncMock()
        analyzer.voice_profile = {
            "hard_constraints": {
                "primary_tone": "friendly",
                "secondary_tone": "warm",
                "pronoun_usage": "first_person",
                "formality_level": "informal",
                "emoji_style": "occasionally"
            },
            "soft_constraints": {
                "post_size": "moderate",
                "punctuation_style": "balanced",
                "vocabulary_level": "intermediate"
            }
        }
        analyzer.METRIC_SPECS = {
            "primary_tone": MagicMock(),
            "secondary_tone": MagicMock(),
            "pronoun_usage": MagicMock(),
            "formality_level": MagicMock(),
            "emoji_style": MagicMock(),
            "post_size": MagicMock(),
            "punctuation_style": MagicMock(),
            "vocabulary_level": MagicMock()
        }
        return analyzer

    @pytest.mark.asyncio
    async def test_create_voice_profile(self, mock_style_analyzer):
        """Test actual VoiceProfileManager.create_voice_profile with mocked StyleAnalyzer."""
        # Create a fresh mock session for this test
        session = AsyncMock()
        
        # Mock the async context manager for session.begin()
        session.begin = MagicMock(return_value=MockAsyncContextManager(session))
        
        # Mock session.execute to return proper result objects - NO existing profile
        mock_result = AsyncMock()
        mock_result.scalar_one_or_none = MagicMock(return_value=None)
        session.execute = AsyncMock(return_value=mock_result)
        
        session.commit = AsyncMock()
        session.add = MagicMock()
        session.add_all = MagicMock()

        # Create test request
        request = VoiceRequest(
            advocate_id="test_advocate",
            board_id="test_board",
            primary_tone="Friendly",
            secondary_tone="Warm",
            pronoun_usage="first_person",
            formality_level="informal",
            emoji_style="occasionally",
            samples=[
                SampleIn(id="sample1", text="This is a sample post for testing."),
                SampleIn(id="sample2", text="Another sample with different style.")
            ]
        )

        with patch('src.voice_profile_manager.StyleAnalyzer', return_value=mock_style_analyzer) as mock_style_analyzer_class, \
             patch('src.voice_profile_manager.describe_profile', return_value={"description": "test profile"}):
            
            from src.voice_profile_manager import VoiceProfileManager
            voice_manager = VoiceProfileManager(learning_text_limit=10)
            
            # This is the actual integration test - calling the real method
            result = await voice_manager.create_voice_profile(request, session)

        # Verify the result
        assert isinstance(result, VoiceProfileOut)
        assert result.advocate_id == "test_advocate"
        assert result.board_id == "test_board"
        assert result.voice_profile == {"description": "test profile"}

        # Verify StyleAnalyzer constructor was called with correct parameters
        mock_style_analyzer_class.assert_called_once()
        
        # Verify the input data passed to StyleAnalyzer constructor
        analyzer_call_args = mock_style_analyzer_class.call_args[0][0]  # First positional argument
        assert analyzer_call_args["primary_tone"] == "Friendly"
        assert analyzer_call_args["secondary_tone"] == "Warm"
        assert analyzer_call_args["pronoun_usage"] == "first_person"
        assert analyzer_call_args["formality_level"] == "informal"
        assert analyzer_call_args["emoji_style"] == "occasionally"
        assert "samples" in analyzer_call_args
        assert len(analyzer_call_args["samples"]) == 2
        assert analyzer_call_args["samples"][0] == "This is a sample post for testing."
        assert analyzer_call_args["samples"][1] == "Another sample with different style."

        # Verify analyzer.run() was called
        mock_style_analyzer.run.assert_called_once()

        # Verify database operations
        session.add.assert_called_once()
        session.add_all.assert_called_once()

    @pytest.mark.asyncio
    async def test_update_voice_profile(self, mock_session, mock_style_analyzer):
        """Test actual VoiceProfileManager.update_voice_profile with mocked StyleAnalyzer."""
        # Setup existing profile
        existing_profile = VoiceProfile(
            id="existing_id",
            advocate_id="test_advocate",
            board_id="test_board",
            voice_profile={
                "hard_constraints": {
                    "primary_tone": "professional",
                    "formality_level": "formal"
                },
                "soft_constraints": {
                    "post_size": "moderate"
                }
            }
        )

        # Setup mocks - return existing profile
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = existing_profile
        mock_session.execute = AsyncMock(return_value=mock_result)

        # Create test request
        request = VoiceRequest(
            advocate_id="test_advocate",
            board_id="test_board",
            primary_tone="Friendly",
            secondary_tone="Warm",
            pronoun_usage="first_person",
            formality_level="informal",
            emoji_style="occasionally",
            samples=[
                SampleIn(id="sample1", text="Updated sample 1"),
                SampleIn(id="sample2", text="Updated sample 2")
            ]
        )

        # Mock metric normalization
        mock_metric = MagicMock()
        mock_metric.normalize.side_effect = lambda x: x.lower() if isinstance(x, str) else x
        mock_style_analyzer.METRIC_SPECS = {
            "primary_tone": mock_metric,
            "secondary_tone": mock_metric,
            "pronoun_usage": mock_metric,
            "formality_level": mock_metric,
            "emoji_style": mock_metric
        }

        with patch('src.voice_profile_manager.StyleAnalyzer', return_value=mock_style_analyzer) as mock_style_analyzer_class, \
             patch('src.voice_profile_manager.describe_profile', return_value={"description": "updated profile"}):
            
            from src.voice_profile_manager import VoiceProfileManager
            voice_manager = VoiceProfileManager(learning_text_limit=10)
            
            # This is the actual integration test - calling the real method
            result = await voice_manager.update_voice_profile(request, mock_session)

        # Verify the result
        assert isinstance(result, VoiceProfileOut)
        assert result.id == "existing_id"
        assert result.advocate_id == "test_advocate"
        assert result.board_id == "test_board"

        # Verify StyleAnalyzer was called with correct parameters
        assert mock_style_analyzer_class.call_count == 2  # Once for METRIC_SPECS, once for actual analysis
        
        # Get the second call (the actual analysis call)
        actual_call_args = mock_style_analyzer_class.call_args_list[1][0][0]  # Second call, first positional argument
        assert actual_call_args["primary_tone"] == "friendly"  # Normalized
        assert actual_call_args["formality_level"] == "informal"  # Normalized
        assert actual_call_args["secondary_tone"] == "warm"  # Added and normalized
        assert actual_call_args["pronoun_usage"] == "first_person"  # Added and normalized
        assert actual_call_args["emoji_style"] == "occasionally"  # Added and normalized
        assert "samples" in actual_call_args
        assert len(actual_call_args["samples"]) == 2
        assert actual_call_args["samples"][0] == "Updated sample 1"
        assert actual_call_args["samples"][1] == "Updated sample 2"

        # Verify analyzer.run() was called with correct skip_fields
        mock_style_analyzer.run.assert_called_once()
        run_call_args = mock_style_analyzer.run.call_args
        skip_fields = run_call_args[1]["skip_fields"]  # skip_fields is a keyword argument
        expected_skip_fields = {"primary_tone", "formality_level", "secondary_tone", "pronoun_usage", "emoji_style"}
        assert skip_fields == expected_skip_fields

        # Verify database operations
        mock_session.commit.assert_called_once()

    @pytest.mark.asyncio
    async def test_samples_overwrite_existing(self, mock_session, mock_style_analyzer):
        """Test that samples in update request completely overwrite existing samples."""
        # Setup existing profile
        existing_profile = VoiceProfile(
            id="existing_id",
            advocate_id="test_advocate",
            board_id="test_board",
            voice_profile={
                "hard_constraints": {},
                "soft_constraints": {}
            }
        )

        # Setup mocks
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = existing_profile
        mock_result.scalars.return_value.all.return_value = []
        mock_session.execute = AsyncMock(return_value=mock_result)

        # Create test request with new samples
        request = VoiceRequest(
            advocate_id="test_advocate",
            board_id="test_board",
            primary_tone="Friendly",
            secondary_tone="Warm",
            samples=[
                SampleIn(id="new_sample1", text="New sample 1"),
                SampleIn(id="new_sample2", text="New sample 2")
            ]
        )

        with patch('src.voice_profile_manager.StyleAnalyzer', return_value=mock_style_analyzer) as mock_style_analyzer_class, \
             patch('src.voice_profile_manager.describe_profile', return_value={"description": "updated profile"}):
            
            from src.voice_profile_manager import VoiceProfileManager
            voice_manager = VoiceProfileManager(learning_text_limit=10)
            
            # This is the actual integration test - calling the real method
            result = await voice_manager.update_voice_profile(request, mock_session)

        # Verify the result
        assert isinstance(result, VoiceProfileOut)
        assert result.id == "existing_id"

        # Verify StyleAnalyzer was called with the new samples
        assert mock_style_analyzer_class.call_count == 2  # Once for METRIC_SPECS, once for actual analysis
        
        # Get the second call (the actual analysis call)
        actual_call_args = mock_style_analyzer_class.call_args_list[1][0][0]  # Second call, first positional argument
        assert "samples" in actual_call_args
        assert len(actual_call_args["samples"]) == 2
        assert actual_call_args["samples"][0] == "New sample 1"
        assert actual_call_args["samples"][1] == "New sample 2"

        # Verify database operations - samples should be replaced
        mock_session.commit.assert_called_once()

    @pytest.mark.asyncio
    async def test_samples_affect_only_soft_constraints(self, mock_session, mock_style_analyzer):
        """Test that samples are used only for soft constraints inference, not hard constraints."""
        # Setup existing profile with hard constraints
        existing_profile = VoiceProfile(
            id="existing_id",
            advocate_id="test_advocate",
            board_id="test_board",
            voice_profile={
                "hard_constraints": {
                    "primary_tone": "professional",
                    "formality_level": "formal"
                },
                "soft_constraints": {
                    "post_size": "moderate"
                }
            }
        )

        # Setup mocks
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = existing_profile
        mock_result.scalars.return_value.all.return_value = []
        mock_session.execute = AsyncMock(return_value=mock_result)

        # Create test request with samples
        request = VoiceRequest(
            advocate_id="test_advocate",
            board_id="test_board",
            primary_tone="Friendly",
            secondary_tone="Warm",
            samples=[
                SampleIn(id="sample1", text="Sample for soft constraints inference"),
                SampleIn(id="sample2", text="Another sample for inference")
            ]
        )

        # Mock metric normalization
        mock_metric = MagicMock()
        mock_metric.normalize.side_effect = lambda x: x.lower() if isinstance(x, str) else x
        mock_style_analyzer.METRIC_SPECS = {
            "primary_tone": mock_metric,
            "secondary_tone": mock_metric,
            "pronoun_usage": mock_metric,
            "formality_level": mock_metric,
            "emoji_style": mock_metric
        }

        with patch('src.voice_profile_manager.StyleAnalyzer', return_value=mock_style_analyzer) as mock_style_analyzer_class, \
             patch('src.voice_profile_manager.describe_profile', return_value={"description": "updated profile"}):
            
            from src.voice_profile_manager import VoiceProfileManager
            voice_manager = VoiceProfileManager(learning_text_limit=10)
            
            # This is the actual integration test - calling the real method
            result = await voice_manager.update_voice_profile(request, mock_session)

        # Verify the result
        assert isinstance(result, VoiceProfileOut)
        assert result.id == "existing_id"

        # Verify StyleAnalyzer was called with correct parameters
        assert mock_style_analyzer_class.call_count == 2  # Once for METRIC_SPECS, once for actual analysis
        
        # Get the second call (the actual analysis call)
        actual_call_args = mock_style_analyzer_class.call_args_list[1][0][0]  # Second call, first positional argument
        
        # Verify samples are included
        assert "samples" in actual_call_args
        assert len(actual_call_args["samples"]) == 2
        
        # Verify hard constraints are included (normalized)
        assert actual_call_args["primary_tone"] == "friendly"  # Updated from request
        assert actual_call_args["formality_level"] == "formal"  # Preserved from existing profile
        assert actual_call_args["secondary_tone"] == "warm"  # Added from request

        # Verify analyzer.run() was called with correct skip_fields
        mock_style_analyzer.run.assert_called_once()
        run_call_args = mock_style_analyzer.run.call_args
        skip_fields = run_call_args[1]["skip_fields"]
        expected_skip_fields = {"primary_tone", "formality_level", "secondary_tone"}
        assert skip_fields == expected_skip_fields

        # This means samples will only affect soft constraints (fields not in skip_fields)
        # Hard constraints are preserved, samples only affect soft constraints

    @pytest.mark.asyncio
    async def test_learn_from_posts_basic_functionality(self, mock_session, mock_style_analyzer):
        """Test basic learn_from_posts functionality with samples and published posts."""
        # Setup existing profile
        existing_profile = VoiceProfile(
            id="existing_id",
            advocate_id="test_advocate",
            board_id="test_board",
            voice_profile={
                "hard_constraints": {
                    "primary_tone": "professional",
                    "formality_level": "formal"
                },
                "soft_constraints": {
                    "post_size": "moderate"
                }
            }
        )

        # Setup mocks
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = existing_profile
        
        # Create side effect for different queries
        call_count = 0
        def mock_execute_side_effect(*args, **kwargs):
            nonlocal call_count
            exec_result = MagicMock()
            call_count += 1
            
            if call_count == 1:  # First call - VoiceProfile query
                exec_result.scalar_one_or_none.return_value = existing_profile
            elif call_count == 2:  # Second call - Sample query
                exec_result.scalars.return_value.all.return_value = ["Sample text 1", "Sample text 2"]
            else:  # Third call - PublishedPost query
                exec_result.scalars.return_value.all.return_value = []  # No DB posts
            return exec_result
        
        mock_session.execute = AsyncMock(side_effect=mock_execute_side_effect)

        # Create test request
        request = LearnRequest(
            advocate_id="test_advocate",
            board_id="test_board",
            published_posts=[
                PublishedPostIn(id="post1", text="New published post 1"),
                PublishedPostIn(id="post2", text="New published post 2")
            ]
        )

        with patch('src.voice_profile_manager.StyleAnalyzer', return_value=mock_style_analyzer) as mock_style_analyzer_class, \
             patch('src.voice_profile_manager.describe_profile', return_value={"description": "learned profile"}):
            
            from src.voice_profile_manager import VoiceProfileManager
            voice_manager = VoiceProfileManager(learning_text_limit=5)
            
            # This is the actual integration test - calling the real method
            result = await voice_manager.learn_from_posts(request, mock_session)

        # Verify the result
        assert isinstance(result, VoiceProfileOut)
        assert result.id == "existing_id"
        assert result.advocate_id == "test_advocate"
        assert result.board_id == "test_board"

        # Verify StyleAnalyzer was called with correct parameters
        assert mock_style_analyzer_class.call_count == 1  # Only once for actual analysis
        
        # Get the call arguments
        actual_call_args = mock_style_analyzer_class.call_args[0][0]  # First positional argument
        
        # Verify samples are included (samples + published posts up to limit)
        assert "samples" in actual_call_args
        assert len(actual_call_args["samples"]) == 4  # 2 samples + 2 published posts
        assert actual_call_args["samples"][0] == "Sample text 1"
        assert actual_call_args["samples"][1] == "Sample text 2"
        assert actual_call_args["samples"][2] == "New published post 1"
        assert actual_call_args["samples"][3] == "New published post 2"
        
        # Verify hard constraints are preserved
        assert actual_call_args["primary_tone"] == "professional"
        assert actual_call_args["formality_level"] == "formal"

        # Verify analyzer.run() was called with correct skip_fields
        mock_style_analyzer.run.assert_called_once()
        run_call_args = mock_style_analyzer.run.call_args
        skip_fields = run_call_args[1]["skip_fields"]
        expected_skip_fields = {"primary_tone", "formality_level"}
        assert skip_fields == expected_skip_fields

        # Verify database operations
        mock_session.commit.assert_called_once()

    @pytest.mark.asyncio
    async def test_learn_from_posts_with_learning_limit(self, mock_session, mock_style_analyzer):
        """Test learn_from_posts respects the learning_text_limit."""
        # Setup existing profile
        existing_profile = VoiceProfile(
            id="existing_id",
            advocate_id="test_advocate",
            board_id="test_board",
            voice_profile={
                "hard_constraints": {},
                "soft_constraints": {}
            }
        )

        # Setup mocks - return many samples and published posts
        call_count = 0
        def mock_execute_side_effect(*args, **kwargs):
            nonlocal call_count
            exec_result = MagicMock()
            call_count += 1
            
            if call_count == 1:  # First call - VoiceProfile query
                exec_result.scalar_one_or_none.return_value = existing_profile
            elif call_count == 2:  # Second call - Sample query
                exec_result.scalars.return_value.all.return_value = ["Sample 1", "Sample 2", "Sample 3", "Sample 4", "Sample 5"]
            else:  # Third call - PublishedPost query
                exec_result.scalars.return_value.all.return_value = []  # No DB posts
            return exec_result
        
        mock_session.execute = AsyncMock(side_effect=mock_execute_side_effect)

        # Create test request with many published posts
        request = LearnRequest(
            advocate_id="test_advocate",
            board_id="test_board",
            published_posts=[
                PublishedPostIn(id="post1", text="Published post 1"),
                PublishedPostIn(id="post2", text="Published post 2"),
                PublishedPostIn(id="post3", text="Published post 3"),
                PublishedPostIn(id="post4", text="Published post 4"),
                PublishedPostIn(id="post5", text="Published post 5")
            ]
        )

        with patch('src.voice_profile_manager.StyleAnalyzer', return_value=mock_style_analyzer) as mock_style_analyzer_class, \
             patch('src.voice_profile_manager.describe_profile', return_value={"description": "learned profile"}):
            
            from src.voice_profile_manager import VoiceProfileManager
            voice_manager = VoiceProfileManager(learning_text_limit=3)  # Small limit
            
            # This is the actual integration test - calling the real method
            result = await voice_manager.learn_from_posts(request, mock_session)

        # Verify the result
        assert isinstance(result, VoiceProfileOut)
        assert result.id == "existing_id"

        # Verify StyleAnalyzer was called with correct parameters
        assert mock_style_analyzer_class.call_count == 1  # Only once for actual analysis
        
        # Get the call arguments
        actual_call_args = mock_style_analyzer_class.call_args[0][0]  # First positional argument
        
        # Verify samples are used (the method doesn't limit samples, only total texts)
        assert "samples" in actual_call_args
        assert len(actual_call_args["samples"]) == 5  # All 5 samples are used
        assert actual_call_args["samples"][0] == "Sample 1"
        assert actual_call_args["samples"][1] == "Sample 2"
        assert actual_call_args["samples"][2] == "Sample 3"
        assert actual_call_args["samples"][3] == "Sample 4"
        assert actual_call_args["samples"][4] == "Sample 5"

    @pytest.mark.asyncio
    async def test_learn_from_posts_with_db_published_posts(self, mock_session, mock_style_analyzer):
        """Test learn_from_posts uses DB published posts when samples + request posts < limit."""
        # Setup existing profile
        existing_profile = VoiceProfile(
            id="existing_id",
            advocate_id="test_advocate",
            board_id="test_board",
            voice_profile={
                "hard_constraints": {},
                "soft_constraints": {}
            }
        )

        # Setup mocks - return few samples, but many DB published posts
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = existing_profile
        
        # First call returns samples, second call returns DB published posts
        call_count = 0
        def mock_execute_side_effect(*args, **kwargs):
            nonlocal call_count
            exec_result = MagicMock()
            call_count += 1
            
            if call_count == 1:  # First call - VoiceProfile query
                exec_result.scalar_one_or_none.return_value = existing_profile
            elif call_count == 2:  # Second call - Sample query
                exec_result.scalars.return_value.all.return_value = ["Sample 1"]
            else:  # Third call - PublishedPost query
                exec_result.scalars.return_value.all.return_value = ["DB Post 1", "DB Post 2", "DB Post 3"]
            return exec_result
        
        mock_session.execute = AsyncMock(side_effect=mock_execute_side_effect)

        # Create test request with one published post
        request = LearnRequest(
            advocate_id="test_advocate",
            board_id="test_board",
            published_posts=[
                PublishedPostIn(id="post1", text="Request post 1")
            ]
        )

        with patch('src.voice_profile_manager.StyleAnalyzer', return_value=mock_style_analyzer) as mock_style_analyzer_class, \
             patch('src.voice_profile_manager.describe_profile', return_value={"description": "learned profile"}):
            
            from src.voice_profile_manager import VoiceProfileManager
            voice_manager = VoiceProfileManager(learning_text_limit=5)
            
            # This is the actual integration test - calling the real method
            result = await voice_manager.learn_from_posts(request, mock_session)

        # Verify the result
        assert isinstance(result, VoiceProfileOut)
        assert result.id == "existing_id"

        # Verify StyleAnalyzer was called with correct parameters
        assert mock_style_analyzer_class.call_count == 1  # Only once for actual analysis
        
        # Get the call arguments
        actual_call_args = mock_style_analyzer_class.call_args[0][0]  # First positional argument
        
        # Verify samples include: 1 sample + 1 request post + 3 DB posts = 5 total
        assert "samples" in actual_call_args
        assert len(actual_call_args["samples"]) == 5
        assert actual_call_args["samples"][0] == "Sample 1"
        assert actual_call_args["samples"][1] == "Request post 1"
        assert actual_call_args["samples"][2] == "DB Post 1"
        assert actual_call_args["samples"][3] == "DB Post 2"
        assert actual_call_args["samples"][4] == "DB Post 3"

    @pytest.mark.asyncio
    async def test_learn_from_posts_no_content_error(self, mock_session, mock_style_analyzer):
        """Test learn_from_posts raises error when no content is available."""
        # Setup existing profile
        existing_profile = VoiceProfile(
            id="existing_id",
            advocate_id="test_advocate",
            board_id="test_board",
            voice_profile={
                "hard_constraints": {},
                "soft_constraints": {}
            }
        )

        # Setup mocks - return no samples and no DB posts
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = existing_profile
        mock_result.scalars.return_value.all.return_value = []  # No samples
        mock_session.execute = AsyncMock(return_value=mock_result)

        # Create test request with no published posts
        request = LearnRequest(
            advocate_id="test_advocate",
            board_id="test_board",
            published_posts=[]
        )

        with patch('src.voice_profile_manager.StyleAnalyzer', return_value=mock_style_analyzer):
            from src.voice_profile_manager import VoiceProfileManager
            voice_manager = VoiceProfileManager(learning_text_limit=5)
            
            # This should raise an HTTPException
            with pytest.raises(HTTPException) as exc_info:
                await voice_manager.learn_from_posts(request, mock_session)
            
            assert exc_info.value.status_code == 400
            assert "No content available to learn from" in exc_info.value.detail

    @pytest.mark.asyncio
    async def test_learn_from_posts_profile_not_found(self, mock_session, mock_style_analyzer):
        """Test learn_from_posts raises error when voice profile doesn't exist."""
        # Setup mocks - return no existing profile
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None  # No existing profile
        mock_session.execute = AsyncMock(return_value=mock_result)

        # Create test request
        request = LearnRequest(
            advocate_id="test_advocate",
            board_id="test_board",
            published_posts=[
                PublishedPostIn(id="post1", text="Some post")
            ]
        )

        with patch('src.voice_profile_manager.StyleAnalyzer', return_value=mock_style_analyzer):
            from src.voice_profile_manager import VoiceProfileManager
            voice_manager = VoiceProfileManager(learning_text_limit=5)
            
            # This should raise an HTTPException
            with pytest.raises(HTTPException) as exc_info:
                await voice_manager.learn_from_posts(request, mock_session)
            
            assert exc_info.value.status_code == 404
            assert "Voice profile not found" in exc_info.value.detail

    @pytest.mark.asyncio
    async def test_learn_from_posts_with_trace_id_metadata(self, mock_session, mock_style_analyzer):
        """Test learn_from_posts accepts optional trace_id metadata for published posts."""
        # Setup existing profile
        existing_profile = VoiceProfile(
            id="existing_id",
            advocate_id="test_advocate",
            board_id="test_board",
            voice_profile={
                "hard_constraints": {},
                "soft_constraints": {}
            }
        )

        # Setup mocks
        call_count = 0
        def mock_execute_side_effect(*args, **kwargs):
            nonlocal call_count
            exec_result = MagicMock()
            call_count += 1
            
            if call_count == 1:  # First call - VoiceProfile query
                exec_result.scalar_one_or_none.return_value = existing_profile
            elif call_count == 2:  # Second call - Sample query
                exec_result.scalars.return_value.all.return_value = ["Sample text"]
            else:  # Third call - PublishedPost query
                exec_result.scalars.return_value.all.return_value = []  # No DB posts
            return exec_result
        
        mock_session.execute = AsyncMock(side_effect=mock_execute_side_effect)

        # Create test request with optional trace ID metadata
        request = LearnRequest(
            advocate_id="test_advocate",
            board_id="test_board",
            published_posts=[
                PublishedPostIn(
                    id="post1", 
                    text="Post with trace metadata",
                    trace_id="trace_123"
                )
            ]
        )
        with patch('src.voice_profile_manager.StyleAnalyzer', return_value=mock_style_analyzer), \
             patch('src.voice_profile_manager.describe_profile', return_value={"description": "learned profile"}):
            from src.voice_profile_manager import VoiceProfileManager
            voice_manager = VoiceProfileManager(learning_text_limit=5)
            result = await voice_manager.learn_from_posts(request, mock_session)

        # Verify the result
        assert isinstance(result, VoiceProfileOut)
        assert result.id == "existing_id"

        # Verify database operations
        mock_session.commit.assert_called_once()

    @pytest.mark.asyncio
    async def test_learn_from_posts_analyzer_error_propagation(self, mock_session, mock_style_analyzer):
        """Test that analyzer errors are properly propagated through learn_from_posts."""
        # Setup existing profile
        existing_profile = VoiceProfile(
            id="existing_id",
            advocate_id="test_advocate",
            board_id="test_board",
            voice_profile={
                "hard_constraints": {},
                "soft_constraints": {}
            }
        )

        # Setup mocks
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = existing_profile
        mock_result.scalars.return_value.all.return_value = ["Sample text"]
        mock_session.execute = AsyncMock(return_value=mock_result)

        # Create test request
        request = LearnRequest(
            advocate_id="test_advocate",
            board_id="test_board",
            published_posts=[
                PublishedPostIn(id="post1", text="Some post")
            ]
        )

        # Create analyzer that raises ValueError
        mock_analyzer = MagicMock()
        mock_analyzer.run = AsyncMock(side_effect=ValueError("Analyzer processing failed"))

        with patch('src.voice_profile_manager.StyleAnalyzer', return_value=mock_analyzer):
            from src.voice_profile_manager import VoiceProfileManager
            voice_manager = VoiceProfileManager(learning_text_limit=5)
            
            # This should propagate the analyzer error as HTTPException
            with pytest.raises(HTTPException) as exc_info:
                await voice_manager.learn_from_posts(request, mock_session)

            assert "Analyzer processing failed" in exc_info.value.detail

    @pytest.mark.asyncio
    async def test_delete_voice_profile_success(self, mock_session):
        """Test successful deletion of voice profile and all associated data."""
        # Setup existing profile
        existing_profile = VoiceProfile(
            id="existing_id",
            advocate_id="test_advocate",
            board_id="test_board",
            voice_profile={
                "hard_constraints": {},
                "soft_constraints": {}
            }
        )

        # Setup mocks - return existing profile for first query
        call_count = 0
        def mock_execute_side_effect(*args, **kwargs):
            nonlocal call_count
            exec_result = MagicMock()
            call_count += 1
            
            if call_count == 1:  # First call - VoiceProfile query
                exec_result.scalar_one_or_none.return_value = existing_profile
            elif call_count == 2:  # Second call - RestyledPost delete
                exec_result.rowcount = 5  # 5 restyled posts deleted
            elif call_count == 3:  # Third call - PublishedPost delete
                exec_result.rowcount = 3  # 3 published posts deleted
            else:  # Fourth call - Sample delete
                exec_result.rowcount = 2  # 2 samples deleted
            return exec_result
        
        mock_session.execute = AsyncMock(side_effect=mock_execute_side_effect)
        mock_session.delete = AsyncMock()
        mock_session.commit = AsyncMock()

        from src.voice_profile_manager import VoiceProfileManager
        voice_manager = VoiceProfileManager(learning_text_limit=10)
        
        # This is the actual integration test - calling the real method
        result = await voice_manager.delete_voice_profile("test_advocate", "test_board", mock_session)

        # Verify the result
        assert isinstance(result, dict)
        assert result["status"] == "success"
        assert result["advocate_id"] == "test_advocate"
        assert result["board_id"] == "test_board"
        assert result["message"] == "Voice profile and all associated data deleted successfully"
        assert result["deleted_counts"]["restyled_posts"] == 5
        assert result["deleted_counts"]["published_posts"] == 3
        assert result["deleted_counts"]["samples"] == 2

        # Verify database operations were called in correct order
        assert mock_session.execute.call_count == 4  # 1 select + 3 deletes
        mock_session.delete.assert_called_once_with(existing_profile)
        mock_session.commit.assert_called_once()

    @pytest.mark.asyncio
    async def test_delete_voice_profile_not_found(self, mock_session):
        """Test delete_voice_profile raises error when voice profile doesn't exist."""
        # Setup mocks - return no existing profile
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None  # No existing profile
        mock_session.execute = AsyncMock(return_value=mock_result)

        from src.voice_profile_manager import VoiceProfileManager
        voice_manager = VoiceProfileManager(learning_text_limit=10)
        
        # This should raise an HTTPException
        with pytest.raises(HTTPException) as exc_info:
            await voice_manager.delete_voice_profile("test_advocate", "test_board", mock_session)
        
        assert exc_info.value.status_code == 404
        assert "Voice profile not found" in exc_info.value.detail

        # Verify no delete operations were called
        mock_session.delete.assert_not_called()
        mock_session.commit.assert_not_called()

    @pytest.mark.asyncio
    async def test_delete_voice_profile_no_associated_data(self, mock_session):
        """Test deletion when there are no associated records."""
        # Setup existing profile
        existing_profile = VoiceProfile(
            id="existing_id",
            advocate_id="test_advocate",
            board_id="test_board",
            voice_profile={
                "hard_constraints": {},
                "soft_constraints": {}
            }
        )

        # Setup mocks - return existing profile, but no associated data
        call_count = 0
        def mock_execute_side_effect(*args, **kwargs):
            nonlocal call_count
            exec_result = MagicMock()
            call_count += 1
            
            if call_count == 1:  # First call - VoiceProfile query
                exec_result.scalar_one_or_none.return_value = existing_profile
            elif call_count == 2:  # Second call - RestyledPost delete
                exec_result.rowcount = 0  # No restyled posts
            elif call_count == 3:  # Third call - PublishedPost delete
                exec_result.rowcount = 0  # No published posts
            else:  # Fourth call - Sample delete
                exec_result.rowcount = 0  # No samples
            return exec_result
        
        mock_session.execute = AsyncMock(side_effect=mock_execute_side_effect)
        mock_session.delete = AsyncMock()
        mock_session.commit = AsyncMock()

        from src.voice_profile_manager import VoiceProfileManager
        voice_manager = VoiceProfileManager(learning_text_limit=10)
        
        # This is the actual integration test - calling the real method
        result = await voice_manager.delete_voice_profile("test_advocate", "test_board", mock_session)

        # Verify the result
        assert isinstance(result, dict)
        assert result["status"] == "success"
        assert result["deleted_counts"]["restyled_posts"] == 0
        assert result["deleted_counts"]["published_posts"] == 0
        assert result["deleted_counts"]["samples"] == 0

        # Verify database operations were called
        assert mock_session.execute.call_count == 4  # 1 select + 3 deletes
        mock_session.delete.assert_called_once_with(existing_profile)
        mock_session.commit.assert_called_once()

    @pytest.mark.asyncio
    async def test_delete_voice_profile_deletion_order(self, mock_session):
        """Test that deletion happens in the correct order (dependent records first, then voice profile)."""
        # Setup existing profile
        existing_profile = VoiceProfile(
            id="existing_id",
            advocate_id="test_advocate",
            board_id="test_board",
            voice_profile={
                "hard_constraints": {},
                "soft_constraints": {}
            }
        )

        # Track the order of delete operations
        delete_order = []

        # Setup mocks
        call_count = 0
        def mock_execute_side_effect(*args, **kwargs):
            nonlocal call_count
            exec_result = MagicMock()
            call_count += 1
            
            if call_count == 1:  # First call - VoiceProfile query
                exec_result.scalar_one_or_none.return_value = existing_profile
            elif call_count == 2:  # Second call - RestyledPost delete
                delete_order.append("restyled_posts")
                exec_result.rowcount = 1
            elif call_count == 3:  # Third call - PublishedPost delete
                delete_order.append("published_posts")
                exec_result.rowcount = 1
            else:  # Fourth call - Sample delete
                delete_order.append("samples")
                exec_result.rowcount = 1
            return exec_result
        
        def mock_delete_side_effect(obj):
            delete_order.append("voice_profile")
        
        mock_session.execute = AsyncMock(side_effect=mock_execute_side_effect)
        mock_session.delete = AsyncMock(side_effect=mock_delete_side_effect)
        mock_session.commit = AsyncMock()

        from src.voice_profile_manager import VoiceProfileManager
        voice_manager = VoiceProfileManager(learning_text_limit=10)
        
        # This is the actual integration test - calling the real method
        result = await voice_manager.delete_voice_profile("test_advocate", "test_board", mock_session)

        # Verify deletion order: dependent records first, then voice profile
        assert delete_order == ["restyled_posts", "published_posts", "samples", "voice_profile"]
        assert result["status"] == "success"
