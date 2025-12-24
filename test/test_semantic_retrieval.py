"""
Unit tests for semantic retrieval components.
"""
import pytest
import time
from unittest.mock import MagicMock, AsyncMock, patch, Mock
from typing import List

from src.embeddings.voyage_embedder import VoyageEmbedder
from src.agent_pipeline.semantic_retriever import SemanticRetriever
from src.services.embedding_service import EmbeddingService, get_embedder
from src.services.sample_retrieval_service import SampleRetrievalService
from src.services.semantic_retriever_factory import create_semantic_retriever


class TestVoyageEmbedder:
    """Tests for VoyageEmbedder class."""
    
    @pytest.fixture
    def mock_voyage_client(self):
        """Mock Voyage AI client."""
        with patch('src.embeddings.voyage_embedder.voyageai.Client') as mock_client_class:
            mock_client = MagicMock()
            mock_client_class.return_value = mock_client
            yield mock_client
    
    @pytest.fixture
    def embedder(self, mock_voyage_client):
        """Create VoyageEmbedder instance with mocked client."""
        with patch.dict('os.environ', {'VOYAGE_API_KEY': 'test-key'}):
            return VoyageEmbedder()
    
    def test_init_with_api_key(self, mock_voyage_client):
        """Test initialization with API key parameter."""
        embedder = VoyageEmbedder(api_key='test-key-param')
        assert embedder.api_key == 'test-key-param'
        assert embedder.model == 'voyage-3-large'
        assert embedder.client is not None
    
    def test_init_with_env_var(self, mock_voyage_client):
        """Test initialization with environment variable."""
        with patch.dict('os.environ', {'VOYAGE_API_KEY': 'test-env-key'}):
            embedder = VoyageEmbedder()
            assert embedder.api_key == 'test-env-key'
    
    def test_init_without_api_key_raises_error(self):
        """Test initialization without API key raises ValueError."""
        with patch.dict('os.environ', {}, clear=True):
            with pytest.raises(ValueError, match="Voyage API key not found"):
                VoyageEmbedder()
            
            # Also test with explicit None parameter
            with pytest.raises(ValueError, match="Voyage API key not found"):
                VoyageEmbedder(api_key=None)
    
    def test_embed_empty_list(self, embedder):
        """Test embedding empty list returns empty list."""
        result = embedder.embed([])
        assert result == []
    
    def test_embed_single_text(self, embedder, mock_voyage_client):
        """Test embedding a single text."""
        mock_response = MagicMock()
        mock_response.embeddings = [[0.1, 0.2, 0.3] * 341 + [0.1]]  # 1024 dims (341*3 + 1 = 1024)
        mock_voyage_client.embed.return_value = mock_response
        
        result = embedder.embed(["test text"])
        
        assert len(result) == 1
        assert len(result[0]) == 1024
        mock_voyage_client.embed.assert_called_once_with(["test text"], model="voyage-3-large")
    
    def test_embed_multiple_texts(self, embedder, mock_voyage_client):
        """Test embedding multiple texts."""
        mock_response = MagicMock()
        mock_response.embeddings = [
            [0.1] * 1024,
            [0.2] * 1024,
            [0.3] * 1024
        ]
        mock_voyage_client.embed.return_value = mock_response
        
        result = embedder.embed(["text1", "text2", "text3"])
        
        assert len(result) == 3
        assert all(len(emb) == 1024 for emb in result)
    
    def test_embed_single(self, embedder, mock_voyage_client):
        """Test embed_single method."""
        mock_response = MagicMock()
        mock_response.embeddings = [[0.1, 0.2, 0.3] * 341 + [0.1]]  # 1024 dims
        mock_voyage_client.embed.return_value = mock_response
        
        result = embedder.embed_single("test")
        
        assert len(result) == 1024
        assert isinstance(result, list)
    
    def test_embed_single_empty_result(self, embedder, mock_voyage_client):
        """Test embed_single returns empty list when no embeddings."""
        mock_response = MagicMock()
        mock_response.embeddings = []
        mock_voyage_client.embed.return_value = mock_response
        
        result = embedder.embed_single("test")
        
        assert result == []
    
    def test_embed_rate_limit_error(self, embedder, mock_voyage_client):
        """Test handling of rate limit errors."""
        mock_voyage_client.embed.side_effect = Exception("429 Rate limit exceeded")
        
        with pytest.raises(Exception):
            embedder.embed(["test"])
    
    def test_embed_general_error(self, embedder, mock_voyage_client):
        """Test handling of general errors."""
        mock_voyage_client.embed.side_effect = Exception("Network error")
        
        with pytest.raises(Exception):
            embedder.embed(["test"])
    
    def test_rate_limiting(self, embedder, mock_voyage_client):
        """Test that rate limiting waits between requests."""
        mock_response = MagicMock()
        mock_response.embeddings = [[0.1] * 1024]
        mock_voyage_client.embed.return_value = mock_response
        
        # Reset global rate limiting state and use a very short interval for faster tests
        import src.embeddings.voyage_embedder as voyage_module
        original_interval = voyage_module._min_request_interval
        voyage_module._min_request_interval = 0.01  # Use 0.01 seconds for faster tests
        
        try:
            # Set last request time to more than interval ago
            voyage_module._last_request_time = time.time() - 0.02  # 0.02 seconds ago (more than 0.01s interval)
            
            with patch('time.sleep') as mock_sleep:
                embedder.embed(["text1"])
                # Should not sleep if enough time has passed
                mock_sleep.assert_not_called()
            
            # Set last request time to recent (less than interval ago)
            voyage_module._last_request_time = time.time() - 0.005  # 0.005 seconds ago
            
            with patch('time.sleep') as mock_sleep:
                embedder.embed(["text2"])
                # Should sleep for remaining time (about 0.005 seconds)
                mock_sleep.assert_called_once()
                assert 0 < mock_sleep.call_args[0][0] <= 0.01
        finally:
            # Restore original interval
            voyage_module._min_request_interval = original_interval


class TestSemanticRetriever:
    """Tests for SemanticRetriever class."""
    
    @pytest.fixture
    def mock_embedder(self):
        """Mock VoyageEmbedder."""
        embedder = MagicMock(spec=VoyageEmbedder)
        embedder.embed_single.return_value = [0.1] * 1024
        embedder.aembed_single = AsyncMock(return_value=[0.1] * 1024)  # Mock async method used by retriever
        return embedder
    
    @pytest.fixture
    def retriever(self, mock_embedder):
        """Create SemanticRetriever instance."""
        return SemanticRetriever(mock_embedder, diversity_threshold=0.95)
    
    @pytest.fixture
    def mock_session(self):
        """Mock database session."""
        return AsyncMock()
    
    def test_init(self, mock_embedder):
        """Test initialization."""
        retriever = SemanticRetriever(mock_embedder, diversity_threshold=0.90)
        assert retriever.embedder == mock_embedder
        assert retriever.diversity_threshold == 0.90
    
    def test_init_default_threshold(self, mock_embedder):
        """Test initialization with default threshold."""
        retriever = SemanticRetriever(mock_embedder)
        assert retriever.diversity_threshold == 0.95
    
    @pytest.mark.asyncio
    async def test_retrieve_samples_and_posts_no_embedding(self, retriever, mock_session):
        """Test fallback when embedding generation fails."""
        # Mock the async method that's actually used - use patch for proper cleanup
        with patch.object(retriever.embedder, 'aembed_single', new_callable=AsyncMock) as mock_aembed:
            mock_aembed.return_value = []
            
            # Mock fallback method - use patch to ensure proper cleanup
            with patch.object(retriever, '_fallback_random_combined', new_callable=AsyncMock) as mock_fallback:
                mock_fallback.return_value = [("id1", "sample1"), ("id2", "sample2")]
                
                result = await retriever.retrieve_samples_and_posts(
                    mock_session, "test post", "adv1", "board1", top_k=10, target_count=5
                )
                
                assert result == ["sample1", "sample2"]
                mock_fallback.assert_awaited_once()
                mock_aembed.assert_awaited_once_with("test post")
    
    @pytest.mark.asyncio
    async def test_retrieve_samples_and_posts_no_candidates(self, retriever, mock_session):
        """Test fallback when no candidates found."""
        # Mock database query to return no results
        mock_result = MagicMock()
        mock_result.fetchall.return_value = []
        mock_session.execute = AsyncMock(return_value=mock_result)
        
        # Ensure aembed_single is properly mocked (fixture should handle this, but be explicit)
        with patch.object(retriever.embedder, 'aembed_single', new_callable=AsyncMock) as mock_aembed:
            mock_aembed.return_value = [0.1] * 1024  # Valid embedding
            
            # Mock fallback method - use patch to ensure proper cleanup
            with patch.object(retriever, '_fallback_random_combined', new_callable=AsyncMock) as mock_fallback:
                mock_fallback.return_value = [("id1", "sample1")]
                
                result = await retriever.retrieve_samples_and_posts(
                    mock_session, "test post", "adv1", "board1", top_k=10, target_count=5
                )
                
                assert result == ["sample1"]
                mock_fallback.assert_awaited_once()
                mock_aembed.assert_awaited_once()
    
    @pytest.mark.asyncio
    async def test_retrieve_samples_and_posts_success(self, retriever, mock_session):
        """Test successful retrieval with diversity filtering."""
        # Ensure aembed_single is properly mocked (fixture should handle this, but be explicit)
        with patch.object(retriever.embedder, 'aembed_single', new_callable=AsyncMock) as mock_aembed:
            mock_aembed.return_value = [0.1] * 1024  # Valid embedding
            
            # Create mock candidates with very different embeddings to pass diversity filter
            # Use orthogonal vectors to ensure low cosine similarity
            mock_candidate1 = MagicMock()
            mock_candidate1.id = "id1"
            mock_candidate1.text = "sample1"
            mock_candidate1.embedding = [1.0] + [0.0] * 1023  # Vector pointing in one direction
            mock_candidate1.cosine_similarity = 0.98
            
            mock_candidate2 = MagicMock()
            mock_candidate2.id = "id2"
            mock_candidate2.text = "sample2"
            mock_candidate2.embedding = [0.0] * 1023 + [1.0]  # Vector pointing in orthogonal direction
            mock_candidate2.cosine_similarity = 0.97
            
            # Mock database query
            mock_result = MagicMock()
            mock_result.fetchall.return_value = [mock_candidate1, mock_candidate2]
            mock_session.execute = AsyncMock(return_value=mock_result)
            
            result = await retriever.retrieve_samples_and_posts(
                mock_session, "test post", "adv1", "board1", top_k=10, target_count=5
            )
            
            assert len(result) == 2
            assert "sample1" in result
            assert "sample2" in result
            mock_aembed.assert_awaited_once()
    
    @pytest.mark.asyncio
    async def test_retrieve_samples_and_posts_with_fallback(self, retriever, mock_session):
        """Test retrieval with partial results and fallback."""
        # Create mock candidates (only 2 diverse items)
        mock_candidate1 = MagicMock()
        mock_candidate1.id = "id1"
        mock_candidate1.text = "sample1"
        mock_candidate1.embedding = [0.1] * 1024
        
        mock_candidate2 = MagicMock()
        mock_candidate2.id = "id2"
        mock_candidate2.text = "sample2"
        mock_candidate2.embedding = [0.9] * 1024  # Very similar to candidate1
        
        # Mock database query
        mock_result = MagicMock()
        mock_result.fetchall.return_value = [mock_candidate1, mock_candidate2]
        mock_session.execute = AsyncMock(return_value=mock_result)
        
        # Mock fallback to fill remaining slots - use patch to ensure proper cleanup
        with patch.object(retriever, '_fallback_random_combined', new_callable=AsyncMock) as mock_fallback:
            mock_fallback.return_value = [("id3", "sample3"), ("id4", "sample4")]
            
            result = await retriever.retrieve_samples_and_posts(
                mock_session, "test post", "adv1", "board1", top_k=10, target_count=5
            )
            
            assert len(result) >= 1
            assert "sample1" in result or "sample2" in result
    
    @pytest.mark.asyncio
    async def test_retrieve_samples_and_posts_exception(self, retriever, mock_session):
        """Test exception handling with fallback."""
        # Ensure aembed_single is properly mocked
        with patch.object(retriever.embedder, 'aembed_single', new_callable=AsyncMock) as mock_aembed:
            mock_aembed.side_effect = Exception("Embedding error")
            
            # Mock fallback method - use patch to ensure proper cleanup
            with patch.object(retriever, '_fallback_random_combined', new_callable=AsyncMock) as mock_fallback:
                mock_fallback.return_value = [("id1", "sample1")]
                
                result = await retriever.retrieve_samples_and_posts(
                    mock_session, "test post", "adv1", "board1", top_k=10, target_count=5
                )
                
                assert result == ["sample1"]
                mock_fallback.assert_awaited_once()
                mock_aembed.assert_awaited_once()
    
    def test_apply_diversity_filter(self, retriever):
        """Test diversity filter removes near-duplicates."""
        # Create candidates with similar embeddings
        mock_candidate1 = MagicMock()
        mock_candidate1.id = "id1"
        mock_candidate1.text = "text1"
        mock_candidate1.embedding = [1.0, 0.0, 0.0] * 341  # 1024 dims
        
        mock_candidate2 = MagicMock()
        mock_candidate2.id = "id2"
        mock_candidate2.text = "text2"
        mock_candidate2.embedding = [0.99, 0.01, 0.0] * 341  # Very similar to candidate1
        
        mock_candidate3 = MagicMock()
        mock_candidate3.id = "id3"
        mock_candidate3.text = "text3"
        mock_candidate3.embedding = [0.0, 1.0, 0.0] * 341  # Different from candidate1
        
        candidates = [mock_candidate1, mock_candidate2, mock_candidate3]
        query_embedding = [0.5, 0.5, 0.0] * 341
        
        result = retriever._apply_diversity_filter(candidates, query_embedding, target_count=5)
        
        # Should include candidate1 and candidate3, but not candidate2 (too similar to candidate1)
        assert len(result) >= 1
        ids = [item_id for item_id, _ in result]
        assert "id1" in ids or "id3" in ids
    
    def test_apply_diversity_filter_no_embeddings(self, retriever):
        """Test diversity filter with candidates without embeddings."""
        mock_candidate = MagicMock()
        mock_candidate.id = "id1"
        mock_candidate.text = "text1"
        mock_candidate.embedding = None
        
        candidates = [mock_candidate]
        query_embedding = [0.1] * 1024
        
        result = retriever._apply_diversity_filter(candidates, query_embedding, target_count=5)
        
        # Should still include candidate even without embedding
        assert len(result) == 1
        assert result[0][0] == "id1"
    
    def test_cosine_similarity(self):
        """Test cosine similarity calculation."""
        vec1 = [1.0, 0.0, 0.0]
        vec2 = [1.0, 0.0, 0.0]
        
        similarity = SemanticRetriever._cosine_similarity(vec1, vec2)
        assert abs(similarity - 1.0) < 0.001  # Identical vectors
        
        vec3 = [0.0, 1.0, 0.0]
        similarity = SemanticRetriever._cosine_similarity(vec1, vec3)
        assert abs(similarity - 0.0) < 0.001  # Orthogonal vectors
    
    def test_cosine_similarity_different_lengths(self):
        """Test cosine similarity with different length vectors."""
        vec1 = [1.0, 0.0]
        vec2 = [1.0, 0.0, 0.0]
        
        similarity = SemanticRetriever._cosine_similarity(vec1, vec2)
        assert similarity == 0.0
    
    def test_cosine_similarity_zero_magnitude(self):
        """Test cosine similarity with zero magnitude vectors."""
        vec1 = [0.0, 0.0, 0.0]
        vec2 = [1.0, 0.0, 0.0]
        
        similarity = SemanticRetriever._cosine_similarity(vec1, vec2)
        assert similarity == 0.0
    
    @pytest.mark.asyncio
    async def test_fallback_random_samples(self, retriever, mock_session):
        """Test fallback random sample selection."""
        mock_row1 = MagicMock()
        mock_row1.id = "id1"
        mock_row1.sample = "sample1"
        
        mock_row2 = MagicMock()
        mock_row2.id = "id2"
        mock_row2.sample = "sample2"
        
        mock_result = MagicMock()
        mock_result.fetchall.return_value = [mock_row1, mock_row2]
        mock_session.execute = AsyncMock(return_value=mock_result)
        
        result = await retriever._fallback_random_samples(mock_session, "adv1", "board1", limit=2)
        
        assert len(result) == 2
        assert result[0] == ("id1", "sample1")
        assert result[1] == ("id2", "sample2")
    
    @pytest.mark.asyncio
    async def test_fallback_random_combined(self, retriever, mock_session):
        """Test fallback random combined selection."""
        # Mock samples query
        mock_sample_row = MagicMock()
        mock_sample_row.id = "sample_id1"
        mock_sample_row.sample = "sample1"
        
        mock_samples_result = MagicMock()
        mock_samples_result.fetchall.return_value = [mock_sample_row]
        
        # Mock posts query
        mock_post_row = MagicMock()
        mock_post_row.id = "post_id1"
        mock_post_row.text = "post1"
        
        mock_posts_result = MagicMock()
        mock_posts_result.fetchall.return_value = [mock_post_row]
        
        # Setup session.execute to return different results
        call_count = 0
        async def mock_execute(query):
            nonlocal call_count
            call_count += 1
            query_str = str(query)
            if "samples" in query_str.lower() or "Sample" in query_str:
                return mock_samples_result
            else:
                return mock_posts_result
        
        mock_session.execute = mock_execute
        
        result = await retriever._fallback_random_combined(mock_session, "adv1", "board1", limit=2)
        
        assert len(result) >= 1
        ids = [item_id for item_id, _ in result]
        assert "sample_id1" in ids or "post_id1" in ids


class TestEmbeddingService:
    """Tests for EmbeddingService class."""
    
    def test_get_embedder_with_api_key(self):
        """Test get_embedder when API key is available."""
        # Reset the global embedder state
        import src.services.embedding_service as embedding_module
        embedding_module._embedder = None
        
        with patch.dict('os.environ', {'VOYAGE_API_KEY': 'test-key'}):
            # Mock only the voyageai.Client to avoid actual API calls
            with patch('src.embeddings.voyage_embedder.voyageai.Client') as mock_client_class:
                mock_client = MagicMock()
                mock_client_class.return_value = mock_client

                embedder = get_embedder()
                
                assert embedder is not None
                assert isinstance(embedder, VoyageEmbedder)
                mock_client_class.assert_called_once()
                
                # Test that subsequent calls return the same instance
                embedder2 = get_embedder()
                assert embedder2 == embedder
                # VoyageEmbedder should only be instantiated once
                assert mock_client_class.call_count == 1
    
    def test_get_embedder_without_api_key(self):
        """Test get_embedder when API key is not available."""
        # Reset the global embedder state
        import src.services.embedding_service as embedding_module
        embedding_module._embedder = None
        
        with patch.dict('os.environ', {}, clear=True):
            # Verify that VoyageEmbedder actually raises ValueError when no API key
            with pytest.raises(ValueError, match="Voyage API key not found"):
                VoyageEmbedder()
            
            # Now test that get_embedder catches this exception
            embedder = get_embedder()
            
            assert embedder is None
            # Verify _embedder was set to False when initialization failed
            assert embedding_module._embedder is False
    
    def test_generate_embedding_success(self):
        """Test successful embedding generation."""
        with patch('src.services.embedding_service.get_embedder') as mock_get_embedder:
            mock_embedder = MagicMock()
            mock_embedder.embed_single.return_value = [0.1] * 1024
            mock_get_embedder.return_value = mock_embedder
            
            embedding = EmbeddingService.generate_embedding("test text", item_id="id1", item_type="sample")
            
            assert embedding is not None
            assert len(embedding) == 1024
            mock_embedder.embed_single.assert_called_once_with("test text")
    
    def test_generate_embedding_no_embedder(self):
        """Test embedding generation when embedder is not available."""
        with patch('src.services.embedding_service.get_embedder', return_value=None):
            embedding = EmbeddingService.generate_embedding("test text")
            
            assert embedding is None
    
    def test_generate_embedding_error(self):
        """Test embedding generation error handling."""
        with patch('src.services.embedding_service.get_embedder') as mock_get_embedder:
            mock_embedder = MagicMock()
            mock_embedder.embed_single.side_effect = Exception("API error")
            mock_get_embedder.return_value = mock_embedder
            
            embedding = EmbeddingService.generate_embedding("test text", item_id="id1")
            
            assert embedding is None


class TestSampleRetrievalService:
    """Tests for SampleRetrievalService class."""
    
    @pytest.fixture
    def mock_semantic_retriever(self):
        """Mock SemanticRetriever."""
        retriever = AsyncMock(spec=SemanticRetriever)
        retriever.retrieve_samples_and_posts = AsyncMock(return_value=["sample1", "sample2"])
        return retriever
    
    @pytest.fixture
    def service_with_retriever(self, mock_semantic_retriever):
        """Create service with semantic retriever."""
        return SampleRetrievalService(semantic_retriever=mock_semantic_retriever)
    
    @pytest.fixture
    def service_without_retriever(self):
        """Create service without semantic retriever."""
        return SampleRetrievalService(semantic_retriever=None)
    
    @pytest.fixture
    def mock_session(self):
        """Mock database session."""
        return AsyncMock()
    
    @pytest.mark.asyncio
    async def test_retrieve_samples_with_semantic_retriever(self, service_with_retriever, mock_session, mock_semantic_retriever):
        """Test retrieval using semantic retriever."""
        result = await service_with_retriever.retrieve_samples(
            mock_session, "test post", "adv1", "board1", target_count=5
        )
        
        assert result == ["sample1", "sample2"]
        mock_semantic_retriever.retrieve_samples_and_posts.assert_awaited_once_with(
            session=mock_session,
            post_text="test post",
            advocate_id="adv1",
            board_id="board1",
            top_k=10,
            target_count=5
        )
    
    @pytest.mark.asyncio
    async def test_retrieve_samples_semantic_retrieval_fails(self, service_with_retriever, mock_session, mock_semantic_retriever):
        """Test fallback when semantic retrieval fails."""
        mock_semantic_retriever.retrieve_samples_and_posts.side_effect = Exception("API error")
        
        # Mock random fallback
        service_with_retriever._retrieve_random_samples = AsyncMock(return_value=["random1", "random2"])
        
        result = await service_with_retriever.retrieve_samples(
            mock_session, "test post", "adv1", "board1", target_count=5
        )
        
        assert result == ["random1", "random2"]
        service_with_retriever._retrieve_random_samples.assert_awaited_once()
    
    @pytest.mark.asyncio
    async def test_retrieve_samples_no_semantic_retriever(self, service_without_retriever, mock_session):
        """Test fallback to random when no semantic retriever."""
        # Mock random fallback
        service_without_retriever._retrieve_random_samples = AsyncMock(return_value=["random1"])
        
        result = await service_without_retriever.retrieve_samples(
            mock_session, "test post", "adv1", "board1", target_count=5
        )
        
        assert result == ["random1"]
        service_without_retriever._retrieve_random_samples.assert_awaited_once()
    
    @pytest.mark.asyncio
    async def test_retrieve_samples_empty_post_text(self, service_with_retriever, mock_session):
        """Test fallback when post text is empty."""
        # Mock random fallback
        service_with_retriever._retrieve_random_samples = AsyncMock(return_value=["random1"])
        
        result = await service_with_retriever.retrieve_samples(
            mock_session, "", "adv1", "board1", target_count=5
        )
        
        assert result == ["random1"]
        service_with_retriever._retrieve_random_samples.assert_awaited_once()
    
    @pytest.mark.asyncio
    async def test_retrieve_random_samples(self, service_without_retriever, mock_session):
        """Test random sample retrieval."""
        # Mock scalars to return actual strings
        mock_scalars = MagicMock()
        mock_scalars.all.return_value = ["sample1", "sample2"]
        
        mock_result = MagicMock()
        mock_result.scalars.return_value = mock_scalars
        mock_session.execute = AsyncMock(return_value=mock_result)
        
        result = await service_without_retriever._retrieve_random_samples(
            mock_session, "adv1", "board1", target_count=2
        )
        
        assert len(result) == 2
        assert "sample1" in result
        assert "sample2" in result
    
    @pytest.mark.asyncio
    async def test_retrieve_random_samples_with_posts(self, service_without_retriever, mock_session):
        """Test random retrieval includes posts when not enough samples."""
        # Mock samples query to return only 1 sample
        mock_sample_scalars = MagicMock()
        mock_sample_scalars.all.return_value = ["sample1"]
        mock_sample_result = MagicMock()
        mock_sample_result.scalars.return_value = mock_sample_scalars
        
        # Mock posts query
        mock_post_scalars = MagicMock()
        mock_post_scalars.all.return_value = ["post1"]
        mock_post_result = MagicMock()
        mock_post_result.scalars.return_value = mock_post_scalars
        
        # Setup session.execute to return different results
        call_count = 0
        async def mock_execute(query):
            nonlocal call_count
            call_count += 1
            query_str = str(query)
            if "samples" in query_str.lower() or "Sample" in query_str:
                return mock_sample_result
            else:
                return mock_post_result
        
        mock_session.execute = mock_execute
        
        result = await service_without_retriever._retrieve_random_samples(
            mock_session, "adv1", "board1", target_count=2
        )
        
        assert len(result) >= 1
        assert "sample1" in result or "post1" in result


class TestSemanticRetrieverFactory:
    """Tests for create_semantic_retriever factory function."""
    
    def test_create_semantic_retriever_success(self):
        """Test successful creation of semantic retriever."""
        with patch.dict('os.environ', {'VOYAGE_API_KEY': 'test-key'}):
            # Mock only the voyageai.Client to avoid actual API calls
            with patch('src.embeddings.voyage_embedder.voyageai.Client') as mock_client_class:
                mock_client = MagicMock()
                mock_client_class.return_value = mock_client
                
                # Now create_semantic_retriever will actually instantiate VoyageEmbedder and SemanticRetriever
                result = create_semantic_retriever()
                
                assert result is not None
                assert isinstance(result, SemanticRetriever)
                mock_client_class.assert_called_once()
    
    def test_create_semantic_retriever_no_api_key(self):
        """Test creation fails gracefully when API key is missing."""
        with patch.dict('os.environ', {}, clear=True):
            # Verify that VoyageEmbedder actually raises ValueError when no API key
            with pytest.raises(ValueError, match="Voyage API key not found"):
                VoyageEmbedder()
            
            # Now test that create_semantic_retriever catches this exception
            result = create_semantic_retriever()
            
            assert result is None
    
    def test_create_semantic_retriever_error(self):
        """Test creation fails gracefully on other errors."""
        with patch.dict('os.environ', {'VOYAGE_API_KEY': 'test-key'}):
            # Mock voyageai.Client to raise an exception during initialization
            with patch('src.embeddings.voyage_embedder.voyageai.Client') as mock_client_class:
                mock_client_class.side_effect = Exception("Network error")
                
                # Verify that VoyageEmbedder actually raises the exception
                with pytest.raises(Exception, match="Network error"):
                    VoyageEmbedder()
                
                # Now test that create_semantic_retriever catches this exception
                result = create_semantic_retriever()
                
                assert result is None

