import pytest
import sys
from unittest.mock import MagicMock, AsyncMock

# This will run before any tests are imported
def pytest_configure(config):
    """Mock external dependencies that require API keys before any imports occur"""
    # Mock LangChain and OpenAI modules
    mock_langchain_openai = MagicMock()
    mock_langchain_openai.ChatOpenAI = MagicMock()

    mock_langchain_anthropic = MagicMock()
    mock_langchain_anthropic.ChatAnthropic = MagicMock()

    mock_langchain_core_prompts = MagicMock()
    mock_langchain_core_prompts.PromptTemplate = MagicMock()

    mock_langchain_core_output_parsers = MagicMock()
    mock_langchain_core_output_parsers.StrOutputParser = MagicMock()
    mock_langchain_core_output_parsers.JsonOutputParser = MagicMock()
    
    # Mock the openai_tools module that langchain_anthropic tries to import
    mock_openai_tools = MagicMock()
    mock_langchain_core_output_parsers.openai_tools = mock_openai_tools
    
    # Mock langchain_core.language_models.chat_models that langchain_anthropic imports
    mock_langchain_core_language_models = MagicMock()
    mock_langchain_core_chat_models = MagicMock()
    mock_langchain_core_language_models.chat_models = mock_langchain_core_chat_models

    mock_openai = MagicMock()

    # Mock transformers and other ML dependencies
    mock_transformers = MagicMock()
    mock_transformers.pipeline = MagicMock()
    mock_transformers.AutoTokenizer = MagicMock()
    mock_transformers.AutoModelForSequenceClassification = MagicMock()
    # Add utils submodule that sentence_transformers tries to import
    mock_transformers.utils = MagicMock()
    mock_transformers.utils.import_utils = MagicMock()
    # Mock the import_utils functions that sentence_transformers uses
    mock_transformers.utils.import_utils.is_nltk_available = MagicMock(return_value=True)
    mock_transformers.utils.import_utils.NLTK_IMPORT_ERROR = None

    # Mock sentence_transformers to avoid it trying to import from transformers
    mock_sentence_transformers = MagicMock()
    # Make SentenceTransformer.encode return a mock array
    # encode should return a list of embeddings (one per input text)
    def mock_encode(texts, convert_to_numpy=True):
        try:
            import numpy as np
            has_numpy = True
        except ImportError:
            has_numpy = False
        
        if isinstance(texts, str):
            texts = [texts]
        # Return one embedding per text
        embeddings = [[0.1] * 384 for _ in texts]
        if convert_to_numpy and has_numpy:
            return np.array(embeddings)
        return embeddings
    
    mock_model_instance = MagicMock()
    mock_model_instance.encode = MagicMock(side_effect=mock_encode)
    # Configure SentenceTransformer to return our mock instance when called
    mock_sentence_transformers.SentenceTransformer = MagicMock(return_value=mock_model_instance)

    # Mock nltk
    mock_nltk = MagicMock()
    mock_nltk.download = MagicMock()
    mock_nltk.data = MagicMock()
    mock_nltk.data.find = MagicMock(return_value=True)

    # Mock spacy
    mock_spacy = MagicMock()
    mock_spacy.load = MagicMock()

    # Mock textblob and lexicalrichness
    mock_textblob = MagicMock()
    mock_textblob.TextBlob = MagicMock()
    
    mock_lexicalrichness = MagicMock()
    mock_lexicalrichness.LexicalRichness = MagicMock()

    # Add mocks to sys.modules so they are used when importing
    sys.modules['langchain_openai'] = mock_langchain_openai
    sys.modules['langchain_anthropic'] = mock_langchain_anthropic
    sys.modules['langchain_core.prompts'] = mock_langchain_core_prompts
    sys.modules['langchain_core.output_parsers'] = mock_langchain_core_output_parsers
    sys.modules['langchain_core.output_parsers.openai_tools'] = mock_openai_tools
    sys.modules['langchain_core.language_models'] = mock_langchain_core_language_models
    sys.modules['langchain_core.language_models.chat_models'] = mock_langchain_core_chat_models
    sys.modules['openai'] = mock_openai
    sys.modules['transformers'] = mock_transformers
    sys.modules['transformers.utils'] = mock_transformers.utils
    sys.modules['transformers.utils.import_utils'] = mock_transformers.utils.import_utils
    sys.modules['sentence_transformers'] = mock_sentence_transformers
    sys.modules['nltk'] = mock_nltk
    sys.modules['spacy'] = mock_spacy
    sys.modules['textblob'] = mock_textblob
    sys.modules['lexicalrichness'] = mock_lexicalrichness

@pytest.fixture
def mock_chain():
    chain = AsyncMock()
    return chain

@pytest.fixture
def mock_post_restylizer(monkeypatch):
    mock_restylizer = AsyncMock()
    mock_restylizer.restyle = AsyncMock()

    from src.post_restylizer import PostRestylizer
    monkeypatch.setattr(
        "src.post_restylizer.PostRestylizer.restyle",
        mock_restylizer.restyle
    )
    return mock_restylizer
