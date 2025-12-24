import sys
from unittest.mock import MagicMock, AsyncMock, patch

# MOCK heavy libraries to avoid OpenMP crash
sys.modules["transformers"] = MagicMock()
sys.modules["sentence_transformers"] = MagicMock()
sys.modules["torch"] = MagicMock()

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import asyncio
import logging
from dotenv import load_dotenv
load_dotenv()

# Import modules under test
# We need to mock imports that might fail due to the mocks above if they do specific things
# But usually MagicMock handles attributes gracefully.

from src.agent_pipeline.brand_profile_manager import CompanyBrandProfile

# We will patch PostRestylizer's dependencies instead of importing them if they cause issues
# But we need to import PostRestylizer class.
from src.agent_pipeline.post_restylizer import PostRestylizer

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

async def test_brand_guidelines_injection():
    logger.info("--- Testing Brand Guidelines Injection (Mocked Environment) ---")
    
    # 1. Setup
    voice_profile = {
        "hard_constraints": {},
        "soft_constraints": {}
    }
    
    # Mock dependencies of PostRestylizer to avoid real initialization
    # GPT5Judge is imported inside restyle(), so we patch it where it lives
    with patch("src.agent_pipeline.judge_evaluator.GPT5Judge") as MockJudge, \
         patch("src.agent_pipeline.post_restylizer.ContentSafetyValidator") as MockSafetyValidator, \
         patch("src.agent_pipeline.post_restylizer.PreservationValidator") as MockPreservationValidator, \
         patch("src.agent_pipeline.post_restylizer.LinkedInValidator") as MockLinkedInValidator, \
         patch("src.agent_pipeline.post_restylizer.BrandProfileManager") as MockBrandManager, \
         patch("src.agent_pipeline.post_restylizer.get_llm_claude") as MockGetLLM:
        
        # Setup Mocks
        mock_judge_instance = MockJudge.return_value
        mock_judge_instance.evaluate.return_value = MagicMock(passed=True, composite_score=1.0, critique="Good")
        
        mock_safety_instance = MockSafetyValidator.return_value
        mock_safety_instance.validate.return_value = MagicMock(is_safe=True)
        
        mock_brand_manager_instance = MockBrandManager.return_value
        mock_brand_manager_instance.get_profile = AsyncMock(return_value=CompanyBrandProfile(company_id="default"))
        
        # Mock LLM Chain (The final object that is awaited)
        mock_chain = MagicMock()
        mock_chain.ainvoke = AsyncMock(return_value="Restyled Text")
        
        # Mock Intermediate (Result of prompt | llm)
        mock_intermediate = MagicMock()
        mock_intermediate.__or__ = MagicMock(return_value=mock_chain)

        # Mock Prompt (Result of prompt)
        mock_prompt = MagicMock()
        mock_prompt.__or__ = MagicMock(return_value=mock_intermediate)
        
        restylizer = PostRestylizer(voice_profile=voice_profile, author_samples=["Sample 1"])
        restylizer.prompt_template = mock_prompt
        
        # Also mock ExtendedThinkingOutputParser
        with patch("src.agent_pipeline.post_restylizer.ExtendedThinkingOutputParser", MagicMock()):
             # The chain construction: self.prompt_template | get_llm_claude() | ExtendedThinkingOutputParser()
             # prompt | llm -> mock_intermediate
             # mock_intermediate | parser -> mock_chain
             pass

        # Define Brand Profile
        brand_profile_dict = {
            "company_id": "test_company",
            "banned_keywords": ["banned_word"]
        }
        
        post = {"id": "p1", "text": "content"}
        
        # --- Test 1: Injection Logic ---
        logger.info("\n[Test 1] Injection Logic")
        
        # Run restyle with injected profile
        await restylizer.restyle([post], brand_profile=brand_profile_dict)
        
        # Verify get_profile was NOT called (because we injected it)
        mock_brand_manager_instance.get_profile.assert_not_called()
        logger.info("✅ BrandProfileManager.get_profile was NOT called (Injection worked).")
        
        # Verify _process_post_unified_loop received the injected profile
        # We can't easily check private method calls without mocking them on the instance
        # But we can check if `restyle` logic branched correctly.
        # Since get_profile was not called, it MUST have used the injected one.
        
        # --- Test 2: Fallback Logic ---
        logger.info("\n[Test 2] Fallback Logic (No Profile)")
        mock_brand_manager_instance.get_profile.reset_mock()
        
        await restylizer.restyle([post], brand_profile=None)
        
        # Verify get_profile WAS called
        mock_brand_manager_instance.get_profile.assert_called_once()
        logger.info("✅ BrandProfileManager.get_profile WAS called (Fallback worked).")

    # --- Test 3: Validator Logic (Unit Test) ---
    # We can test ContentSafetyValidator logic separately if we mock its dependencies
    logger.info("\n[Test 3] Validator Logic (Unit Test)")
    
    # We need to import the real class but mock its internal pipeline usage
    # We already mocked sys.modules["transformers"], so importing it is safe-ish
    # But we need to make sure `pipeline` mock behaves correctly
    
    from src.validation.safety_validator import ContentSafetyValidator, SafetyResult
    
    # Setup mock pipeline
    mock_pipeline = MagicMock()
    mock_pipeline.return_value = [{'label': 'hate', 'score': 0.9}] # Simulate hate speech
    
    # We need to patch `pipeline` inside the module if it was already imported, 
    # or rely on sys.modules mock.
    # Since we mocked sys.modules["transformers"], `from transformers import pipeline` 
    # makes `pipeline` a MagicMock.
    
    validator = ContentSafetyValidator()
    # Mock the internal _hate_speech_pipeline to be our mock
    validator._hate_speech_pipeline = mock_pipeline
    
    # Test Brand Safety (Layer 4) - Pure logic, no ML
    profile = CompanyBrandProfile(company_id="test", banned_keywords=["bad"])
    result = validator.validate("This is bad", profile)
    
    if not result.is_safe and "Brand Safety" in result.failed_layers:
        logger.info("✅ Validator correctly flagged banned keyword.")
    else:
        logger.error(f"❌ Validator failed. Result: {result}")

if __name__ == "__main__":
    asyncio.run(test_brand_guidelines_injection())
