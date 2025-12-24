import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import asyncio
import logging
from src.style_analyzer.metrics.llm.tone_inference import ToneAnalyzer
from src.agent_pipeline.post_restylizer import PostRestylizer
from src.agent_pipeline.brand_profile_manager import CompanyBrandProfile

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

async def test_dialect_detection():
    logger.info("--- Testing Dialect Detection ---")
    analyzer = ToneAnalyzer()
    
    # UK English Samples
    uk_samples = [
        "I realised that the colour of the sky was different today.",
        "We need to organise our schedule better for the centre.",
        "The theatre programme was excellent."
    ]
    
    p_tone, s_tone, dialect = await analyzer.analyze_tone(uk_samples)
    logger.info(f"UK Samples Result: Primary={p_tone}, Secondary={s_tone}, Dialect={dialect}")
    
    if "UK" in dialect or "British" in dialect:
        logger.info("✅ UK Dialect Detected Correctly")
    else:
        logger.error(f"❌ Failed to detect UK Dialect. Got: {dialect}")

    # US English Samples
    us_samples = [
        "I realized that the color of the sky was different today.",
        "We need to organize our schedule better for the center.",
        "The theater program was excellent."
    ]
    
    p_tone, s_tone, dialect = await analyzer.analyze_tone(us_samples)
    logger.info(f"US Samples Result: Primary={p_tone}, Secondary={s_tone}, Dialect={dialect}")
    
    if "US" in dialect or "American" in dialect:
        logger.info("✅ US Dialect Detected Correctly")
    else:
        logger.error(f"❌ Failed to detect US Dialect. Got: {dialect}")

async def test_no_dashes_constraint():
    logger.info("\n--- Testing No Dashes Constraint ---")
    
    # Mock voice profile
    voice_profile = {
        "hard_constraints": {},
        "soft_constraints": {"dialect": "US English"}
    }
    
    # Mock samples
    samples = ["I write short sentences.", "I am direct."]
    
    restylizer = PostRestylizer(
        voice_profile=voice_profile,
        author_samples=samples,
        advocate_id="test_advocate",
        board_id="test_board"
    )
    
    # Source post with dashes
    source_post = "This is a post - with a dash - and another one here. It's great!"
    
    # Mock post dict
    post = {"id": "test_1", "text": source_post}
    
    # Run restyling (mocking chain execution for speed/cost if possible, but here we run real)
    # Note: We need to mock the chain or run it real. Running real is better for prompt verification.
    # We'll use the real restyle method but we need to mock retrieval service or pass None
    
    try:
        # We need to mock session as None since we don't have DB
        results = await restylizer.restyle([post], session=None)
        restyled_text = results[0]["restyled_text"]
        
        logger.info(f"Original: {source_post}")
        logger.info(f"Restyled: {restyled_text}")
        
        if "-" in restyled_text or "—" in restyled_text:
            logger.error("❌ Failed: Restyled text contains dashes!")
        else:
            logger.info("✅ Passed: No dashes found in restyled text.")
            
    except Exception as e:
        logger.error(f"Restyling failed: {e}")

async def main():
    await test_dialect_detection()
    await test_no_dashes_constraint()

if __name__ == "__main__":
    asyncio.run(main())
