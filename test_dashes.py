import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import asyncio
import logging
from dotenv import load_dotenv
load_dotenv()
from src.agent_pipeline.post_restylizer import PostRestylizer

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

async def test_no_dashes_constraint():
    logger.info("\n--- Testing No Dashes Constraint ---")
    
    # Mock voice profile
    voice_profile = {
        "hard_constraints": {},
        "soft_constraints": {"dialect": "US English"}
    }
    
    # Mock samples
    samples = ["I write short sentences.", "I am direct."]
    
    # We need to mock the validators to avoid loading heavy models if possible, 
    # but PostRestylizer initializes them in __init__.
    # We will try running it as is first.
    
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

if __name__ == "__main__":
    asyncio.run(test_no_dashes_constraint())
