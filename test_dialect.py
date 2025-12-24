import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import asyncio
import logging
from dotenv import load_dotenv
load_dotenv()
from src.style_analyzer.metrics.llm.tone_inference import ToneAnalyzer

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

if __name__ == "__main__":
    asyncio.run(test_dialect_detection())
