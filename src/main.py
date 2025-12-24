import logging
from contextlib import asynccontextmanager
import yaml
from fastapi import FastAPI, Depends, HTTPException, APIRouter, Body, BackgroundTasks
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from src.sqlalchemy_models import RestyledPost, VoiceProfile
from src.db import get_session, engine
from typing import List
import os
from pathlib import Path
from src.agent_pipeline import AgentPipeline
from src.agent_pipeline.post_selector import PostSelector
from src.agent_pipeline.post_restylizer import PostRestylizer
from src.agent_pipeline.post_storage import PostStorage
from src.agent_pipeline.brand_profile_manager import BrandProfileManager
from src.agent_pipeline.policy_resolver import PolicyResolver
from src.services.semantic_retriever_factory import create_semantic_retriever
from src.services.sample_retrieval_service import SampleRetrievalService
from src.models import RestyledPostOut, RestyleRequest, VoiceRequest, VoiceProfileOut, LearnRequest, \
    PostProcessRequest, VoiceDeleteRequest
from src.auth import get_api_key
from src.style_analyzer.analyzer import StyleAnalyzer
from src.voice_profile_manager import VoiceProfileManager

from src.style_analyzer.utils import describe_profile

# Logging setup
if not logging.getLogger().hasHandlers():
    handler = logging.StreamHandler()
    log_level = os.getenv("LOG_LEVEL", "INFO").upper()
    handler.setLevel(getattr(logging, log_level))
    formatter = logging.Formatter('%(asctime)s %(levelname)s %(name)s: %(message)s')
    handler.setFormatter(formatter)
    logging.getLogger().addHandler(handler)
logging.getLogger().setLevel(getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper()))
logger = logging.getLogger(__name__)

def load_config():
    config_path = Path(__file__).parent.parent / "config" / "config.yaml"
    with open(config_path) as f:
        return yaml.safe_load(f)

config = load_config()

# Pipeline setup
post_selector = PostSelector(config["posting_limit"])
post_storage = PostStorage()

# Initialize semantic retriever and sample retrieval service
semantic_retriever = create_semantic_retriever()
sample_retrieval_service = SampleRetrievalService(semantic_retriever)

pipeline = AgentPipeline(post_selector, post_storage, sample_retrieval_service)
voice_profile_manager = VoiceProfileManager(config["learning_text_limit"])

# Initialize policy resolver
brand_profile_manager = BrandProfileManager()
policy_resolver = PolicyResolver(brand_profile_manager)

# FastAPI app and router
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup logic
    # Note: Database schema creation is now handled by Alembic migrations
    # Run migrations with: alembic upgrade head
    
    # Pre-warm ML models to avoid blocking on first request
    # Note: Model loading is synchronous and will block during startup.
    # This is acceptable since we're not serving requests yet.
    logger.info("Pre-warming ML models...")
    try:
        # Pre-load SBERT model (used for style scoring in judge evaluation)
        from src.agent_pipeline.style_scorer import StyleScorer
        scorer = StyleScorer()
        # Trigger model loading (downloads model if not cached)
        scorer._get_model()
        logger.info("SBERT model (all-MiniLM-L6-v2) pre-loaded")
        
        # Pre-load RoBERTa hate speech model (used for safety validation)
        from src.validation.safety_validator import ContentSafetyValidator
        validator = ContentSafetyValidator()
        # Trigger model loading (downloads model if not cached)
        validator._get_hate_speech_pipeline()
        logger.info("RoBERTa hate speech model pre-loaded")
        
        logger.info("All models pre-warmed successfully - app ready to serve requests")
    except Exception as e:
        # Log error but don't fail startup - models will load on first use
        logger.warning(f"Failed to pre-warm some models (will load on first use): {e}", exc_info=True)
    
    try:
        yield
    finally:
        # Properly dispose of database connections on shutdown
        await engine.dispose()

app = FastAPI(title="Advocacy Agent AI Service", lifespan=lifespan)
router = APIRouter()

@router.get("/api/health")
def health():
    return {"status": "ok"}

@router.post("/api/process-posts", response_model=List[RestyledPostOut])
async def process_posts(
    request: PostProcessRequest,
    session: AsyncSession = Depends(get_session),
    api_key: str = Depends(get_api_key)
):
    """
    Process posts for a specific advocate and board.
    Accepts a PostProcessRequest with advocate_id, board_id, and list of PostIn objects.
    Selects posts, finds voice profile, and restyles them.
    """
    # Resolve account policies (with fallback to BrandProfileManager)
    policy_context = await policy_resolver.resolve_policies(
        request.account_policies,
        request.account_id
    )
    
    # Convert PostIn to dict format for pipeline
    posts_dict = [post.model_dump() for post in request.posts]
 
    restyled_posts = await pipeline.run(
        session, 
        request.advocate_id, 
        request.board_id, 
        request.output_posts_limit, 
        posts_dict, 
        request.account_id,
        policy_context=policy_context
    )
    
    return [RestyledPostOut.model_validate(post) for post in restyled_posts]

@router.get("/api/restyled-posts", response_model=List[RestyledPostOut])
async def get_restyled_posts(
    advocate_id: str,
    board_id: str,
    limit: int = 10, 
    session: AsyncSession = Depends(get_session),
    api_key: str = Depends(get_api_key)
):
    result = await session.execute(
        RestyledPost.__table__.select().where(
            RestyledPost.advocate_id == advocate_id,
            RestyledPost.board_id == board_id
        ).order_by(RestyledPost.selection_rank.asc()).limit(limit)
    )
    posts = result.fetchall()
    return [RestyledPostOut.model_validate({**row._mapping, "id": str(row.id)}) for row in posts]

@router.post("/api/restyle", response_model=List[RestyledPostOut])
async def restyle_posts(
    request: RestyleRequest = Body(...), 
    session: AsyncSession = Depends(get_session),
    api_key: str = Depends(get_api_key)
):
    # Fetch user's voice profile
    vp_result = await session.execute(
        select(VoiceProfile).where(
            VoiceProfile.advocate_id == request.advocate_id,
            VoiceProfile.board_id == request.board_id
        )
    )
    voice_profile = vp_result.scalar_one_or_none()
    if not voice_profile:
        raise HTTPException(status_code=404, detail="Voice profile not found")

    voice_profile_data = voice_profile.voice_profile

    analyzer = StyleAnalyzer({})

    voice_profile_described = describe_profile(voice_profile_data, analyzer.METRIC_SPECS)
    
    # Resolve account policies (with fallback to BrandProfileManager)
    policy_context = await policy_resolver.resolve_policies(
        request.account_policies,
        request.account_id
    )
    
    # Create restylizer with sample_retrieval_service for per-post retrieval
    restylizer = PostRestylizer(
        voice_profile=voice_profile_described,
        advocate_id=request.advocate_id,
        board_id=request.board_id,
        account_id=request.account_id,
        sample_retrieval_service=sample_retrieval_service
    )

    posts_to_restyle = [post.model_dump() for post in request.posts]
    # Samples will be retrieved per-post inside _process_post
    restyled_posts = await restylizer.restyle(posts_to_restyle, session=session, policy_context=policy_context)

    return [RestyledPostOut.model_validate(post) for post in restyled_posts]


@router.post("/api/voice", response_model=VoiceProfileOut)
async def create_voice(
    data: VoiceRequest,
    background_tasks: BackgroundTasks,
    session: AsyncSession = Depends(get_session),
    api_key: str = Depends(get_api_key)
):
    result = await voice_profile_manager.create_voice_profile(data, session)
    
    # Schedule background task to generate embeddings for samples
    voice_profile_manager.schedule_embedding_generation(
        background_tasks=background_tasks,
        samples=data.samples,
        advocate_id=data.advocate_id,
        board_id=data.board_id
    )
    
    return result


@router.put("/api/voice", response_model=VoiceProfileOut)
async def update_voice(
    data: VoiceRequest,
    background_tasks: BackgroundTasks,
    session: AsyncSession = Depends(get_session),
    api_key: str = Depends(get_api_key),
):
    result = await voice_profile_manager.update_voice_profile(data, session)
    
    # Schedule background task to generate embeddings for samples
    voice_profile_manager.schedule_embedding_generation(
        background_tasks=background_tasks,
        samples=data.samples,
        advocate_id=data.advocate_id,
        board_id=data.board_id
    )
    
    return result


@router.post("/api/voice/learn", response_model=VoiceProfileOut)
async def learn_from_posts(
        data: LearnRequest,
        background_tasks: BackgroundTasks,
        session: AsyncSession = Depends(get_session),
        api_key: str = Depends(get_api_key)
):
    """
    Learns from published posts to refine the soft constraints of a voice profile.
    """
    result = await voice_profile_manager.learn_from_posts(data, session)
    
    # Schedule background task to generate embeddings for published posts
    voice_profile_manager.schedule_embedding_generation(
        background_tasks=background_tasks,
        published_posts=data.published_posts,
        advocate_id=data.advocate_id,
        board_id=data.board_id
    )
    
    return result


@router.delete("/api/voice")
async def delete_voice(
    request: VoiceDeleteRequest = Body(...),
    session: AsyncSession = Depends(get_session),
    api_key: str = Depends(get_api_key)
):
    """
    Delete a voice profile and all associated data (samples, published posts, restyled posts)
    for a specific advocate and board combination.
    """
    return await voice_profile_manager.delete_voice_profile(request.advocate_id, request.board_id, session)


app.include_router(router)

if __name__ == "__main__":
    import uvicorn
    debug = os.getenv("DEBUG", "0") == "1"
    uvicorn.run(
        "src.main:app",
        host="0.0.0.0",
        port=8000,
        reload=debug,
        factory=False
    )
