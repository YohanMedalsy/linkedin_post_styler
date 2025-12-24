from pydantic import BaseModel, Field
from typing import List, Optional, Literal, Union
import datetime
import uuid

class SampleIn(BaseModel):
    id: Optional[str] = Field(default_factory=lambda: str(uuid.uuid4()))
    text: str

class VoiceRequest(BaseModel):
    advocate_id: str
    board_id: str
    primary_tone: str
    secondary_tone: str
    pronoun_usage: Optional[str] = None
    formality_level: Optional[str] = None
    emoji_style: Optional[str] = None
    samples: Optional[List[SampleIn]] = None

    model_config = {"extra": "allow"}

class RestyledPostOut(BaseModel):
    id: str
    original_text: str
    restyled_text: str
    created_at: datetime.datetime
    restyled_at: datetime.datetime
    board_id: Optional[str]
    is_featured: bool
    engagement_score: Optional[int]
    trace_id: Optional[str] = None
    meta: Optional[dict]
    model_config = {"from_attributes": True}

class PostIn(BaseModel):
    id: Optional[str] = Field(default_factory=lambda: str(uuid.uuid4()))
    text: str
    created_at: Optional[datetime.datetime] = Field(default_factory=lambda: datetime.datetime.now(datetime.timezone.utc))
    board_id: Optional[str] = None
    is_featured: Optional[bool] = False
    engagement_score: Optional[int] = 0

class BrandGuidelines(BaseModel):
    """Brand guidelines structure matching CompanyBrandProfile fields."""
    brand_voice: Optional[str] = "Professional and authentic"
    value_proposition: Optional[str] = ""
    core_values: Optional[str] = ""  # NEW: Maps to "Core Values" in frontend
    grammar_style: Optional[str] = ""  # NEW: Maps to "Grammar & Style" in frontend
    banned_keywords: List[str] = Field(default_factory=list)
    competitors: List[str] = Field(default_factory=list)
    regulatory_constraints: Optional[str] = None
    
    model_config = {"extra": "allow"}  # Allow extra fields to prevent validation errors

class BrandGuidelinesPolicy(BaseModel):
    """Policy wrapper for brand guidelines."""
    type: Literal["brand_guidelines"] = "brand_guidelines"
    brand_guidelines: BrandGuidelines

# Union type for future extensibility
# Can be extended: Union[BrandGuidelinesPolicy, OtherPolicy, ...]
AccountPolicy = BrandGuidelinesPolicy

class PostProcessRequest(BaseModel):
    advocate_id: str
    board_id: str
    output_posts_limit: int
    posts: List[PostIn]
    account_id: Optional[str] = None
    account_policies: Optional[List[AccountPolicy]] = None

class RestyleRequest(BaseModel):
    advocate_id: str
    board_id: str
    posts: List[PostIn]
    account_id: Optional[str] = None
    account_policies: Optional[List[AccountPolicy]] = None

class VoiceProfileOut(BaseModel):
    id: str
    advocate_id: str
    board_id: str
    voice_profile: dict
    model_config = {"from_attributes": True}

class PublishedPostIn(BaseModel):
    id: Optional[str] = Field(default_factory=lambda: str(uuid.uuid4()), description="Unique ID for the published post.")
    text: str = Field(..., description="The content of the published post.")
    trace_id: Optional[str] = None

class LearnRequest(BaseModel):
    advocate_id: str
    board_id: str
    published_posts: List[PublishedPostIn]

class VoiceDeleteRequest(BaseModel):
    advocate_id: str
    board_id: str
