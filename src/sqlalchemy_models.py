from sqlalchemy.orm import declarative_base, Mapped, mapped_column
from sqlalchemy import String, Integer, DateTime, Boolean, Text, JSON, UniqueConstraint, Index
import datetime

# Try to import Vector from pgvector, fallback to Text if not available
try:
    from pgvector.sqlalchemy import Vector
    _VECTOR_AVAILABLE = True
except ImportError:
    # Fallback for environments where pgvector is not installed (e.g., during migrations)
    # The actual column type will be set via raw SQL in migrations
    Vector = None
    _VECTOR_AVAILABLE = False

def _get_vector_type():
    """Get Vector type if available, otherwise Text."""
    if _VECTOR_AVAILABLE and Vector:
        return Vector(1024)
    return Text

Base = declarative_base()

class RestyledPost(Base):
    __tablename__ = "restyled_posts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    advocate_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    board_id: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    source_post_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    selection_rank: Mapped[int] = mapped_column(Integer, index=True, nullable=False)
    original_text: Mapped[str] = mapped_column(Text, nullable=False)
    restyled_text: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime.datetime] = mapped_column(DateTime, nullable=False)
    restyled_at: Mapped[datetime.datetime] = mapped_column(DateTime, nullable=False, default=datetime.datetime.utcnow)
    is_featured: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    engagement_score: Mapped[int] = mapped_column(Integer, nullable=True)
    meta: Mapped[dict] = mapped_column(JSON, nullable=True)
    trace_id: Mapped[str] = mapped_column(String(64), index=True, nullable=True)

class VoiceProfile(Base):
    __tablename__ = "voice_profile"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    advocate_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    board_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    voice_profile: Mapped[dict] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime.datetime] = mapped_column(DateTime, nullable=True, default=datetime.datetime.utcnow)
    updated_at: Mapped[datetime.datetime] = mapped_column(DateTime, nullable=True, default=datetime.datetime.utcnow, onupdate=datetime.datetime.utcnow)

    __table_args__ = (
        UniqueConstraint("advocate_id", "board_id"),
    )

class Sample(Base):
    __tablename__ = "samples"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    advocate_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    board_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    sample: Mapped[str] = mapped_column(Text, nullable=False)
    # embedding column type is set via migration SQL
    # Using Text as fallback for environments where pgvector is not installed
    embedding: Mapped[list[float] | None] = mapped_column(_get_vector_type(), nullable=True)

class PublishedPost(Base):
    __tablename__ = "published_posts"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    advocate_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    board_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime.datetime] = mapped_column(DateTime, nullable=False, default=datetime.datetime.utcnow)
    # embedding column type is set via migration SQL
    # Using Text as fallback for environments where pgvector is not installed
    embedding: Mapped[list[float] | None] = mapped_column(_get_vector_type(), nullable=True)
