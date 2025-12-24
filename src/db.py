from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker
import os

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql+asyncpg://USER:PASSWORD@HOST:PORT/DBNAME")

engine = create_async_engine(
    DATABASE_URL, 
    echo=True,
    pool_size=10,           # Number of connections to maintain (per worker)
    max_overflow=20,        # Additional connections when needed
    pool_timeout=30,        # Seconds to wait for connection
    pool_recycle=3600,      # Recycle connections every hour
    pool_pre_ping=True      # Verify connections before use
)
async_session = async_sessionmaker(engine, expire_on_commit=False)

# Dependency for FastAPI
async def get_session() -> AsyncSession:
    async with async_session() as session:
        yield session
