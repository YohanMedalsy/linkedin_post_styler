"""add_pgvector_and_embeddings

Revision ID: ba36f7199624
Revises: 0001_init_schema
Create Date: 2025-11-20 10:43:25.031357

"""
from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = 'ba36f7199624'
down_revision = '0001_init_schema'
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Enable pgvector extension
    op.execute('CREATE EXTENSION IF NOT EXISTS vector')
    
    # Add embedding column to samples table
    # Using raw SQL to avoid requiring pgvector package during migration
    op.execute('ALTER TABLE samples ADD COLUMN IF NOT EXISTS embedding vector(1024)')
    
    # Add embedding column to published_posts table
    op.execute('ALTER TABLE published_posts ADD COLUMN IF NOT EXISTS embedding vector(1024)')
    
    # Create HNSW indexes for efficient vector similarity search
    # Using cosine distance operator (<->) for similarity search
    op.execute('''
        CREATE INDEX IF NOT EXISTS ix_samples_embedding_cosine 
        ON samples 
        USING hnsw (embedding vector_cosine_ops)
        WHERE embedding IS NOT NULL
    ''')
    
    op.execute('''
        CREATE INDEX IF NOT EXISTS ix_published_posts_embedding_cosine 
        ON published_posts 
        USING hnsw (embedding vector_cosine_ops)
        WHERE embedding IS NOT NULL
    ''')


def downgrade() -> None:
    # Drop indexes
    op.execute('DROP INDEX IF EXISTS ix_published_posts_embedding_cosine')
    op.execute('DROP INDEX IF EXISTS ix_samples_embedding_cosine')
    
    # Drop columns
    op.drop_column('published_posts', 'embedding')
    op.drop_column('samples', 'embedding')
    
    # Note: We don't drop the vector extension as it might be used by other tables
