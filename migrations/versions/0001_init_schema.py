"""Initial unified schema

Revision ID: 0001_init_schema
Revises:
Create Date: 2025-10-05

"""

from alembic import op
import sqlalchemy as sa


revision = '0001_init_schema'
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    # === restyled_posts ===
    op.create_table(
        'restyled_posts',
        sa.Column('id', sa.Integer(), primary_key=True, nullable=False),
        sa.Column('advocate_id', sa.String(length=64), nullable=False),
        sa.Column('board_id', sa.String(length=100), nullable=False),
        sa.Column('source_post_id', sa.String(length=64), nullable=False),
        sa.Column('selection_rank', sa.Integer(), nullable=False),
        sa.Column('original_text', sa.Text(), nullable=False),
        sa.Column('restyled_text', sa.Text(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column('restyled_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column('is_featured', sa.Boolean(), server_default=sa.text('false'), nullable=False),
        sa.Column('engagement_score', sa.Integer(), nullable=True),
        sa.Column('meta', sa.JSON(), nullable=True),
        sa.Column('trace_id', sa.String(length=64), nullable=True),
    )
    op.create_index('ix_restyled_posts_advocate', 'restyled_posts', ['advocate_id'])
    op.create_index('ix_restyled_posts_board', 'restyled_posts', ['board_id'])
    op.create_index('ix_restyled_posts_source_post', 'restyled_posts', ['source_post_id'])
    op.create_index('ix_restyled_posts_selection_rank', 'restyled_posts', ['selection_rank'])
    op.create_index('ix_restyled_posts_trace', 'restyled_posts', ['trace_id'])

    # === voice_profile ===
    op.create_table(
        'voice_profile',
        sa.Column('id', sa.String(length=64), primary_key=True, nullable=False),
        sa.Column('advocate_id', sa.String(length=64), nullable=False),
        sa.Column('board_id', sa.String(length=64), nullable=False),
        sa.Column('voice_profile', sa.JSON(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=True),
        sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=True),
        sa.UniqueConstraint('advocate_id', 'board_id', name='uq_voice_profile_advocate_board'),
    )
    op.create_index('ix_voice_profile_advocate', 'voice_profile', ['advocate_id'])
    op.create_index('ix_voice_profile_board', 'voice_profile', ['board_id'])

    # === samples ===
    op.create_table(
        'samples',
        sa.Column('id', sa.String(length=64), primary_key=True, nullable=False),
        sa.Column('advocate_id', sa.String(length=64), nullable=False),
        sa.Column('board_id', sa.String(length=64), nullable=False),
        sa.Column('sample', sa.Text(), nullable=False),
    )
    op.create_index('ix_samples_advocate', 'samples', ['advocate_id'])
    op.create_index('ix_samples_board', 'samples', ['board_id'])

    # === published_posts ===
    op.create_table(
        'published_posts',
        sa.Column('id', sa.String(length=64), primary_key=True, nullable=False),
        sa.Column('advocate_id', sa.String(length=64), nullable=False),
        sa.Column('board_id', sa.String(length=64), nullable=False),
        sa.Column('text', sa.Text(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index('ix_published_posts_advocate', 'published_posts', ['advocate_id'])
    op.create_index('ix_published_posts_board', 'published_posts', ['board_id'])


def downgrade() -> None:
    op.drop_table('published_posts')
    op.drop_table('samples')
    op.drop_table('voice_profile')
    op.drop_table('restyled_posts')
