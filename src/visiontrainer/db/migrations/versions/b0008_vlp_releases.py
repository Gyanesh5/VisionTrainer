"""vlp_releases / vlp_release_events：VLP 发布账本（ADR 0021，契约 release.schema.json）

训练端 VLP 分发面的持久层：发布五态状态机 + 修订号 + 产物摘要 + 血缘 + 目标准入 + 撤回事实，
以及逐次修订的事件账本。与 model_releases（ALP 拉包账目）分立，互不迁移数据：旧包与历史发布保留
只读，不得替旧模型推测缺失契约（openspec evaluate-and-publish-models 迁移计划）。

两条迁移链的汇合（协调者 2026-12-30 裁决）：本迁移与 Gyanesh5/vlp-trainer-foundation 的
``b0008_projects``（PR #167，base develop）各自挂在 ``b0007`` 之后，revision id 不同、互不重写。
两链汇合时 ``models._run_migrations`` 的 ``upgrade head`` 会因双 head 直接报错，**必须先加一条
前向合并迁移**（如 ``b0009_merge_projects_vlp``，``down_revision = ("b0008_projects", "b0008_vlp_releases")``），
不改写任一已应用 revision。汇合验证要求：分别从 b0007、b0008_projects、b0008_vlp_releases 三个起点
upgrade 到合并 head，并复跑 tests/test_db_migrations.py 的表集合等价用例。

Revision ID: b0008_vlp_releases
Revises: b0007_release_sample_models
Create Date: 2026-12-30

"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision: str = 'b0008_vlp_releases'
down_revision: str | None = 'b0007_release_sample_models'
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    op.create_table('vlp_releases',
    sa.Column('id', sa.Integer(), nullable=False),
    sa.Column('release_id', sa.String(length=64), nullable=False),
    sa.Column('model_family_id', sa.String(length=128), nullable=False),
    sa.Column('model_id', sa.String(length=128), nullable=False),
    sa.Column('model_version_id', sa.String(length=128), nullable=False),
    sa.Column('run_id', sa.Integer(), nullable=False),
    sa.Column('run_uid', sa.String(length=16), nullable=True),
    sa.Column('deployment_id', sa.Integer(), nullable=True),
    sa.Column('state', sa.String(length=16), nullable=False),
    sa.Column('revision', sa.Integer(), nullable=False),
    sa.Column('package_dir', sa.String(length=1024), nullable=False),
    sa.Column('artifacts', sa.JSON(), nullable=False),
    sa.Column('lineage', sa.JSON(), nullable=False),
    sa.Column('target', sa.JSON(), nullable=False),
    sa.Column('evaluation', sa.Text(), nullable=True),
    sa.Column('training_source', sa.Text(), nullable=True),
    sa.Column('withdrawal', sa.JSON(), nullable=True),
    sa.Column('replaced_by_release_id', sa.String(length=64), nullable=True),
    sa.Column('invalidated_at', sa.DateTime(), nullable=True),
    sa.Column('cleared_at', sa.DateTime(), nullable=True),
    sa.Column('created_at', sa.DateTime(), server_default=sa.text('(CURRENT_TIMESTAMP)'), nullable=False),
    sa.Column('updated_at', sa.DateTime(), server_default=sa.text('(CURRENT_TIMESTAMP)'), nullable=False),
    sa.ForeignKeyConstraint(['run_id'], ['runs.id']),
    sa.PrimaryKeyConstraint('id')
    )
    op.create_index(op.f('ix_vlp_releases_release_id'), 'vlp_releases', ['release_id'], unique=True)
    op.create_index(op.f('ix_vlp_releases_model_family_id'), 'vlp_releases', ['model_family_id'], unique=False)
    op.create_index(op.f('ix_vlp_releases_model_version_id'), 'vlp_releases', ['model_version_id'], unique=False)
    op.create_index(op.f('ix_vlp_releases_run_id'), 'vlp_releases', ['run_id'], unique=False)
    op.create_index(op.f('ix_vlp_releases_state'), 'vlp_releases', ['state'], unique=False)

    op.create_table('vlp_release_events',
    sa.Column('id', sa.Integer(), nullable=False),
    sa.Column('release_id', sa.String(length=64), nullable=False),
    sa.Column('revision', sa.Integer(), nullable=False),
    sa.Column('from_state', sa.String(length=16), nullable=True),
    sa.Column('to_state', sa.String(length=16), nullable=True),
    sa.Column('kind', sa.String(length=16), nullable=False),
    sa.Column('reason', sa.Text(), nullable=True),
    sa.Column('actor', sa.String(length=64), nullable=True),
    sa.Column('created_at', sa.DateTime(), server_default=sa.text('(CURRENT_TIMESTAMP)'), nullable=False),
    sa.PrimaryKeyConstraint('id')
    )
    op.create_index(op.f('ix_vlp_release_events_release_id'), 'vlp_release_events', ['release_id'], unique=False)


def downgrade() -> None:
    op.drop_index(op.f('ix_vlp_release_events_release_id'), table_name='vlp_release_events')
    op.drop_table('vlp_release_events')
    op.drop_index(op.f('ix_vlp_releases_state'), table_name='vlp_releases')
    op.drop_index(op.f('ix_vlp_releases_run_id'), table_name='vlp_releases')
    op.drop_index(op.f('ix_vlp_releases_model_version_id'), table_name='vlp_releases')
    op.drop_index(op.f('ix_vlp_releases_model_family_id'), table_name='vlp_releases')
    op.drop_index(op.f('ix_vlp_releases_release_id'), table_name='vlp_releases')
    op.drop_table('vlp_releases')
