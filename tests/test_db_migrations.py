"""Alembic 迁移测试（票 104）：init_db 与 upgrade head 等价、pre-Alembic 库 stamp 接入、旧形状拒绝。"""

from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect

from visiontrainer.db.models import Base, Run, SchemaError, Task, init_db
from visiontrainer.db import runtime

REPO_ROOT = Path(__file__).resolve().parent.parent


def _alembic_cfg(db_url: str) -> Config:
    cfg = Config(str(REPO_ROOT / "src/visiontrainer/db/alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", db_url)
    return cfg


def _table_schemas(db_path: Path) -> dict[str, set[str]]:
    insp = inspect(create_engine(f"sqlite:///{db_path}"))
    return {t: {c["name"] for c in insp.get_columns(t)} for t in sorted(insp.get_table_names())}


def _create_prealembic(engine) -> None:
    """造 pre-Alembic 基线形状库：metadata 全表 minus post-baseline 迁移新增表与新列。

    create_all 跟着当前 metadata 走，会把 post-baseline 表（票 122 runtime_settings、
    票 123 model_releases、ADR 0021 vlp_releases / vlp_release_events）一并建出来——旧库模拟须剔除，
    否则 stamp 接入后的 upgrade head 重复建表。post-baseline 新列同理（票 126 失效标注列），建完剔除。
    """
    post_baseline = {"runtime_settings", "model_releases", "vlp_releases", "vlp_release_events"}
    for name, table in Base.metadata.tables.items():
        if name not in post_baseline:
            table.create(engine)
    with engine.begin() as conn:
        for ddl in ("ALTER TABLE deployments DROP COLUMN run_uid",
                    "ALTER TABLE deployments DROP COLUMN invalidated_at"):
            conn.exec_driver_sql(ddl)


def test_fresh_init_db_matches_metadata(tmp_path):
    """新库 init_db 的表集合 == models metadata（结构唯一真相源走 Alembic）。"""
    init_db(f"sqlite:///{tmp_path}/a.db")
    got = set(_table_schemas(tmp_path / "a.db"))
    assert got == set(Base.metadata.tables) | {"alembic_version"}


def test_init_db_equals_bare_upgrade_head(tmp_path):
    """init_db 建库与裸 `upgrade head` 建库逐表列集合一致（程序化注入与迁移路径同产物）。"""
    init_db(f"sqlite:///{tmp_path}/via_init.db")
    command.upgrade(_alembic_cfg(f"sqlite:///{tmp_path}/via_cli.db"), "head")
    assert _table_schemas(tmp_path / "via_init.db") == _table_schemas(tmp_path / "via_cli.db")


def test_prealembic_schema6_stamps_and_keeps_data(tmp_path):
    """schema 6 形状旧库（无 alembic_version）→ init_db stamp 接入：版本就位、业务数据保留。"""
    db = tmp_path / "old6.db"
    url = f"sqlite:///{db}"
    engine = create_engine(url, connect_args={"check_same_thread": False})
    _create_prealembic(engine)  # pre-Alembic 形状：不建 alembic_version，也不含 post-baseline 新表
    with engine.begin() as conn:
        conn.execute(Task.__table__.insert().values(
            uid="t1" * 4, name="demo", base_model="yolo11n", train_args={}, dataset="demo", format_id="yolo"))
        conn.execute(Run.__table__.insert().values(uid="r1" * 4, task_id=1, round_no=1))
    engine.dispose()

    old_factory = runtime.get_session_factory()
    try:
        factory = init_db(url)
        insp = inspect(create_engine(url))
        assert insp.has_table("alembic_version")
        ver = sqlite3_version(db)
        assert ver == 6  # 遗迹表刷新为 baseline 值
        with factory() as s:
            assert s.query(Task).count() == 1
            assert s.query(Run).count() == 1  # stamp 不动数据
    finally:
        runtime.set_session_factory(old_factory)


def sqlite3_version(db: Path) -> int:
    import sqlite3

    con = sqlite3.connect(db)
    try:
        return con.execute("SELECT version FROM schema_version WHERE id=1").fetchone()[0]
    finally:
        con.close()


def test_prealembic_old_shape_rejected(tmp_path):
    """v5 及更早形状（缺 runs.pruned）→ init_db 拒绝 stamp 且不写库。"""
    db = tmp_path / "v5.db"
    url = f"sqlite:///{db}"
    engine = create_engine(url, connect_args={"check_same_thread": False})
    with engine.begin() as conn:
        conn.exec_driver_sql(
            "CREATE TABLE runs (id INTEGER PRIMARY KEY, uid VARCHAR(16), task_id INTEGER, "
            "round_no INTEGER, status VARCHAR(16), pid INTEGER)")
        conn.exec_driver_sql("CREATE TABLE tasks (id INTEGER PRIMARY KEY, uid VARCHAR(16))")
        conn.exec_driver_sql("CREATE TABLE dataset_stats (id INTEGER PRIMARY KEY, payload JSON)")
    engine.dispose()

    with pytest.raises(SchemaError, match="runs.pruned"):
        init_db(url)
    insp = inspect(create_engine(url))
    assert not insp.has_table("alembic_version")  # 拒绝发生在任何写操作之前


def test_init_db_idempotent_after_stamp(tmp_path):
    """stamp 接入后重复 init_db：no-op 不炸、alembic_version 不变。"""
    db = tmp_path / "twice.db"
    url = f"sqlite:///{db}"
    engine = create_engine(url, connect_args={"check_same_thread": False})
    _create_prealembic(engine)
    engine.dispose()
    init_db(url)
    heads_before = _table_schemas(db)
    init_db(url)
    assert _table_schemas(db) == heads_before


# ---------------------------------------------------------------- ADR 0021：VLP 发布账本迁移（b0008_vlp_releases）


def _upgrade_to_b0007_with_data(tmp_path: Path) -> str:
    """造一个停在 b0007（VLP 之前）的现有库：先 upgrade 到 b0007，再写入 Task / Run / ModelRelease 行。"""
    from visiontrainer.db.models import ModelRelease

    db = tmp_path / "pre_vlp.db"
    url = f"sqlite:///{db}"
    command.upgrade(_alembic_cfg(url), "b0007_release_sample_models")
    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(Task.__table__.insert().values(
            uid="t1" * 4, name="demo", base_model="yolo11n", train_args={}, dataset="demo", format_id="yolo"))
        conn.execute(Run.__table__.insert().values(uid="r1" * 4, task_id=1, round_no=1))
        conn.execute(ModelRelease.__table__.insert().values(
            run_id=1, fingerprint="deadbeef", release_dir="/r", bundle_path="/r/bundle.zip",
            url_expires_at=__import__("datetime").datetime(2026, 1, 1), baseline_sha8=None, sample_models=[]))
    engine.dispose()
    return url


def test_vlp_migration_upgrades_existing_b0007_db_and_keeps_rows(tmp_path):
    """现有基线（b0007 head，含 model_releases 账目）upgrade 到 b0008_vlp_releases：新表就位、旧行不变。"""
    from sqlalchemy import text

    url = _upgrade_to_b0007_with_data(tmp_path)
    command.upgrade(_alembic_cfg(url), "head")
    engine = create_engine(url)
    insp = inspect(engine)
    assert {"vlp_releases", "vlp_release_events"} <= set(insp.get_table_names())
    assert "revision" in {c["name"] for c in insp.get_columns("vlp_releases")}
    assert "withdrawal" in {c["name"] for c in insp.get_columns("vlp_releases")}
    with engine.connect() as conn:
        assert conn.execute(text("SELECT COUNT(*) FROM model_releases")).scalar() == 1
        assert conn.execute(text("SELECT COUNT(*) FROM runs")).scalar() == 1
        assert conn.execute(text("SELECT COUNT(*) FROM vlp_releases")).scalar() == 0
        assert conn.execute(text("SELECT version_num FROM alembic_version")).scalar() == "b0008_vlp_releases"
    engine.dispose()


def test_vlp_migration_downgrade_drops_only_vlp_tables(tmp_path):
    """downgrade 回 b0007：只删 VLP 两表，既有账目与 alembic_version 一并回退。"""
    from sqlalchemy import text

    url = _upgrade_to_b0007_with_data(tmp_path)
    command.upgrade(_alembic_cfg(url), "head")
    command.downgrade(_alembic_cfg(url), "b0007_release_sample_models")
    engine = create_engine(url)
    insp = inspect(engine)
    names = set(insp.get_table_names())
    assert not ({"vlp_releases", "vlp_release_events"} & names)
    assert {"model_releases", "runs", "tasks"} <= names
    with engine.connect() as conn:
        assert conn.execute(text("SELECT COUNT(*) FROM model_releases")).scalar() == 1
        assert conn.execute(text("SELECT version_num FROM alembic_version")).scalar() == "b0007_release_sample_models"
    engine.dispose()


def test_vlp_migration_is_linear_single_head():
    """迁移链单 head（feature/vlp-integration 基线）：b0008_vlp_releases 直接后继 b0007；两链汇合须加合并迁移
    （见 b0008_vlp_releases 模块 docstring 与 ADR 0021）。"""
    from alembic.script import ScriptDirectory

    cfg = _alembic_cfg("sqlite://")
    script = ScriptDirectory.from_config(cfg)
    heads = script.get_heads()
    assert heads == ["b0008_vlp_releases"]
    rev = script.get_revision("b0008_vlp_releases")
    assert rev.down_revision == "b0007_release_sample_models"
