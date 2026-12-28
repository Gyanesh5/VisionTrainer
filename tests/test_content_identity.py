"""资产内容身份与来源分离（openspec redesign 2.1/2.2 布局无关纯函数）。

design.md:52——仅用文件名去重会合并不同图片；仅按内容合并会丢来源。
本模块只做决策逻辑（内容哈希 → 身份；来源逐次登记；引用解除只减计数不删共享文件），
不落盘、不建表：资产表结构待裁决，先把可验证的规则定下来。
"""

from __future__ import annotations

import pytest

from visiontrainer.datasets.content import (
    ContentLedger,
    Origin,
    content_digest,
    decide_imports,
)


def _img(tmp_path, name: str, payload: bytes, subdir: str = ""):
    d = tmp_path / subdir if subdir else tmp_path
    d.mkdir(parents=True, exist_ok=True)
    p = d / name
    p.write_bytes(payload)
    return p


# ---------------------------------------------------------------- 内容身份

def test_digest_is_content_only_not_name(tmp_path):
    a = _img(tmp_path, "a.png", b"\x89PNG" + b"1" * 64)
    b = _img(tmp_path, "b.png", b"\x89PNG" + b"1" * 64)  # 异名同内容
    c = _img(tmp_path, "a.png", b"\x89PNG" + b"2" * 64, "other")  # 同名异内容
    assert content_digest(a) == content_digest(b)
    assert content_digest(a) != content_digest(c)
    assert len(content_digest(a)) == 64  # sha256 hex


def test_digest_of_missing_file_is_none(tmp_path):
    assert content_digest(tmp_path / "nope.png") is None


# ---------------------------------------------------------------- 同名异图 / 异站同图

def test_same_name_different_content_stays_separate(tmp_path):
    """同名异图：两站各有 `part.png` 但内容不同 → 两个身份，互不覆盖。"""
    p1 = _img(tmp_path, "part.png", b"\x89PNG" + b"A" * 64, "station1")
    p2 = _img(tmp_path, "part.png", b"\x89PNG" + b"B" * 64, "station2")
    ledger = ContentLedger()
    plan = decide_imports([p1, p2], ledger=ledger, source_batch="batch-1")
    assert len(plan.identities) == 2
    assert plan.identities[0].digest != plan.identities[1].digest
    assert all(not i.reused for i in plan.identities)


def test_same_content_from_two_origins_shares_one_file_keeps_both_sources(tmp_path):
    """异站同图：两站同一字节 → 共用一份身份，两个出处都可查。"""
    p1 = _img(tmp_path, "x.png", b"\x89PNG" + b"S" * 64, "station1")
    p2 = _img(tmp_path, "y.png", b"\x89PNG" + b"S" * 64, "station2")  # 名字不同也同内容
    ledger = ContentLedger()
    plan = decide_imports([p1, p2], ledger=ledger, source_batch="batch-1")
    assert len(plan.identities) == 1
    ident = plan.identities[0]
    assert ident.digest == content_digest(p1)
    assert {o.path for o in ident.origins} == {p1, p2}
    # 第二次登记同内容：先 commit 首批（复制完成才复用），再规划 → reused，来源仍追加
    ledger.commit(plan)
    plan2 = decide_imports([p1], ledger=ledger, source_batch="batch-2")
    assert plan2.identities[0].reused is True
    ledger.commit(plan2)
    assert len(ledger.origins(ident.digest)) == 3
    assert {o.batch for o in ledger.origins(ident.digest)} == {"batch-1", "batch-2"}


# ---------------------------------------------------------------- 引用保护（2.2）

def test_unreferencing_one_project_keeps_shared_content_for_other(tmp_path):
    """两个视觉任务引用同一资产：解除一个后另一个仍可读；引用归零才允许删除，且删的是账不是源文件。"""
    p = _img(tmp_path, "shared.png", b"\x89PNG" + b"Z" * 64)
    ledger = ContentLedger()
    plan = decide_imports([p], ledger=ledger, source_batch="b")
    ledger.commit(plan)
    digest = plan.identities[0].digest
    ledger.reference(digest, "vision_task", 1)
    ledger.reference(digest, "vision_task", 2)
    assert ledger.ref_count(digest) == 2
    assert ledger.unreference(digest, "vision_task", 1) is False  # 还有引用：不可删
    assert ledger.is_readable_by(digest, "vision_task", 2)
    assert ledger.unreference(digest, "vision_task", 2) is True  # 归零：可删
    assert not ledger.is_readable_by(digest, "vision_task", 2)
    assert p.exists()  # 账面归零不动源文件（删除是调用方的显式动作）


def test_unreference_unknown_is_noop(tmp_path):
    ledger = ContentLedger()
    assert ledger.unreference("deadbeef", "vision_task", 1) is False
    assert ledger.ref_count("deadbeef") == 0


# ---------------------------------------------------------------- 中断重试（3.1 重复登记）

def test_retry_after_interruption_does_not_double_register(tmp_path):
    """同一批中断后重试：已完成项不重复登记（来源按 (batch, path) 幂等）。"""
    p = _img(tmp_path, "k.png", b"\x89PNG" + b"K" * 64)
    ledger = ContentLedger()
    ledger.commit(decide_imports([p], ledger=ledger, source_batch="batch-1"))
    ledger.commit(decide_imports([p], ledger=ledger, source_batch="batch-1"))  # 重试
    origins = ledger.origins(content_digest(p))
    assert len(origins) == 1, "同批次同路径重试应幂等，不重复登记来源"
    assert origins[0].batch == "batch-1"


def test_unreadable_file_goes_to_conflicts_not_identities(tmp_path):
    """无法核实的文件进冲突清单，不进身份（3.1：无法核实的列入冲突清单）。"""
    good = _img(tmp_path, "g.png", b"\x89PNG" + b"G" * 64)
    bad = tmp_path / "sub" / "bad.png"  # 目录不存在 → 读不到
    ledger = ContentLedger()
    plan = decide_imports([good, bad], ledger=ledger, source_batch="b")
    assert len(plan.identities) == 1 and plan.identities[0].digest == content_digest(good)
    assert [c.path for c in plan.conflicts] == [bad]
    assert "无法读取" in plan.conflicts[0].reason


# ---------------------------------------------------------------- 规划 ≠ 落账（协调者 2026-12-28 复核）
#
# 缺口：decide_imports 规划时即 register，于是「账上有、盘上没有」——若规划后复制中断，
# 重试看到 known()=True 误判 reused 不复制，文件永远不落盘。规则改为：
# 规划只算不登记；复制校验完成后 commit(plan) 才登记；known() 只反映已提交身份。

def test_plan_alone_does_not_mark_known_retry_after_failed_copy_is_not_reused(tmp_path):
    """规划后复制失败（未 commit）→ 重试 reused 必须为 False（否则永不复制）。"""
    p = _img(tmp_path, "a.png", b"\x89PNG" + b"A" * 64)
    ledger = ContentLedger()
    plan1 = decide_imports([p], ledger=ledger, source_batch="b1")
    assert plan1.identities[0].reused is False
    assert ledger.known(plan1.identities[0].digest) is False, "仅规划不得登记入账"
    plan2 = decide_imports([p], ledger=ledger, source_batch="b1")  # 复制未发生，重试
    assert plan2.identities[0].reused is False, "未复制的身份重试不得误报 reused"
    # 复制校验完成后提交：此后才是真复用
    ledger.commit(plan1)
    plan3 = decide_imports([p], ledger=ledger, source_batch="b1")
    assert plan3.identities[0].reused is True
    assert ledger.known(plan1.identities[0].digest) is True


def test_commit_registers_origins_idempotently(tmp_path):
    """commit 登记 (batch, path) 来源且幂等：重复 commit 不重复登记。"""
    p = _img(tmp_path, "k.png", b"\x89PNG" + b"K" * 64)
    ledger = ContentLedger()
    plan = decide_imports([p], ledger=ledger, source_batch="batch-1")
    ledger.commit(plan)
    ledger.commit(plan)  # 重试场景的重复提交
    origins = ledger.origins(content_digest(p))
    assert len(origins) == 1 and origins[0].batch == "batch-1"


def test_same_path_twice_in_one_batch_registers_once(tmp_path):
    """同批内重复路径：来源 (batch, path) 只登记一次，origins 不重复。"""
    p = _img(tmp_path, "d.png", b"\x89PNG" + b"D" * 64)
    ledger = ContentLedger()
    plan = decide_imports([p, p], ledger=ledger, source_batch="b1")
    assert len(plan.identities) == 1
    assert plan.identities[0].origins == [Origin(batch="b1", path=p)]
    ledger.commit(plan)
    assert len(ledger.origins(plan.identities[0].digest)) == 1


def test_same_path_different_batches_keeps_both_origins(tmp_path):
    """同一路径跨批次仍各记一条来源（重试幂等只约束同 batch）。"""
    p = _img(tmp_path, "x.png", b"\x89PNG" + b"X" * 64)
    ledger = ContentLedger()
    ledger.commit(decide_imports([p], ledger=ledger, source_batch="b1"))
    ledger.commit(decide_imports([p], ledger=ledger, source_batch="b2"))
    assert {o.batch for o in ledger.origins(content_digest(p))} == {"b1", "b2"}


@pytest.mark.parametrize("payload", [b"", b"\x00"])
def test_digest_stable_across_processes(tmp_path, payload):
    """内容身份跨进程稳定（sha256，非内置 hash）——对照 test_m6_audit 的 hash() 教训。"""
    p = _img(tmp_path, "t.bin", payload)
    h = content_digest(p)
    import hashlib
    assert h == hashlib.sha256(payload).hexdigest()
