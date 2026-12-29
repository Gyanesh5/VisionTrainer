"""同步消费端状态（spec §8）与目录纯函数（spec §6）——走真实 VlpClient + 替身推理端。

与 vrtoolkit kit/sync.py 的 SyncState 用例同口径，但吃的是 wire 形状（基线页 / 变化页 / 游标按契约 Schema 校验）。
"""

from __future__ import annotations

import httpx
import pytest

from visiontrainer.vlp import catalog, discovery
from visiontrainer.vlp.assets import fetch, is_saved
from visiontrainer.vlp.client import VlpClient, VlpTransportError
from visiontrainer.vlp.errors import VlpError
from visiontrainer.vlp.sync import AccessRevoked, CursorMismatch, SyncError, SyncState
from vlp_helpers import CONTRACT_ROOT, FakeProducer, assert_contract, example

BASE = "https://site-a.example"


def state(producer: FakeProducer, *, task_ids=("task-a",), caller="trainer-main") -> tuple[SyncState, VlpClient]:
    c = VlpClient(BASE, transport=producer.transport())
    return SyncState(instance_id=producer.instance_id, caller=caller, task_ids=set(task_ids)), c


def page_texts(producer: FakeProducer):
    return [p for p, _ in producer.calls]


# ---------------------------------------------------------------- §8.1 基线与增量衔接


def test_baseline_then_catch_up_yields_one_entry_per_observation():
    p = FakeProducer()
    for i in range(5):
        p.upsert(f"obs-{i}")
    st, c = state(p)
    assert st.checkpoint is None
    assert st.catch_up(c) is True  # 首次：建基线
    assert set(st.index) == {f"obs-{i}" for i in range(5)}
    assert st.cursor["instance_id"] == "site-a" and st.cursor["position"] == "opq:seq:5"
    # 基线之后到达的记录经增量获得；重读基线期间的条目幂等
    p.upsert("obs-late")
    assert st.catch_up(c) is False
    assert set(st.index) == {f"obs-{i}" for i in range(5)} | {"obs-late"}
    assert len(st.index) == 6


def test_baseline_and_changes_pages_are_contract_shaped():
    p = FakeProducer()
    p.upsert("a")
    p.feedback_event("fb-1", "a", 1)
    p.delete("ghost")
    st, c = state(p)
    st.build_baseline(c, task_ids={"task-a"})
    st.catch_up(c)
    assert "/v1/sync/baseline" in page_texts(p) and "/v1/sync/changes" in page_texts(p)
    # 直接取一页基线 / 一页变化按 Schema 校验
    page = c.sync_baseline(task_ids=["task-a"])
    assert_contract(page, "page.schema.json")
    assert "change_start" in page
    changes = c.sync_changes(st.cursor)
    assert_contract(changes, "changes.schema.json")


def test_late_arrival_during_baseline_paging_is_not_lost():
    """记录先到（采集时间更早）但写入晚于已读页：完成基线并追到该记录所在的增量位置后恰一条。"""
    p = FakeProducer()
    for i in range(3):
        p.upsert(f"obs-{i}", seq_captured="2026-12-28T10:00:00+08:00")
    st, c = state(p)
    st.build_baseline(c, task_ids={"task-a"})
    # 基线分页期间写入一条采集时间早于已读页末条的记录
    p.upsert("obs-early", seq_captured="2026-12-28T09:00:00+08:00")
    st.catch_up(c)
    assert list(st.index).count("obs-early") == 1 and "obs-early" in st.index


def test_widen_scope_reads_all_pages_of_new_tasks_and_keeps_old_progress():
    """扩大范围：乙 1001 条跨页取全，不被旧进度跳过；甲既有条目保留。"""
    p = FakeProducer()
    p.upsert("a-1")
    st, c = state(p)
    st.build_baseline(c, task_ids={"task-a"}, page_size=2)
    for i in range(1001):
        p.upsert(f"b-{i:04d}", task="task-b")
    st.widen_scope(c, new_tasks={"task-b"}, page_size=500)
    assert st.task_ids == {"task-a", "task-b"}
    assert sum(1 for oid in st.index if oid.startswith("b-")) == 1001
    assert "a-1" in st.index
    assert set(st.cursor["query"]["task_ids"]) == {"task-a", "task-b"}
    assert st.catch_up(c) is False  # 新范围游标可用


def test_widen_scope_interruption_leaves_scope_and_index_untouched_and_retryable():
    """翻页中断：范围与索引原样保留（可直接重试）；重试后新增任务历史取全。"""
    p = FakeProducer()
    p.upsert("a-1")
    st, c = state(p)
    st.build_baseline(c, task_ids={"task-a"})
    for i in range(5):
        p.upsert(f"b-{i}", task="task-b")
    real = p.handle

    def flaky(request):
        wants_b = any(v == "task-b" for k, v in request.url.params.multi_items() if k == "task_ids")
        if "/v1/sync/baseline" in request.url.path and wants_b and request.url.params.get("position"):
            raise httpx.ReadTimeout("slow", request=request)  # 新范围的第二页起断线
        return real(request)

    with VlpClient(BASE, transport=httpx.MockTransport(flaky)) as c2:
        with pytest.raises(VlpTransportError):
            st.widen_scope(c2, new_tasks={"task-b"}, page_size=2)
    assert st.task_ids == {"task-a"} and set(st.index) == {"a-1"}  # 未发布半成品范围
    st.widen_scope(c, new_tasks={"task-b"}, page_size=2)  # 直接重试
    assert st.task_ids == {"task-a", "task-b"} and len(st.index) == 6
    assert st.catch_up(c) is False


# ---------------------------------------------------------------- §8.2 重放与进度


def test_replay_is_idempotent_and_persist_gates_checkpoint():
    p = FakeProducer()
    st, c = state(p)
    st.build_baseline(c, task_ids={"task-a"})  # 空目录建基线：起点 seq:0
    p.upsert("a")
    p.upsert("b")
    page = c.sync_changes(st.cursor, page_size=10)
    assert_contract(page, "changes.schema.json")
    st.apply_changes_page(page, persist=False)
    assert set(st.index) == {"a", "b"} and st.cursor["position"] == "opq:seq:0"  # 未持久化不推进
    st.apply_changes_page(page)   # 同页重放：不重复
    st.apply_changes_page(page)
    assert len(st.index) == 2
    # 终页 next=null：位置编码为讨论稿、消费方当不透明串，检查点停在本页起点（登记于 docs/vlp-deviations.md）
    assert st.cursor["position"] == "opq:seq:0"


def test_old_page_does_not_overwrite_newer_state_and_tombstones_hold():
    p = FakeProducer()
    st, c = state(p)
    st.build_baseline(c, task_ids={"task-a"})
    p.upsert("a")          # seq 0
    p.upsert("a")          # seq 1：更新的 upsert
    newer = c.sync_changes({**st.cursor, "position": "opq:seq:1"}, page_size=10)
    st.apply_changes_page(newer)
    seq_after_new = st._seq_of["a"]
    older = c.sync_changes({**st.cursor, "position": "opq:seq:0"}, page_size=10)
    st.apply_changes_page(older)
    assert st._seq_of["a"] == seq_after_new  # 旧页后到不倒退
    # 删除后更早的 upsert 后到不得复活
    p.delete("a")          # seq 2
    st.catch_up(c)
    assert "a" not in st.index
    st.apply_changes_page(older)
    assert "a" not in st.index
    p.upsert("a")          # seq 3：真实的重录，重新出现（§8.3）
    st.catch_up(c)
    assert "a" in st.index


def test_checkpoint_and_pending_downloads_are_independent():
    p = FakeProducer()
    p.upsert("a")
    st, c = state(p)
    st.build_baseline(c, task_ids={"task-a"})
    st.enqueue_download("res-a")
    st.catch_up(c)
    assert st.cursor["position"] == "opq:seq:1" and st.pending_downloads == {"res-a"}  # 目录进度 ≠ 图片可用
    data = b"\x89PNG" + b"\x00" * 8
    p.make_available("res-a", data)
    result = fetch(c, p.resources["res-a"])
    assert is_saved(result, wanted="full")
    st.mark_saved("res-a", result.data)
    assert not st.pending_downloads and st.has_asset("res-a") and st.read_local("res-a") == data


def test_malformed_change_pages_are_rejected_not_guessed():
    st = SyncState(instance_id="site-a", caller="x", task_ids={"task-a"})
    for bad in ({"changes": [{"seq": 0, "op": "upsert"}], "next": None, "has_more": False},
                {"changes": [{"op": "upsert", "observation": {}}], "next": None, "has_more": False},
                {"changes": [{"seq": 0, "op": "teleport", "observation": {}}], "next": None, "has_more": False},
                {"next": None, "has_more": False}):
        with pytest.raises(SyncError):
            st.apply_changes_page(bad)


# ---------------------------------------------------------------- §8.3 失效与移出


def test_resource_expired_keeps_observation_and_local_copy():
    p = FakeProducer()
    p.upsert("a")
    data = b"\x89PNG" + b"\x00" * 8
    p.make_available("res-a", data)
    st, c = state(p)
    st.build_baseline(c, task_ids={"task-a"})
    st.mark_saved("res-a", data)
    p.resource_expired("a")
    st.catch_up(c)
    assert "a" in st.index and st.index["a"]["resources"][0]["status"] == "expired"
    assert st.has_asset("res-a")  # 远端清理 MUST NOT 删除训练端独立持有的原图（§8.3 / §7.4）
    assert fetch(c, p.resources["res-a"]).status == "expired"


def test_moved_out_and_delete_are_tombstones_and_do_not_affect_other_source():
    p = FakeProducer()
    p.upsert("shared-name")
    p.delete("shared-name")
    p.upsert("shared-name", task="task-b")
    p.log.append({"seq": len(p.log), "op": "moved_out", "target": {"observation_id": "shared-name", "task_id": "task-b"}})
    st, c = state(p)
    st.build_baseline(c, task_ids={"task-a", "task-b"})
    st.catch_up(c)
    assert "shared-name" not in st.index
    # 另一来源的同名记录不受影响（身份由（来源实例, observation_id）承担）
    other = FakeProducer(instance_id="site-b")
    other.upsert("shared-name")
    st_b, c_b = state(other)
    st_b.build_baseline(c_b, task_ids={"task-a"})
    assert "shared-name" in st_b.index
    merged = catalog.merge_indexes([catalog.build_index([{"items": list(st.index.values())}], instance_id="site-a"),
                                    catalog.build_index([{"items": list(st_b.index.values())}], instance_id="site-b")])
    assert set(merged) == {("site-b", "shared-name")}


# ---------------------------------------------------------------- §8.4 游标边界与恢复


def test_cursor_invalid_rebuilds_and_reports_gap():
    p = FakeProducer()
    for i in range(4):
        p.upsert(f"o{i}")
    st, c = state(p)
    st.build_baseline(c, task_ids={"task-a"})
    old_pos = st.cursor["position"]
    # 离线期间积压 10 条并被清理，保留期只留最近 2 条
    for i in range(10):
        p.upsert(f"n{i}")
    p.trim_to(2)
    st.catch_up(c)
    assert st.last_gap == (old_pos, f"opq:seq:{p.earliest()}")
    assert set(st.index) >= {"o0", "o3"}  # 重建：当前可见目录全量回来
    assert st.catch_up(c) is False  # 新游标可用


def test_cursor_from_other_source_or_scope_is_rejected_before_request():
    p = FakeProducer()
    st, c = state(p)
    st.build_baseline(c, task_ids={"task-a"})
    st.cursor = {**st.cursor, "instance_id": "site-zzz"}
    with pytest.raises(CursorMismatch):
        st.catch_up(c)
    st.cursor = {**st.cursor, "instance_id": "site-a", "query": {"task_ids": ["task-b"]}}
    with pytest.raises(CursorMismatch):
        st.catch_up(c)  # 游标查询与当前范围不一致：须为新增范围建基线，MUST NOT 沿用


def test_server_side_cursor_rejection_is_surfaced_not_swallowed():
    """签发给其他调用方的游标 MUST NOT 被接受（§4.2）：服务方 409 cursor_invalid，客户端原样上抛、不当成追平。"""
    p = FakeProducer()
    st, c = state(p, caller="trainer-main")
    st.build_baseline(c, task_ids={"task-a"})
    with pytest.raises(VlpError) as pi:
        c.sync_changes({**st.cursor, "caller": "someone-else"})
    assert pi.value.code == "cursor_invalid" and pi.value.http_status == 409
    assert pi.value.recoverable_from == "opq:seq:0"


# ---------------------------------------------------------------- §8.5 反馈


def test_feedback_max_revision_cancel_not_restored_by_old_page():
    p = FakeProducer(feedback=True)
    p.upsert("a")
    st, c = state(p)
    st.build_baseline(c, task_ids={"task-a"})  # 基线在反馈之前：反馈经增量到达
    p.feedback_event("fb-1", "a", 1)
    p.feedback_event("fb-1", "a", 2, state="cancelled")
    st.catch_up(c)
    assert st.feedback["fb-1"]["revision"] == 2 and st.feedback["fb-1"]["state"] == "cancelled"
    assert st.feedback["fb-1"]["_instance_id"] == "site-a"  # 打来源标签：两站同 feedback_id 互不覆盖
    early = c.sync_changes({**st.cursor, "position": "opq:seq:1"}, page_size=10)
    st.apply_changes_page(early)  # 旧页后到
    assert st.feedback["fb-1"]["state"] == "cancelled"  # MUST NOT 恢复已取消的反馈
    assert "captures" not in st.index["a"]  # 反馈不触碰预测


def test_feedback_ownership_mismatch_is_rejected_and_recorded():
    p = FakeProducer()
    p.upsert("a")
    st, c = state(p)
    st.build_baseline(c, task_ids={"task-a"})
    st.apply_changes_page({"changes": [
        {"seq": 0, "op": "feedback", "feedback": {"feedback_id": "fb-x", "observation_id": "a", "task_id": "task-b", "producer": "p",
                                                  "type": "t", "revision": 1, "state": "active", "occurred_at": "2026-12-28T08:00:05+08:00"}},
        {"seq": 1, "op": "feedback", "feedback": {"feedback_id": "fb-y", "observation_id": "a", "task_id": "task-a", "producer": "p",
                                                  "type": "t", "revision": 1, "state": "active", "occurred_at": "2026-12-28T08:00:05+08:00"}},
    ], "next": None, "has_more": False})
    p.upsert("b", task="task-b")
    st.apply_changes_page({"changes": [{"seq": 2, "op": "feedback", "feedback": {
        "feedback_id": "fb-z", "observation_id": "b", "task_id": "task-a", "producer": "p", "type": "t", "revision": 1,
        "state": "active", "occurred_at": "2026-12-28T08:00:05+08:00"}}], "next": None, "has_more": False})
    assert ("fb-x", "task_mismatch") in st.rejected_feedback
    assert "fb-y" in st.feedback


# ---------------------------------------------------------------- §4.2 / §8.5 三种中断


def test_revoked_isolates_and_stops_but_keeps_assets_unreachable_does_not():
    p = FakeProducer()
    p.upsert("a")
    p.upsert("b")
    st, c = state(p)
    st.build_baseline(c, task_ids={"task-a"})
    st.mark_saved("res-a", b"held")
    st.enqueue_download("res-b")
    st.on_unreachable()
    assert not st.cache_isolated and st.remote_enabled and st.pending_downloads == {"res-b"}  # 断网 ≠ 撤权
    assert st.read_local("res-a") == b"held"  # 离线仍可读本地副本
    st.on_reachable()
    st.on_revoked()
    assert st.cache_isolated and not st.remote_enabled and not st.pending_downloads  # 停重试、隔离缓存
    assert st.has_asset("res-a")  # 已独立取得的资产保留（本地治理）
    with pytest.raises(AccessRevoked):
        st.catch_up(c)
    st.on_grant_expired()
    assert not st.remote_enabled


# ---------------------------------------------------------------- §6 目录纯函数


def multi_capture():
    import json

    case = json.loads((CONTRACT_ROOT / "examples" / "catalog" / "observation_multi_capture.positive.json").read_text(encoding="utf-8"))
    return {k: v for k, v in case.items() if not k.startswith("$")}


def test_trace_crop_to_parent_with_scaling_on_contract_example():
    obs = multi_capture()
    assert_contract(obs, "observation.schema.json")
    crops = catalog.resources_of_kind(obs, "crop")
    assert crops, "契约多拍样例应含裁剪图"
    tr = catalog.trace(obs, crops[0]["resource_id"])
    assert tr.parent["resource_id"] == crops[0]["parent_resource_id"]
    assert tr.capture and tr.predictions is not None
    x, y = tr.to_parent((0, 0))
    assert (x, y) == (tr.region["x"], tr.region["y"])
    # 含缩放：裁剪图像素 ≠ 区域尺寸时按比例放大，不只平移
    tr2 = catalog.trace(obs, crops[0]["resource_id"])
    if tr2.crop["width"] != tr2.region["width"]:
        assert tr2.to_parent((tr2.crop["width"], 0))[0] == tr2.region["x"] + tr2.region["width"]


def test_trace_rejects_non_crop_and_missing_parent():
    obs = multi_capture()
    full = catalog.resources_of_kind(obs, "full")[0]
    with pytest.raises(catalog.CatalogError):
        catalog.trace(obs, full["resource_id"])
    with pytest.raises(catalog.CatalogError):
        catalog.trace(obs, "nope")
    orphan = {**obs, "resources": [{"resource_id": "c", "task_id": "t", "observation_id": "o", "kind": "crop", "status": "available",
                                    "width": 1, "height": 1, "format": "image/png", "size_bytes": 1, "sha256": "0" * 64, "version": "v1",
                                    "parent_resource_id": "gone", "crop_region": {"x": 0, "y": 0, "width": 1, "height": 1}}]}
    with pytest.raises(catalog.CatalogError):
        catalog.trace(orphan, "c")


def test_legacy_record_keeps_per_capture_missing_and_never_auto_labels():
    legacy = example("observation_legacy_missing.positive.json")[0]
    assert catalog.captures(legacy) == [] and legacy["per_capture"] == "missing"
    assert catalog.final_decision(legacy)["outcome"] == "ng"  # 整轮判定单独取得
    assert catalog.auto_labels(legacy) == [] and catalog.auto_labels(multi_capture()) == []
    for rel in ("observation_no_detection.positive.json", "observation_not_run.positive.json", "observation_failed.positive.json",
                "observation_pending.positive.json"):
        obs = example(rel)[0]
        assert catalog.auto_labels(obs) == []  # 四态都不自动成标签；成功零检出不是负样本
        assert catalog.readable_images(obs)  # 任一状态下图片可读
    assert catalog.prediction_statuses(multi_capture()) <= catalog.PREDICTION_STATES


def test_build_index_is_idempotent_by_instance_and_observation():
    page = {"items": [{"observation_id": "o1", "task_id": "task-a"}, {"observation_id": "o2", "task_id": "task-a"}]}
    idx = catalog.build_index([page, page, {"items": [{"observation_id": "o1", "task_id": "task-a", "context": {"model_version_id": "mv-2"}}]}], instance_id="site-a")
    assert set(idx) == {("site-a", "o1"), ("site-a", "o2")} and idx[("site-a", "o1")]["context"]["model_version_id"] == "mv-2"
    # 契约两站同名任务：身份由（实例, observation_id）承担，帧号复用不碰撞
    pages_site_a = json_pages("pages_two_sites_same_task.json")
    idx_a = catalog.build_index(pages_site_a, instance_id="site-a")
    assert len(idx_a) == 3  # 遍历全部页的唯一观测数 == 统计（spec §6.1）
    frame_1 = [oid for (_, oid), o in idx_a.items() if o.get("frame_no") == 1]
    assert frame_1 == ["obs-a-0001", "obs-a-0003"]  # 相机重启复用帧号：标识不同、不碰撞


def json_pages(rel):
    import json

    case = json.loads((CONTRACT_ROOT / "examples" / "catalog" / rel).read_text(encoding="utf-8"))
    return case["pages"]


def test_merge_feedback_report_keeps_max_revision_and_ownership():
    obs = {"observation_id": "a", "task_id": "task-a", "feedback": []}
    f1 = {"feedback_id": "f", "observation_id": "a", "task_id": "task-a", "producer": "p", "type": "t", "revision": 2, "state": "cancelled", "occurred_at": "x"}
    f0 = {**f1, "revision": 1, "state": "active"}
    out, why = catalog.merge_feedback_report(obs, f1)
    assert why is None and out["feedback"] == [f1]
    out, why = catalog.merge_feedback_report(out, f0)
    assert why is None and out["feedback"] == [f1]  # 旧修订不恢复
    out, why = catalog.merge_feedback_report(obs, {**f0, "task_id": "task-b"})
    assert why == "task_mismatch" and out is obs


def test_feedback_capability_absent_is_not_error():
    server = example("discovery_producer.positive.json")[0]
    server = {**server, "capabilities": {k: v for k, v in server["capabilities"].items() if k != "feedback"}}
    result = discovery.negotiate(registered=None, server=server)
    assert result.ok and "feedback" not in server["capabilities"]  # 未声明反馈：继续浏览，不推断现场无异常


def test_object_cursor_replay_and_invalid_bindings():
    p = FakeProducer()
    st, c = state(p)
    st.catch_up(c)
    nxt = {**st.cursor, "position": "opaque"}
    for patch in ({"instance_id": "other"}, {"caller": "other"}, {"query": {}}, {"scope": {}}):
        with pytest.raises(CursorMismatch):
            st.apply_changes_page({"changes": [], "has_more": True, "next": {**nxt, **patch}})
    assert st.checkpoint == "opq:seq:0"
    st.apply_changes_page({"changes": [], "has_more": True, "next": nxt})
    assert st.cursor == nxt
    c.sync_changes = lambda *a, **kw: {"changes": [], "has_more": True, "next": nxt}
    with pytest.raises(SyncError, match="未前进"):
        st.catch_up(c)


def test_narrowing_never_sends_empty_selection_as_whole_site():
    p = FakeProducer()
    p.upsert("a")
    p.upsert("b", task="task-b")
    st, c = state(p, task_ids=("task-a", "task-b"))
    st.catch_up(c)
    del p.tasks["task-b"]
    st.rebuild_baseline(c, recoverable_from="edge", old_position=st.checkpoint)
    assert set(st.index) == {"a"} and st.narrowed_out == {"task-b"}
    assert not st.catch_up(c)
    p.tasks.clear()
    with pytest.raises(AccessRevoked):
        st.rebuild_baseline(c, recoverable_from="edge", old_position=st.checkpoint)
    assert page_texts(p)[-1] == "/v1/tasks"
    assert not st.index and st.cache_isolated
