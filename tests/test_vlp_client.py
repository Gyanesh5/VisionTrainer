"""消费端 HTTP 客户端（契约 catalog / assets / sync / discovery；spec §4.3 传输保护、§5 协商、§7 错误码）。

替身推理端经 ``httpx.MockTransport`` 回 wire 形状响应；每个 2xx 响应都按契约 Schema 校验，错误体按
error.schema.json 校验——证明客户端消费的形状与契约一致。
"""

from __future__ import annotations

import logging

import httpx
import pytest

from visiontrainer.vlp import discovery
from visiontrainer.vlp.assets import AssetError, FetchResult, assemble, fetch, fetch_batch, is_saved, retry_ids, satisfies
from visiontrainer.vlp.client import (ResourceBytes, VlpClient, VlpConfigError, VlpProtocolError, VlpTransportError,
                                      normalize_base_url)
from visiontrainer.vlp.errors import VlpError
from vlp_helpers import FakeProducer, assert_contract, sha256

BASE = "https://site-a.example"


def client_for(producer: FakeProducer, **kw) -> VlpClient:
    return VlpClient(BASE, transport=producer.transport(), **kw)


# ---------------------------------------------------------------- 传输保护（§4.3 已裁决：强制 HTTPS + 校验服务端）


@pytest.mark.parametrize("bad", ["http://site-a.example", "HTTP://site-a.example", "site-a.example", " https://", "", "   ", "ftp://x"])
def test_plain_or_non_https_base_is_rejected_before_any_request(bad):
    """非 HTTPS 基址直接拒绝，不发请求、不降级为明文。"""
    producer = FakeProducer()
    with pytest.raises(VlpConfigError):
        VlpClient(bad, transport=producer.transport())
    assert producer.calls == []


def test_normalize_base_url_strips_trailing_slash():
    assert normalize_base_url("https://site-a.example/") == "https://site-a.example"
    assert normalize_base_url("  https://10.0.0.7:8443 ") == "https://10.0.0.7:8443"


def test_client_always_verifies_server_identity():
    """verify 只有 True 或信任根文件两种取值；没有关闭开关；不跟随重定向（防降级）。"""
    c = VlpClient(BASE, transport=httpx.MockTransport(lambda r: httpx.Response(200, json={})))
    assert c.verify is True
    assert c._client.follow_redirects is False
    with pytest.raises(TypeError):
        VlpClient(BASE, verify=False)  # type: ignore[call-arg] — 不存在该参数


def test_redirects_are_not_followed():
    """对端 3xx 到明文地址：客户端不跟随，按协议错误报告。"""
    seen = []

    def handler(request):
        seen.append(str(request.url))
        return httpx.Response(302, headers={"Location": "http://evil.example/v1/discovery"})

    with VlpClient(BASE, transport=httpx.MockTransport(handler)) as c:
        with pytest.raises(VlpProtocolError):
            c.discover()
    assert seen == [f"{BASE}/v1/discovery"]


def test_ca_file_is_the_only_way_to_trust_a_private_root(tmp_path):
    ca = tmp_path / "site-ca.pem"
    ca.write_text("-----BEGIN CERTIFICATE-----\nabc\n-----END CERTIFICATE-----\n")
    c = VlpClient(BASE, ca_file=str(ca), transport=httpx.MockTransport(lambda r: httpx.Response(200, json={})))
    assert c.verify == str(ca)


# ---------------------------------------------------------------- 发现与协商


def test_discover_and_negotiate_happy_path():
    producer = FakeProducer()
    with client_for(producer) as c:
        doc = c.discover()
        assert_contract(doc, "discovery.schema.json")
        assert discovery.validate_discovery(doc) == []
        result = discovery.negotiate(registered={"instance_id": "site-a"}, server=doc)
        assert result.ok and result.resume_enabled and result.common_versions == ["1.0"]
    assert producer.calls[0][0] == "/v1/discovery"


def test_identity_change_stops_before_any_catalog_call():
    """同址换站：消费方报告身份变化、停止自动同步——不发起任何目录 / 同步请求。"""
    producer = FakeProducer(instance_id="site-b")
    with client_for(producer) as c:
        doc = c.discover()
        result = discovery.negotiate(registered={"instance_id": "site-a"}, server=doc)
        assert result.outcome == "identity_changed" and result.old_checkpoint_reusable is False
        if result.ok:
            c.list_tasks()
    assert [p for p, _ in producer.calls] == ["/v1/discovery"]


def test_version_mismatch_blocks_legacy_fallback():
    """无共同版本：报告协议不兼容；客户端没有 ALP 导出 / 回写 / 拉包方法可被调用。"""
    def handler(request):
        return httpx.Response(200, json={"instance_id": "site-legacy", "role": "producer", "protocol_versions": ["1.1"],
                                         "capabilities": {"catalog": {}, "assets": {}, "sync": {}}})

    with VlpClient(BASE, transport=httpx.MockTransport(handler)) as c:
        result = discovery.negotiate(registered=None, server=c.discover())
    assert result.outcome == "version_mismatch" and result.legacy_alp_interfaces_called is False
    for legacy in ("export", "writeback", "pull_bundle", "sample_state"):
        assert not hasattr(c, legacy)


# ---------------------------------------------------------------- 目录


def test_catalog_endpoints_consume_contract_shapes():
    producer = FakeProducer()
    producer.upsert("obs-2")
    producer.upsert("obs-1")
    with client_for(producer) as c:
        tasks = c.list_tasks()
        assert {t["task_id"] for t in tasks} == {"task-a", "task-b"}
        assert_contract(c.stats(task_ids=["task-a"]), "page.schema.json", subschema="#/$defs/stats")
        page = c.list_observations(task_ids=["task-a"], captured_between=("2026-12-01T00:00:00+08:00", "2026-12-31T00:00:00+08:00"),
                                   model_version_id="mv-defect-v3", position=None, page_size=50)
        assert_contract(page, "page.schema.json")
        assert "change_start" not in page  # 目录分页不带增量起点
    paths = [p for p, _ in producer.calls]
    assert paths == ["/v1/tasks", "/v1/observations/stats", "/v1/observations"]
    sent = producer.calls[2][1]
    assert sent["task_ids"] == ["task-a"] and sent["page_size"] == ["50"]
    assert sent["captured_between[start]"] == ["2026-12-01T00:00:00+08:00"]  # deepObject
    assert sent["captured_between[end]"] == ["2026-12-31T00:00:00+08:00"]
    assert sent["model_version_id"] == ["mv-defect-v3"] and "position" not in sent
    assert producer.calls[1][1]["task_ids"] == ["task-a"]  # stats 同条件


def test_page_size_bounds_enforced_locally():
    producer = FakeProducer()
    with client_for(producer) as c:
        for bad in (0, 1001):
            with pytest.raises(VlpConfigError):
                c.list_observations(page_size=bad)
    assert producer.calls == []


# ---------------------------------------------------------------- 资源


def test_fetch_resource_verifies_length_and_digest():
    producer = FakeProducer()
    producer.upsert("o1")
    data = b"\x89PNG" + b"\x00" * 100
    producer.make_available("res-o1", data)
    with client_for(producer) as c:
        got = c.fetch_resource("res-o1")
    assert isinstance(got, ResourceBytes) and got.kind == "full" and got.version == "v1"
    assert got.verified and len(got.data) == len(data)
    assert got.sha256 == sha256(data)


def test_resource_states_map_to_public_error_codes():
    """四态如实：pending → not_ready(409, 可重试)、write_failed → write_failed(500)、expired → expired(410)、
    缺失 → not_found(404)、范围外 → forbidden(403)。"""
    producer = FakeProducer()
    for oid in ("p", "w", "e"):
        producer.upsert(oid)
    producer.resources["res-w"]["status"] = "write_failed"
    producer.resources["res-e"]["status"] = "expired"
    producer.status_override["res-x"] = 403
    with client_for(producer) as c:
        with pytest.raises(VlpError) as pi:
            c.fetch_resource("res-p")
        assert pi.value.code == "not_ready" and pi.value.retryable and pi.value.http_status == 409
        with pytest.raises(VlpError) as pi:
            c.fetch_resource("res-w")
        assert pi.value.code == "write_failed" and not pi.value.retryable
        with pytest.raises(VlpError) as pi:
            c.fetch_resource("res-e")
        assert pi.value.code == "expired" and pi.value.http_status == 410
        with pytest.raises(VlpError) as pi:
            c.fetch_resource("res-none")
        assert pi.value.code == "not_found"
        with pytest.raises(VlpError) as pi:
            c.fetch_resource("res-x")
        assert pi.value.code == "forbidden" and "res-x" not in pi.value.message


def test_if_match_header_for_resume():
    producer = FakeProducer()
    producer.upsert("o1")
    producer.make_available("res-o1", b"abc")
    seen = {}
    orig = producer.handle

    def spy(request):
        seen["if_match"] = request.headers.get("If-Match")
        return orig(request)

    with VlpClient(BASE, transport=httpx.MockTransport(spy)) as c:
        c.fetch_resource("res-o1", if_match="v1")
    assert seen["if_match"] == "v1"


def test_batch_results_are_per_item():
    producer = FakeProducer()
    for oid in ("a", "b", "c", "d"):
        producer.upsert(oid)
    producer.make_available("res-a", b"aaa")
    producer.resources["res-c"]["status"] = "write_failed"
    producer.resources["res-d"]["status"] = "expired"
    with client_for(producer) as c:
        items = c.fetch_resources_batch(["res-a", "res-b", "res-c", "res-d", "res-a"])
        assert c.fetch_resources_batch([]) == []
        with pytest.raises(VlpConfigError):
            c.fetch_resources_batch([f"r{i}" for i in range(1001)])
    assert [i["resource_id"] for i in items] == ["res-a", "res-b", "res-c", "res-d", "res-a"]  # 重复标识各计一项
    by = {i["resource_id"]: i for i in items}
    assert by["res-a"]["status"] == "available" and "code" not in by["res-a"]
    assert by["res-b"]["status"] == "pending" and by["res-b"]["code"] == "not_ready" and by["res-b"]["retryable"] is True
    assert by["res-c"]["code"] == "write_failed" and by["res-c"]["retryable"] is False
    assert by["res-d"]["code"] == "expired"


# ---------------------------------------------------------------- 错误体与传输失败


def test_malformed_error_body_is_protocol_error_not_guessed():
    """对端非 2xx 但错误体不合约（未知码 / 缺 request_id）：按协议错误报告，不猜 code。"""
    for body in ({"code": "nope", "message": "x", "request_id": "r"}, {"code": "forbidden", "message": "x"},
                 {"detail": "Not Found"}, "plain text"):
        def handler(request, body=body):
            return httpx.Response(404, json=body) if not isinstance(body, str) else httpx.Response(404, text=body)

        with VlpClient(BASE, transport=httpx.MockTransport(handler)) as c:
            with pytest.raises(VlpProtocolError):
                c.discover()


def test_transport_failures_are_distinct_from_revocation():
    """断网 / 超时 / TLS 失败 → VlpTransportError（不是 forbidden、不是 cursor_invalid）：断网 MUST NOT 解释为撤权。"""
    def handler(request):
        raise httpx.ConnectError("connection refused", request=request)

    with VlpClient(BASE, transport=httpx.MockTransport(handler)) as c:
        with pytest.raises(VlpTransportError) as pi:
            c.discover()
    assert pi.value.kind == "ConnectError"


def test_rate_limited_is_retryable_vlp_error():
    def handler(request):
        return httpx.Response(429, json={"code": "rate_limited", "message": "过载", "request_id": "r", "retryable": True})

    with VlpClient(BASE, transport=httpx.MockTransport(handler)) as c:
        with pytest.raises(VlpError) as pi:
            c.discover()
    assert pi.value.code == "rate_limited" and pi.value.retryable and pi.value.http_status == 429


def test_client_logs_never_contain_credentials_or_query(caplog):
    """日志只记方法 / 路径 / 状态：请求头里的凭据与查询串（游标、任务）都不进日志。"""
    producer = FakeProducer()
    secret = "hunter2-top-secret"

    def auth(request):
        request.headers["Authorization"] = f"Bearer {secret}"
        return request

    with caplog.at_level(logging.INFO, logger="visiontrainer.vlp.client"):
        with VlpClient(BASE, auth=auth, transport=producer.transport()) as c:
            c.discover()
            c.sync_baseline(task_ids=["task-a"], position="secret-pos-7")
    assert secret not in caplog.text and "secret-pos" not in caplog.text and "task_ids" not in caplog.text
    assert "/v1/discovery" in caplog.text and "200" in caplog.text


# ---------------------------------------------------------------- 资源纯函数（§7.2 / §7.3）


def test_assets_fetch_batch_retry_and_save_semantics():
    producer = FakeProducer()
    for oid in ("a", "b", "c"):
        producer.upsert(oid)
    data = b"\x89PNG" + bytes(range(64))
    producer.make_available("res-a", data)
    # b 正在写入（pending）、c 已完整保存（available）；再把 a 改成只剩缩略图可读
    producer.make_available("res-c", data)
    with client_for(producer) as c:
        desc = {rid: producer.resources[rid] for rid in ("res-a", "res-b", "res-c")}
        desc["res-a"]["status"] = "pending"
        batch = fetch_batch(c, {"res-b": desc["res-b"], "res-c": desc["res-c"]})
        assert set(retry_ids(batch)) == {"res-b"}  # 只重试待就绪项
        assert not batch.all_ok  # 部分 不可用：批次不记为全部取得
        got_c = batch.items["res-c"]
        assert is_saved(got_c, wanted="full") and satisfies(got_c, "full")
        assert not satisfies(got_c, "crop")
        # 三张入选图：一张仅剩预览（过期）、一张正在写入（可重试）、一张完整 → 只有完整项可作正式候选
        producer.make_thumbnail_only("res-a", b"thumb-bytes" * 3)
        thumb = fetch(c, producer.resources["res-a-thumb"])
        assert thumb.status == "available" and thumb.verified
        assert not satisfies(thumb, "full")  # 预览不冒充原图（§7.1）
        full = fetch(c, producer.resources["res-a"])
        assert full.status == "expired" and full.code == "expired" and not full.retryable
        pending = fetch(c, desc["res-b"] | {"status": "pending"})
        assert pending.status == "pending" and pending.retryable and pending.data is None  # 不读字节
        # 可用描述缺尺寸 / 校验值 → 不通过
        holey = FetchResult(resource_id="x", status="available", data=b"abc", descriptor={"size_bytes": 3})
        assert not holey.verified and not is_saved(holey)
        # 返回身份 ≠ 请求身份 → 不得当作该资源
        class Liar:
            def fetch_resource(self, rid, if_match=None):
                return ResourceBytes(resource_id="other", data=b"abc", version="v1", sha256=sha256(b"abc"), kind="full")

        assert fetch(Liar(), {"resource_id": "wanted", "status": "available"}).status == "unavailable"


def test_assemble_binds_segments_to_version():
    seg = ResourceBytes("r", b"tail", "v1", None, "full")
    out, version = assemble(b"head", "v1", seg)
    assert (out, version) == (b"headtail", "v1")
    with pytest.raises(AssetError) as pi:
        assemble(b"head", "v1", ResourceBytes("r", b"tail", "v2", None, "full"))
    assert pi.value.code == "version_mismatch"  # 版本变了 MUST NOT 拼接
    assert assemble(b"", None, seg) == (b"tail", "v1")


def test_missing_optional_resume_means_whole_file_retry():
    """对端未声明续传：客户端照常整文件读取，不因缺能力报错（§7.3 第 3 条）。"""
    producer = FakeProducer(resumable=False)
    producer.upsert("o1")
    producer.make_available("res-o1", b"whole")
    with client_for(producer) as c:
        result = discovery.negotiate(registered=None, server=c.discover())
        assert result.resume_enabled is False and result.consumer_behavior == "whole_file_retry"
        got = c.fetch_resource("res-o1")
    assert got.verified and got.data == b"whole"
