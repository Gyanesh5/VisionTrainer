"""发现（spec §5）与公共错误体（spec §4.2）——服务面 + 消费端协商。

- 训练端发现响应合约（discovery.schema.json，角色 trainer 必含 distribution）、不含地址、未配置身份时 503 不伪造；
- 协商结论由输入算出并与契约四组正反例的 expected 逐字段对账（身份 → 版本 → 能力）；
- 公共错误体：CODES 与契约枚举同集；details 递归约束（地址 / 凭据键名、URL 值）在构造侧即拦截；
  服务面每个错误响应都合约且带 request_id。
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from visiontrainer.main import create_app
from visiontrainer.vlp import discovery
from visiontrainer.vlp.errors import CODES, VlpError, error_body, key_is_clean, parse_error_body, value_is_clean
from vlp_helpers import assert_contract, example, vlp_cfg


# ---------------------------------------------------------------- 服务面

def test_trainer_discovery_is_contract_shaped():
    doc = discovery.trainer_discovery("trainer-main")
    assert_contract(doc, "discovery.schema.json")
    assert doc["role"] == "trainer" and set(doc["capabilities"]) == {"distribution"}
    assert doc["protocol_versions"] == ["1.0"]


def test_trainer_discovery_refuses_missing_identity():
    with pytest.raises(ValueError):
        discovery.trainer_discovery("  ")


def test_discovery_endpoint_and_unconfigured_identity(tmp_path):
    """配置了 instance_id → 200 合约响应；未配置 → 503（不伪造身份），两者都不含地址。"""
    with TestClient(create_app(cfg=vlp_cfg(tmp_path, instance_id="trainer-main"), serve_frontend=False)) as c:
        r = c.get("/v1/discovery")
        assert r.status_code == 200
        assert_contract(r.json(), "discovery.schema.json")
        assert r.headers["x-request-id"]
    with TestClient(create_app(cfg=vlp_cfg(tmp_path, instance_id=""), serve_frontend=False)) as c:
        r = c.get("/v1/discovery")
        assert r.status_code == 503
        assert_contract(r.json(), "error.schema.json")
        assert r.json()["code"] == "not_ready" and r.json()["retryable"] is False
        assert "https://" not in r.text and "http://" not in r.text


def test_trainer_discovery_matches_contract_example():
    """与契约 examples/discovery/discovery_trainer.positive.json 逐字段相同（实例标识除外）。"""
    ours = discovery.trainer_discovery("trainer-main")
    theirs, _ = example("discovery/discovery_trainer.positive.json")
    assert ours == theirs


# ---------------------------------------------------------------- 消费端形状核对

@pytest.mark.parametrize("rel", ["discovery_producer.positive.json", "discovery_trainer.positive.json"])
def test_validate_discovery_accepts_contract_examples(rel):
    assert discovery.validate_discovery(example(rel)[0]) == []


@pytest.mark.parametrize("rel,fragment", [
    ("discovery_leaks_media_url.negative.json", "地址"),
    ("discovery_missing_instance_id.negative.json", "instance_id"),
])
def test_validate_discovery_rejects_contract_negatives(rel, fragment):
    problems = discovery.validate_discovery(example(rel)[0])
    assert problems and any(fragment in p for p in problems), problems


def test_validate_discovery_rejects_alp_version_and_unknown_keys():
    base = example("discovery/discovery_trainer.positive.json")[0]
    assert any("ALP" in p for p in discovery.validate_discovery({**base, "protocol_versions": ["1.0.2"]}))
    assert any("未知键" in p for p in discovery.validate_discovery({**base, "download_url": "https://x/y"}))
    producer = example("discovery/discovery_producer.positive.json")[0]
    no_sync = {**producer, "capabilities": {k: v for k, v in producer["capabilities"].items() if k != "sync"}}
    assert any("sync" in p for p in discovery.validate_discovery(no_sync))  # 推理端缺目录 / 资源 / 同步之一即不合约
    # 能力限制任意深度不得含地址或凭据（spec §5.1 第 3 条）
    leak = {**producer, "capabilities": {**producer["capabilities"], "catalog": {"max_page_size": 10, "mirror": "https://10.0.0.1/x"}}}
    assert any("地址或凭据" in p for p in discovery.validate_discovery(leak))
    leak_key = {**producer, "capabilities": {**producer["capabilities"], "assets": {"resume_token": "abc"}}}
    assert any("地址或凭据" in p for p in discovery.validate_discovery(leak_key))


# ---------------------------------------------------------------- 协商（spec §5.2 / §5.3）

NEGOTIATE_CASES = [
    "negotiate_readdress.positive.json",
    "negotiate_same_address_new_site.negative.json",
    "negotiate_no_common_version.negative.json",
    "negotiate_missing_optional_resume.negative.json",
]


@pytest.mark.parametrize("rel", NEGOTIATE_CASES)
def test_negotiation_examples_are_computed_not_asserted(rel):
    """四组协商正反例：期望由 negotiate 从输入算出再逐字段对账（与 kit/negotiate 同口径）。"""
    case = example(rel)[0]
    result = discovery.negotiate(registered=case["registered"], server=case["reconnect"]["server"],
                                 consumer_versions=case.get("consumer_versions", ["1.0"]))
    for key, want in case["expected"].items():
        assert getattr(result, key) == want, f"{rel}: {key} 期望 {want!r}，实得 {getattr(result, key)!r}"


def test_negotiate_identity_change_stops_before_version_and_capability():
    """身份不可信时后两者没有意义：同址换站即使版本与能力都对得上也只报 identity_changed。"""
    site_a = example("discovery/negotiate_readdress.positive.json")[0]
    result = discovery.negotiate(registered=site_a["registered"],
                                 server={**site_a["reconnect"]["server"], "instance_id": "site-b"})
    assert result.outcome == "identity_changed" and result.consumer_behavior == "stop_auto_sync"
    assert result.old_checkpoint_reusable is False and result.resume_enabled is None


def test_negotiate_first_registration_is_not_identity_change():
    server = example("discovery/negotiate_readdress.positive.json")[0]["reconnect"]["server"]
    assert discovery.negotiate(registered=None, server=server).ok
    assert discovery.negotiate(registered={}, server=server).ok


def test_negotiate_version_mismatch_never_falls_back_to_alp():
    case = example("discovery/negotiate_no_common_version.negative.json")[0]
    result = discovery.negotiate(registered=case["registered"], server=case["reconnect"]["server"])
    assert result.outcome == "version_mismatch"
    assert result.consumer_behavior == "no_legacy_fallback"
    assert result.legacy_alp_interfaces_called is False


def test_negotiate_missing_optional_resume_degrades_not_errors():
    server = example("discovery/negotiate_readdress.positive.json")[0]["reconnect"]["server"]
    server = {**server, "capabilities": {**server["capabilities"], "assets": {"resumable": False}}}
    result = discovery.negotiate(registered=None, server=server)
    assert result.ok and result.resume_enabled is False
    assert result.consumer_behavior == "whole_file_retry" and result.range_requests_issued is False


def test_negotiate_outcome_follows_inputs():
    """翻转实验：逐项改动输入，结论随输入而变（不是写死的期望）。"""
    server = example("discovery/negotiate_readdress.positive.json")[0]["reconnect"]["server"]
    reg = {"instance_id": "site-a"}
    assert discovery.negotiate(registered=reg, server=server).ok
    assert discovery.negotiate(registered=reg, server={**server, "instance_id": "site-z"}).outcome == "identity_changed"
    assert discovery.negotiate(registered=reg, server={**server, "protocol_versions": ["1.1"]}).outcome == "version_mismatch"
    assert discovery.negotiate(registered=reg, server=server, consumer_versions=["1.1"]).outcome == "version_mismatch"
    with pytest.raises(ValueError):
        discovery.negotiate(registered=reg, server=None)  # type: ignore[arg-type]


# ---------------------------------------------------------------- 公共错误体

def test_error_codes_equal_contract_enum():
    import json

    schema = json.loads((__import__("pathlib").Path(__file__).parent / "vlp_contract/schemas/error.schema.json").read_text(encoding="utf-8"))
    assert CODES == frozenset(schema["properties"]["code"]["enum"])


def test_error_body_contract_examples():
    for rel in ("error_forbidden.positive.json", "error_details_structured.positive.json",
                "error_details_upper_case_key.positive.json"):
        assert_contract(example(rel)[0], "error.schema.json")


def test_error_body_builder_rejects_dirty_details_and_bad_codes():
    assert_contract(error_body("forbidden", "任务不在授权范围内", "req-1", retryable=False), "error.schema.json")
    assert_contract(error_body("not_ready", "图片仍在异步写入", "req-2", retryable=True,
                               details={"items": [{"index": 2, "reason": "写入中"}]}), "error.schema.json")
    for bad in ({"download_url": "https://x"}, {"Token": "abc"}, {"nested": {"secret": 1}}, {"href": "x"}):
        with pytest.raises(ValueError):
            error_body("bad_request", "x", "req", details=bad)
    with pytest.raises(ValueError):
        error_body("bad_request", "x", "req", details={"note": "https://10.0.0.1/vlp/v1/resources/r1"})
    with pytest.raises(ValueError):
        error_body("unavailable", "x", "req")  # 契约枚举外的码不得发射
    with pytest.raises(ValueError):
        error_body("not_found", "", "req")
    with pytest.raises(ValueError):
        error_body("not_found", "x", "")


def test_clean_key_and_value_predicates():
    assert key_is_clean("items") and key_is_clean("Reason")
    assert not key_is_clean("download_url") and not key_is_clean("PASSWORD") and not key_is_clean("")
    assert value_is_clean({"a": [1, 2.5, True, None, "plain"]})
    assert not value_is_clean({"a": "ftp://x"}) and not value_is_clean({"a": [{"token": 1}]})


def test_parse_error_body_is_strict():
    ok = {"code": "cursor_invalid", "message": "游标越过保留期", "request_id": "r", "recoverable_from": "opq:seq:7"}
    err = parse_error_body(ok, http_status=409)
    assert isinstance(err, VlpError) and err.recoverable_from == "opq:seq:7" and err.http_status == 409
    assert parse_error_body({"code": "nope", "message": "x", "request_id": "r"}) is None  # 未知码
    assert parse_error_body({"code": "forbidden", "message": "x"}) is None  # 缺 request_id
    assert parse_error_body({"code": "forbidden", "message": "x", "request_id": "r", "extra": 1}) is None  # 顶层封闭
    assert parse_error_body({"code": "forbidden", "message": "x", "request_id": "r", "details": {"url": "a"}}) is None
    assert parse_error_body({"code": "cursor_invalid", "message": "x", "request_id": "r"}) is None  # 缺可恢复边界
    assert parse_error_body({"code": "forbidden", "message": "x", "request_id": "r", "recoverable_from": "p"}) is None
    assert parse_error_body([1, 2]) is None


def test_service_face_errors_are_contract_shaped_with_request_id(tmp_path):
    """服务面：404 / 405 都以契约错误体回应，request_id 与响应头一致；顶层无多余键。"""
    with TestClient(create_app(cfg=vlp_cfg(tmp_path), serve_frontend=False)) as c:
        for path, status, code in (("/v1/nope", 404, "not_found"), ("/v1/releases", 401, "unauthorized")):
            r = c.get(path)
            assert r.status_code == status
            assert_contract(r.json(), "error.schema.json")
            assert r.json()["code"] == code and r.json()["request_id"] == r.headers["x-request-id"]
        r = c.post("/v1/releases", json={})
        assert r.status_code == 405 and r.json()["code"] == "bad_request"
