"""契约锁定（openspec connect-vlp-sources 1.1 / evaluate-and-publish-models 2.1「锁定协议版本」）。

``tests/vlp_contract/`` 是 vrtoolkit ``vlp/`` 子树在 feature/vlp-integration @ f104c1fa 的逐字副本：
十二份 Schema、六份 OpenAPI、正反例。本文件对账：

- 每个副本文件的 sha256 与 ``PIN.json`` 一致（任何本地改动即报警——契约只能整版换 pin，不得就地改）；
- 运行时常量 ``visiontrainer.vlp.CONTRACT_PIN`` 与 PIN 同值（文档、代码、测试三处一源）；
- 十二份 Schema 自身合法（draft 2020-12 元模式）；
- 训练端关心的正反例在校验器下按极性通过 / 被拒——证明本校验器与 vrtoolkit 契约测试等价。
"""

from __future__ import annotations

import hashlib
import json

import pytest
from jsonschema import Draft202012Validator

from visiontrainer.vlp import CONTRACT_PIN, PROTOCOL_VERSIONS
from vlp_helpers import CONTRACT_ROOT, contract_errors, validator

PIN = json.loads((CONTRACT_ROOT / "PIN.json").read_text(encoding="utf-8"))


def test_pin_points_at_approved_upstream_commit():
    """pin = 协调者指定的上游：feature/vlp-integration @ f104c1fa（introduce-vlp 契约，PR #73）。"""
    assert PIN["upstream_repo"] == "https://github.com/Albert-Robotics/vrtoolkit"
    assert PIN["upstream_branch"] == "feature/vlp-integration"
    assert PIN["upstream_commit"] == "f104c1fae5987ab9dff0c40b89d7a4f311a57c60"
    assert PIN["frozen"] is False  # 评审草案：冻结前实现仓 MUST NOT 宣称支持 VLP（spec §11.2）
    assert CONTRACT_PIN["commit"] == PIN["upstream_commit"]
    assert CONTRACT_PIN["branch"] == PIN["upstream_branch"]
    assert CONTRACT_PIN["repo"] == PIN["upstream_repo"]


def test_vendored_files_match_pin_digests():
    """副本逐文件 sha256 == PIN：契约只能整版换 pin，不得就地改。"""
    root = CONTRACT_ROOT
    on_disk = sorted(str(p.relative_to(root)) for p in root.rglob("*")
                     if p.is_file() and p.name not in ("PIN.json", "README.md"))  # README 是本仓说明，非契约副本
    assert on_disk == sorted(PIN["files"]), "副本文件集合与 PIN 不一致（增删文件须重打 pin）"
    drift = [rel for rel, digest in PIN["files"].items()
             if hashlib.sha256((root / rel).read_bytes()).hexdigest() != digest]
    assert not drift, f"副本与 PIN 漂移：{drift}"


def test_twelve_schemas_are_valid_draft202012():
    files = sorted((CONTRACT_ROOT / "schemas").glob("*.json"))
    assert len(files) == 12
    meta = Draft202012Validator.META_SCHEMA
    for p in files:
        schema = json.loads(p.read_text(encoding="utf-8"))
        Draft202012Validator(meta).validate(schema)
        assert schema["$id"].startswith("https://albert-robotics.github.io/vrtoolkit/vlp/schemas/")
        assert schema["$id"].endswith(p.name), "$id 与文件名脱节会让跨文件 $ref 解析失败"


# 正反例登记（与 vrtoolkit tests/vlp/test_vlp_machine_readable.py 的 EXAMPLE_CASES 逐条同表：
# 目录 / 文件名 / schema / 期望）。期望 pass=正例通过；reject=反例被拒且拒绝路径非空。
_D, _C, _R = "discovery", "catalog", "distribution"
EXAMPLE_CASES = [
    (_D, "negotiate_readdress.positive.json", "discovery.schema.json", "pass"),
    (_D, "negotiate_same_address_new_site.negative.json", "discovery.schema.json", "pass"),
    (_D, "negotiate_no_common_version.negative.json", "discovery.schema.json", "pass"),
    (_D, "negotiate_missing_optional_resume.negative.json", "discovery.schema.json", "pass"),
    (_D, "discovery_producer.positive.json", "discovery.schema.json", "pass"),
    (_D, "discovery_trainer.positive.json", "discovery.schema.json", "pass"),
    (_D, "discovery_leaks_media_url.negative.json", "discovery.schema.json", "reject"),
    (_D, "discovery_missing_instance_id.negative.json", "discovery.schema.json", "reject"),
    (_D, "scope_site_all_tasks.positive.json", "scope.schema.json", "pass"),
    (_D, "scope_task_list.positive.json", "scope.schema.json", "pass"),
    (_D, "scope_cross_site.negative.json", "scope.schema.json", "reject"),
    (_D, "scope_empty_task_list.negative.json", "scope.schema.json", "reject"),
    (_D, "cursor_bound.positive.json", "cursor.schema.json", "pass"),
    (_D, "cursor_task_b_bound.positive.json", "cursor.schema.json", "pass"),
    (_D, "cursor_missing_scope.negative.json", "cursor.schema.json", "reject"),
    (_D, "cursor_missing_instance.negative.json", "cursor.schema.json", "reject"),
    (_D, "cursor_missing_caller.negative.json", "cursor.schema.json", "reject"),
    (_D, "error_forbidden.positive.json", "error.schema.json", "pass"),
    (_D, "error_unknown_code.negative.json", "error.schema.json", "reject"),
    (_D, "error_missing_request_id.negative.json", "error.schema.json", "reject"),
    (_D, "error_details_structured.positive.json", "error.schema.json", "pass"),
    (_D, "error_details_upper_case_key.positive.json", "error.schema.json", "pass"),
    (_D, "error_details_url_key.negative.json", "error.schema.json", "reject"),
    (_D, "error_details_nested_token_key.negative.json", "error.schema.json", "reject"),
    (_D, "error_details_url_value.negative.json", "error.schema.json", "reject"),
    (_D, "error_details_nested_url_value.negative.json", "error.schema.json", "reject"),
    (_C, "observation_multi_capture.positive.json", "observation.schema.json", "pass"),
    (_C, "observation_not_run.positive.json", "observation.schema.json", "pass"),
    (_C, "observation_failed.positive.json", "observation.schema.json", "pass"),
    (_C, "observation_pending.positive.json", "observation.schema.json", "pass"),
    (_C, "observation_no_detection.positive.json", "observation.schema.json", "pass"),
    (_C, "observation_legacy_missing.positive.json", "observation.schema.json", "pass"),
    (_C, "pages_two_sites_same_task.json", "page.schema.json", "pass"),
    (_C, "pages_two_sites_same_task_site_b.json", "page.schema.json", "pass"),
    (_C, "feedback_late_revision_1.json", "feedback.schema.json", "pass"),
    (_C, "feedback_late_revision_2.json", "feedback.schema.json", "pass"),
    (_C, "feedback_late_revision_3_cancelled.json", "feedback.schema.json", "pass"),
    (_C, "feedback_payload_nested_info.positive.json", "feedback.schema.json", "pass"),
    (_C, "feedback_payload_upper_case_label.negative.json", "feedback.schema.json", "reject"),
    (_C, "feedback_payload_label_in_array.negative.json", "feedback.schema.json", "reject"),
    (_C, "feedback_payload_token_in_array.negative.json", "feedback.schema.json", "reject"),
    (_C, "feedback_payload_url_in_info.negative.json", "feedback.schema.json", "reject"),
    (_C, "changes_page.positive.json", "changes.schema.json", "pass"),
    (_C, "changes_caught_up.positive.json", "changes.schema.json", "pass"),
    (_C, "changes_delete_with_full_observation.negative.json", "changes.schema.json", "reject"),
    (_C, "changes_missing_seq.negative.json", "changes.schema.json", "reject"),
    (_R, "release_rel_0007_published.positive.json", "release.schema.json", "pass"),
    (_R, "release_rel_0008_second_release.positive.json", "release.schema.json", "pass"),
    (_R, "release_rel_0005_withdrawn.positive.json", "release.schema.json", "pass"),
    (_R, "release_draft.positive.json", "release.schema.json", "pass"),
    (_R, "release_withdrawn_with_url.negative.json", "release.schema.json", "reject"),
    (_R, "release_draft_with_url.negative.json", "release.schema.json", "reject"),
    (_R, "release_missing_lineage.negative.json", "release.schema.json", "reject"),
    (_R, "release_lineage_inconsistent.negative.json", "release.schema.json", "reject"),
    (_R, "release_allow_list_empty.negative.json", "release.schema.json", "reject"),
    (_R, "manifest_minimal_package.positive.json", "manifest.schema.json", "pass"),
    (_R, "manifest_no_class_output.positive.json", "manifest.schema.json", "pass"),
    (_R, "manifest_multi_weights.positive.json", "manifest.schema.json", "pass"),
    (_R, "manifest_class_output_without_map.negative.json", "manifest.schema.json", "reject"),
    (_R, "manifest_placeholder_class.negative.json", "manifest.schema.json", "reject"),
    (_R, "manifest_embedded_script.negative.json", "manifest.schema.json", "reject"),
    (_R, "manifest_weight_path_escape.negative.json", "manifest.schema.json", "reject"),
    (_R, "manifest_bad_sha256.negative.json", "manifest.schema.json", "reject"),
    (_R, "manifest_schema_version_2.negative.json", "manifest.schema.json", "reject"),
]


def _instances(case: dict, schema: str) -> list:
    """取出要校验的实例：协商例校 reconnect.server（发现响应）；多页包装逐页；反馈 payload 反例在 payload 层；
    其余去 ``$`` 元字段后整体。"""
    if "reconnect" in case:
        return [case["reconnect"]["server"]]
    if "pages" in case:
        return list(case["pages"])
    if schema == "feedback.schema.json" and "payload" in case and "producer" not in case:
        return [case["payload"]]
    return [{k: v for k, v in case.items() if not k.startswith("$")}]


@pytest.mark.parametrize("directory,rel,schema,expected", EXAMPLE_CASES,
                         ids=[f"{d}/{n}" for d, n, _, _ in EXAMPLE_CASES])
def test_examples_follow_contract_table(directory, rel, schema, expected):
    """与 vrtoolkit 契约测试同表：正例通过、反例被拒且拒绝路径非空（同版契约交叉验证，spec §11.2 条件 4 的训练端半边）。"""
    case = json.loads((CONTRACT_ROOT / "examples" / directory / rel).read_text(encoding="utf-8"))
    payload_level = schema == "feedback.schema.json" and "payload" in case and "producer" not in case
    for inst in _instances(case, schema):
        errors = (list(validator(schema, subschema="#/$defs/payload_value").iter_errors(inst)) if payload_level
                  else contract_errors(inst, schema))
        if expected == "pass":
            assert not errors, errors
        else:
            assert errors, "反例被放行"


def test_trainer_protocol_version_is_declared_by_contract():
    """本端声明的 VLP 版本在契约 discovery 示例范围内，且形状合约。"""
    assert PROTOCOL_VERSIONS == ("1.0",)
    trainer = json.loads((CONTRACT_ROOT / "examples" / "discovery" / "discovery_trainer.positive.json").read_text(encoding="utf-8"))
    assert set(PROTOCOL_VERSIONS) <= set(trainer["protocol_versions"])


def test_openapi_contracts_list_only_defined_paths_and_no_security_scheme():
    """六份 OpenAPI：无 securitySchemes / security（凭据形式未决，占位方案不合法），分发只有三 GET。"""
    import yaml

    files = sorted((CONTRACT_ROOT / "openapi").glob("*.yaml"))
    assert len(files) == 6
    for p in files:
        doc = yaml.safe_load(p.read_text(encoding="utf-8"))
        assert doc["openapi"] == "3.1.0"
        assert "securitySchemes" not in doc.get("components", {}) and "security" not in doc
        assert doc["info"]["x-auth-exchange"]["status"] == "unresolved"
    dist_doc = yaml.safe_load((CONTRACT_ROOT / "openapi" / "distribution.yaml").read_text(encoding="utf-8"))
    ops = {(path, m) for path, item in dist_doc["paths"].items() for m in item}
    assert ops == {("/v1/releases", "get"), ("/v1/releases/{release_id}", "get"),
                   ("/v1/releases/{release_id}/artifacts/{artifact_id}", "get")}
    disc = yaml.safe_load((CONTRACT_ROOT / "openapi" / "discovery.yaml").read_text(encoding="utf-8"))
    assert set(disc["paths"]) == {"/v1/discovery"}
