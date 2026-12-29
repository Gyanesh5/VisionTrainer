"""发现（契约 ``openapi/discovery.yaml`` + ``schemas/discovery.schema.json``；spec §5）。

两端共用一份响应形状，本模块同时承担：

- **服务面**：``trainer_discovery`` 生成训练端发现响应——实例标识、角色 ``trainer``、支持的 VLP
  版本、能力清单只含 ``distribution``（训练端 MUST 声明分发能力，MUST NOT 被要求实现反方向能力）。
  响应 MUST NOT 含任何生产记录、媒体地址或模型权重地址，连能力限制任意深度也不得含地址与凭据。
- **消费端**：``validate_discovery`` 做形状核对（运行期不依赖 jsonschema，只核对消费方要用的字段）；
  ``negotiate`` 是 spec §5.2 / §5.3 的纯函数——由已登记来源 + 对端发现响应 + 本端版本**算出**
  结论，判定顺序：身份 → 版本 → 能力（前者优先，身份不可信时后两者没有意义）。

与 vrtoolkit ``kit/negotiate.py`` 的结论字段逐一同形（``tests/test_vlp_discovery.py`` 用契约
``examples/discovery/negotiate_*.json`` 四组正反例对账，期望由本函数算出而非手写）。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace as _replace
from typing import Any

from . import PROTOCOL_VERSIONS, ROLE_PRODUCER, ROLE_TRAINER

_VERSION = re.compile(r"^1\.[0-9]+$")
_CAPABILITY_KEY = re.compile(r"^[a-z][a-z0-9_]*$")
_URL_LIKE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")

OUTCOME_OK = "ok"
OUTCOME_IDENTITY_CHANGED = "identity_changed"
OUTCOME_VERSION_MISMATCH = "version_mismatch"

# 对端缺少时走降级路径的可选能力 → 降级行为（spec §5.3 第 2 条）。缺续传 → 整文件重试，不发 Range。
OPTIONAL_DEGRADATIONS: dict[str, str] = {"resumable": "whole_file_retry"}


def trainer_discovery(instance_id: str) -> dict[str, Any]:
    """训练端发现响应（spec §5.1）。``instance_id`` 须非空——身份不伪造，缺配置由端点以 503 回应。"""
    if not isinstance(instance_id, str) or not instance_id.strip():
        raise ValueError("训练端实例标识未配置：发现响应不伪造身份")
    return {
        "instance_id": instance_id.strip(),
        "role": ROLE_TRAINER,
        "protocol_versions": list(PROTOCOL_VERSIONS),
        "capabilities": {"distribution": {}},
    }


def _contains_address_or_credential(value: Any) -> bool:
    """能力限制任意深度是否含地址或凭据（键名含 url/href/address/token/secret/password，值形如 URL）。"""
    if isinstance(value, str):
        return _URL_LIKE.match(value) is not None
    if isinstance(value, list):
        return any(_contains_address_or_credential(v) for v in value)
    if isinstance(value, dict):
        bad_words = ("url", "href", "address", "token", "secret", "password")
        return any(w in k.lower() for w in bad_words for k in value) or any(
            _contains_address_or_credential(v) for v in value.values())
    return False


def validate_discovery(doc: Any) -> list[str]:
    """消费端形状核对，返回问题清单（空列表即合约）。只核对消费方要用的字段。"""
    problems: list[str] = []
    if not isinstance(doc, dict):
        return ["发现响应须为对象"]
    iid = doc.get("instance_id")
    if not isinstance(iid, str) or not iid:
        problems.append("instance_id 须为非空字符串")
    role = doc.get("role")
    if role not in (ROLE_PRODUCER, ROLE_TRAINER):
        problems.append(f"role 须为 {ROLE_PRODUCER} 或 {ROLE_TRAINER}，实得 {role!r}")
    versions = doc.get("protocol_versions")
    if not isinstance(versions, list) or not versions:
        problems.append("protocol_versions 须为非空数组")
    else:
        if len(set(map(str, versions))) != len(versions):
            problems.append("protocol_versions 不得重复")
        for v in versions:
            if not isinstance(v, str) or not _VERSION.match(v):
                problems.append(f"protocol_versions 含非 VLP 版本号：{v!r}（MUST NOT 含 ALP 版本）")
    caps = doc.get("capabilities")
    if not isinstance(caps, dict) or not caps:
        problems.append("capabilities 须为非空对象")
    else:
        for k, v in caps.items():
            if not isinstance(k, str) or not _CAPABILITY_KEY.match(k):
                problems.append(f"能力键名不合规：{k!r}")
            if not isinstance(v, dict):
                problems.append(f"能力 {k} 的限制须为对象")
            elif _contains_address_or_credential(v):
                problems.append(f"能力 {k} 的限制含地址或凭据（spec §5.1 第 3 条）")
        required = {"catalog", "assets", "sync"} if role == ROLE_PRODUCER else ({"distribution"} if role == ROLE_TRAINER else set())
        missing = required - set(caps)
        if missing:
            problems.append(f"角色 {role} 缺必选能力：{sorted(missing)}")
    if set(doc) - {"instance_id", "role", "protocol_versions", "capabilities"}:
        problems.append(f"发现响应含未知键：{sorted(set(doc) - {'instance_id', 'role', 'protocol_versions', 'capabilities'})}")
    return problems


@dataclass(frozen=True)
class Negotiation:
    """协商结论（与契约示例的 ``expected`` 同形，另附对端发现响应本体）。"""

    outcome: str
    identity_changed: bool
    common_versions: list[str] = field(default_factory=list)
    consumer_behavior: str | None = None
    resume_enabled: bool | None = None
    range_requests_issued: bool | None = None
    old_checkpoint_reusable: bool | None = None
    error_code: str | None = None
    legacy_alp_interfaces_called: bool = False
    server: dict[str, Any] | None = None

    @property
    def ok(self) -> bool:
        return self.outcome == OUTCOME_OK


def common_versions(server: dict[str, Any], consumer_versions: tuple[str, ...] | list[str]) -> list[str]:
    """双方共同支持的 VLP 版本，按服务方声明顺序。"""
    return [v for v in server.get("protocol_versions", []) if v in set(consumer_versions)]


def identity_changed(registered: dict[str, Any] | None, server: dict[str, Any]) -> bool:
    """同一来源的实例标识是否变化（§5.2 第 1 条）。首次登记（无既有身份）不算变化。"""
    if not registered or not registered.get("instance_id"):
        return False
    return registered.get("instance_id") != server.get("instance_id")


def negotiate(*, registered: dict[str, Any] | None, server: dict[str, Any],
              consumer_versions: tuple[str, ...] | list[str] = PROTOCOL_VERSIONS) -> Negotiation:
    """由输入计算消费方协商结论（spec §5.2 / §5.3）。

    判定顺序：身份 → 版本 → 能力。改地址但实例标识不变不是身份变化（关联原有记录）。
    凭据如何随请求发送属 spec §4.3 未决项，不在本函数范围。
    """
    if not isinstance(server, dict):
        raise ValueError("server 须为发现响应对象")
    same_instance = not identity_changed(registered, server)
    shared = common_versions(server, consumer_versions)
    result = Negotiation(outcome=OUTCOME_OK, identity_changed=not same_instance, common_versions=shared, server=server)
    if not same_instance:
        # 身份不可信：报告身份变化、停止自动同步、不把旧检查点用于新实例；后续版本与能力判定不再有意义
        return _replace(result, outcome=OUTCOME_IDENTITY_CHANGED, consumer_behavior="stop_auto_sync",
                         old_checkpoint_reusable=False, error_code=OUTCOME_IDENTITY_CHANGED)
    if not shared:
        # 无共同版本：报告协议不兼容，MUST NOT 回退 ALP 导出 / 状态回写 / 模型拉取接口
        return _replace(result, outcome=OUTCOME_VERSION_MISMATCH, consumer_behavior="no_legacy_fallback",
                       legacy_alp_interfaces_called=False, error_code=OUTCOME_VERSION_MISMATCH)
    assets = (server.get("capabilities") or {}).get("assets") or {}
    resumable = bool(assets.get("resumable"))
    result = _replace(result, resume_enabled=resumable)
    if not resumable:
        # 缺少可选续传：整文件重试，不发 Range 请求；MUST NOT 视为错误
        result = _replace(result, consumer_behavior=OPTIONAL_DEGRADATIONS["resumable"], range_requests_issued=False)
    return result
