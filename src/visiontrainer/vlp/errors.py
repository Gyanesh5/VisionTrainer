"""VLP 公共错误体（契约 ``schemas/error.schema.json``）。

两端共用同一形状：``{code, message, request_id, retryable?, details?}``，顶层封闭（不得多出键）。
本模块既是服务面（``api/vlp.py``）的发射端，也是消费端（``client.py``）的解析端——同一张
``CODES`` 表与同一套 ``clean`` 约束两边复用，避免「服务方多写一个键、消费方拒收」的漂移。

``details`` 的开放字段受契约递归约束：任意深度的对象键名不得含 url / href / address / token /
secret / password（不区分大小写），字符串值不得形如 URL——错误体 MUST NOT 携带可用于越权下载的
地址或凭据（spec §4.2）。``error_body`` 在构造时即校验，服务端写错键名直接 ``ValueError``，
不让不合规的错误体上线。

契约缺口（登记于 docs/vlp-deviations.md）：OpenAPI 把 503 列为「服务暂不可用」，但 ``code`` 枚举
没有「unavailable」；本实现以 ``not_ready`` + ``retryable=false`` + 说明文字承载 503。
"""

from __future__ import annotations

import re
from typing import Any

CODES: frozenset[str] = frozenset({
    "unauthorized", "forbidden", "not_found", "expired", "not_ready", "write_failed",
    "cursor_invalid", "version_mismatch", "identity_changed", "rate_limited", "bad_request",
})

# 错误码 → 缺省 HTTP 状态（服务面发射用；消费端以实际收到的状态为准）
HTTP_STATUS: dict[str, int] = {
    "unauthorized": 401,
    "forbidden": 403,
    "not_found": 404,
    "expired": 410,
    "not_ready": 409,
    "write_failed": 500,
    "cursor_invalid": 409,
    "version_mismatch": 400,
    "identity_changed": 409,
    "rate_limited": 429,
    "bad_request": 400,
}

# 可原样重试的码：rate_limited / not_ready 通常为 true；其余缺省 false（契约字段说明）
RETRYABLE: dict[str, bool] = {
    "rate_limited": True,
    "not_ready": True,
}

# 与 error.schema.json 的 patternProperties / clean_value 同源的正则（逐字对照，勿改义）
_FORBIDDEN_KEY = re.compile(
    r"^(?!.*([uU][rR][lL]|[hH][rR][eE][fF]|[aA][dD][dD][rR][eE][sS][sS]|[tT][oO][kK][eE][nN]"
    r"|[sS][eE][cC][rR][eE][tT]|[pP][aA][sS][sS][wW][oO][rR][dD])).+$"
)
_URL_LIKE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")


def key_is_clean(key: str) -> bool:
    """对象键名是否允许出现在 details 内（非空且不含地址 / 凭据词）。"""
    return isinstance(key, str) and _FORBIDDEN_KEY.match(key) is not None


def value_is_clean(value: Any) -> bool:
    """任意深度的值是否合约：字符串不得形如 URL；对象键名逐层受 ``key_is_clean`` 约束。"""
    if value is None or isinstance(value, (bool, int, float)):
        return True
    if isinstance(value, str):
        return _URL_LIKE.match(value) is None
    if isinstance(value, list):
        return all(value_is_clean(v) for v in value)
    if isinstance(value, dict):
        return all(key_is_clean(k) and value_is_clean(v) for k, v in value.items())
    return False


class VlpError(Exception):
    """VLP 公共错误（服务面与消费端同形）。

    Attributes:
        code: 公共错误码（``CODES`` 之一）。
        message: 人读说明；MUST NOT 含地址、凭据或范围外对象的内容。
        request_id: 服务方为本次请求分配的追踪标识。
        retryable: 同一请求可否原样重试。
        details: 结构化补充（逐层 clean）。
        http_status: 消费端收到的 HTTP 状态；服务面发射时按 ``HTTP_STATUS``。
        recoverable_from: ``cursor_invalid`` 专属的可恢复边界（位置编码），其余码为 None。
    """

    def __init__(self, code: str, message: str, *, request_id: str = "", retryable: bool | None = None,
                 details: dict | None = None, http_status: int | None = None,
                 recoverable_from: str | None = None) -> None:
        super().__init__(message)
        if code not in CODES:
            raise ValueError(f"非 VLP 公共错误码：{code!r}")
        self.code = code
        self.message = message
        self.request_id = request_id
        self.retryable = RETRYABLE.get(code, False) if retryable is None else retryable
        self.details = details
        self.http_status = http_status if http_status is not None else HTTP_STATUS.get(code, 400)
        self.recoverable_from = recoverable_from

    def body(self, *, extra: dict | None = None) -> dict:
        """按 error.schema.json 序列化；``extra`` 只允许契约定义的附加键（如 recoverable_from）。"""
        out: dict[str, Any] = {"code": self.code, "message": self.message, "request_id": self.request_id}
        out["retryable"] = self.retryable
        if self.details is not None:
            out["details"] = self.details
        for k, v in (extra or {}).items():
            out[k] = v
        return out


def parse_error_body(body: Any, *, http_status: int | None = None) -> VlpError | None:
    """消费端：把响应体解析为 ``VlpError``；形状不合约返回 None（调用方按协议错误处理）。"""
    if not isinstance(body, dict):
        return None
    code, message, request_id = body.get("code"), body.get("message"), body.get("request_id")
    if code not in CODES or not isinstance(message, str) or not message or not isinstance(request_id, str) or not request_id:
        return None
    retryable = body.get("retryable")
    if retryable is not None and not isinstance(retryable, bool):
        return None
    details = body.get("details")
    if details is not None and (not isinstance(details, dict) or not value_is_clean(details)):
        return None
    recoverable = body.get("recoverable_from")
    if code == "cursor_invalid":
        if not isinstance(recoverable, str) or not recoverable:
            return None  # 游标失效 MUST 带可恢复边界（sync.yaml CursorInvalidError）
    elif "recoverable_from" in body:
        return None
    allowed = {"code", "message", "request_id", "retryable", "details"} | ({"recoverable_from"} if code == "cursor_invalid" else set())
    if set(body) - allowed:
        return None
    return VlpError(code, message, request_id=request_id, retryable=retryable, details=details,
                    http_status=http_status, recoverable_from=recoverable)


def error_body(code: str, message: str, request_id: str, *, retryable: bool | None = None,
               details: dict | None = None, extra: dict | None = None) -> dict:
    """服务面：构造合规错误体；任何不合规（空 message / 脏 details）直接 ``ValueError``。"""
    if code not in CODES:
        raise ValueError(f"非 VLP 公共错误码：{code!r}")
    if not isinstance(message, str) or not message or not isinstance(request_id, str) or not request_id:
        raise ValueError("错误体须有非空 message 与 request_id")
    if details is not None and not value_is_clean(details):
        raise ValueError("details 含地址 / 凭据键名或 URL 形值，不得进入错误体")
    return VlpError(code, message, request_id=request_id, retryable=retryable, details=details).body(extra=extra)
