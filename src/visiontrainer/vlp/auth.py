"""分发面认证接入点（spec §4.2「授权绑定调用方」「缺策略关闭」；§4.3 凭据形式**未决**）。

契约把「通道层凭据形式」列为待人工裁决项（候选：预共享令牌 / 密码换会话令牌 / 双向 TLS / HMAC
签名），并要求实现「不得因契约省略 ``security`` 而放行匿名请求」。本仓不猜裁决：

- ``Authenticator`` 是裁决后的接入点——实现 ``authenticate(request) -> caller | None``，返回已认证
  的调用方标识；``None`` 即未认证。
- ``FailClosed`` 是**缺省**：未配置任何认证器时，分发面每一次数据读取都 401 ``unauthorized``。
  只有发现可响应（发现 MUST NOT 授予数据访问权）。
- 认证器经 ``create_app(cfg, vlp_authenticator=...)`` 注入并挂在 ``app.state.vlp_authenticator``；
  本批不提供任何具体凭据实现（预共享令牌等），随裁决另行交付。

调用方标识（caller）同时是 ``DistributionPolicy`` 的输入；「反向分发身份」未决前分发面缺省关闭
（``distribution.DenyByDefault``），仅已认证不足以读取任何发布。
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from fastapi import Request

from .errors import VlpError


@runtime_checkable
class Authenticator(Protocol):
    """凭据形式裁决后的接入点：返回已认证调用方标识，或 None（未认证 → 401）。"""

    def authenticate(self, request: Request) -> str | None: ...


class FailClosed:
    """缺省认证器：任何请求都视为未认证（spec §4.2「缺策略关闭」）。"""

    def authenticate(self, request: Request) -> str | None:
        return None


def authenticator_from(app) -> Authenticator:
    """取挂在 ``app.state.vlp_authenticator`` 的认证器；未配置即 ``FailClosed``。"""
    auth = getattr(app.state, "vlp_authenticator", None)
    return auth if auth is not None else FailClosed()


def require_caller(request: Request, authenticator: Authenticator, *, request_id: str) -> str:
    """分发面数据读取的统一前置：未认证一律 401，不回退、不放行。"""
    caller = authenticator.authenticate(request)
    if not isinstance(caller, str) or not caller:
        raise VlpError("unauthorized", "凭据缺失或无效", request_id=request_id, retryable=False)
    return caller
