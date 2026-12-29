"""本机手动同步。连接和调用方由宿主显式登记；管理请求无法指定远端地址或凭据。"""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from datetime import datetime, timezone
from threading import Lock

from .client import VlpClient, VlpProtocolError, VlpTransportError
from .discovery import negotiate, validate_discovery
from .errors import VlpError
from .sync import SyncError, SyncState


class Source:
    """每个来源独占同步状态。映射从推理任务到视觉任务集合，不依据名称或模型推断。"""

    def __init__(self, instance_id: str, caller: str, bindings: dict[str, set[str]],
                 connect: Callable[[], VlpClient], *, expires_at: datetime | None = None):
        if not instance_id or not caller or not bindings or any(
            not k or not v or not all(v) for k, v in bindings.items()
        ):
            raise ValueError("须显式登记实例、调用方与任务映射")
        if expires_at is not None and expires_at.utcoffset() is None:
            raise ValueError("授权到期时间须带时区")
        self.instance_id = instance_id
        self._caller = caller
        self._bindings = {k: frozenset(v) for k, v in bindings.items()}
        self._connect = connect
        self._expires_at = expires_at
        self._lock = Lock()
        self._state = None
        self._status = "pending"
        self._updated = None

    def _expired(self) -> bool:
        return self._expires_at is not None and datetime.now(timezone.utc) >= self._expires_at

    def _isolate(self, reason: str) -> None:
        self._status = reason
        self._state = None

    def summary(self) -> dict:
        if not self._lock.acquire(blocking=False):
            return {"instance_id": self.instance_id, "status": "syncing"}
        try:
            if self._expired():
                self._isolate("grant_expired")
            return self._summary()
        finally:
            self._lock.release()

    def _summary(self) -> dict:
        return {"instance_id": self.instance_id, "status": self._status, "last_sync": self._updated,
                "count": len(self._state.index) if self._state else 0,
                "gap": bool(self._state and self._state.last_gap),
                "excluded_tasks": sorted(self._state.narrowed_out) if self._state else []}

    def observations(self, visual_task_id: str) -> list[dict]:
        if not self._lock.acquire(blocking=False):
            return []
        try:
            if self._expired():
                self._isolate("grant_expired")
            if self._state is None:
                return []
            return [{"instance_id": self.instance_id, "observation": deepcopy(obs)}
                    for obs in self._state.index.values() if visual_task_id in self._bindings[obs["task_id"]]]
        finally:
            self._lock.release()

    def sync(self) -> dict:
        if not self._lock.acquire(blocking=False):
            return {"instance_id": self.instance_id, "status": "syncing"}
        try:
            if self._expired():
                self._isolate("grant_expired")
                return self._summary()
            try:
                with self._connect() as client:
                    server = client.discover()
                    if validate_discovery(server) or server["role"] != "producer":
                        raise VlpProtocolError("发现响应无效")
                    result = negotiate(registered={"instance_id": self.instance_id}, server=server)
                    if not result.ok:
                        self._isolate(result.outcome)
                        return self._summary()
                    state = self._state or SyncState(self.instance_id, self._caller, set(self._bindings))
                    state.catch_up(client)
                    if self._expired():
                        self._isolate("grant_expired")
                    else:
                        self._state = state
                        self._status = "synced"
                        self._updated = datetime.now(timezone.utc).isoformat()
            except VlpTransportError:
                self._status = "offline"
            except (VlpError, SyncError) as exc:
                self._isolate(exc.code)
            except (VlpProtocolError, ValueError, OSError, TypeError, KeyError, AttributeError):
                self._isolate("invalid_response")
            return self._summary()
        finally:
            self._lock.release()
