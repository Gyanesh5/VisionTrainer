"""本机手动同步。连接和调用方由宿主显式登记；管理请求无法指定远端地址或凭据。"""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from threading import Event, Lock, Thread

from .storage import SourceStore

from .client import VlpClient, VlpProtocolError, VlpTransportError
from .discovery import negotiate, validate_discovery
from .errors import VlpError
from .sync import SyncError, SyncState


class Source:
    """每个来源独占同步状态。映射从推理任务到视觉任务集合，不依据名称或模型推断。"""

    def __init__(self, instance_id: str, caller: str, bindings: dict[str, set[str]],
                 connect: Callable[[], VlpClient], *, expires_at: datetime | None = None,
                 storage_dir: Path | None = None, grant_id: str | None = None):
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
        self._stop, self._wake = Event(), Event()
        self._thread = None
        self._settings = {"mode": "manual", "interval": 300, "detail": "thumbnail", "overrides": {}}
        self.store = None
        if storage_dir is not None:
            if not grant_id:
                raise ValueError("持久化须提供宿主授权范围标识")
            self.store = SourceStore(storage_dir, instance_id, caller, bindings, grant_id)
            saved = self.store.load()
            self._settings = saved.get("settings", self._settings)
            self._state = saved.get("snapshot")
            self._updated = saved.get("updated")
            if self._state:
                self._status = "local"
                self._state._check_cursor_binding(self._state.cursor_for())
            if self._expired():
                self._isolate("grant_expired")

    def _save(self):
        if self.store:
            self.store.save(self._state, self._updated, self._settings)

    def configure(self, mode, interval, detail, overrides):
        levels = {"metadata", "thumbnail", "original"}
        if (mode not in {"off", "manual", "periodic"} or not 1 <= interval <= 86400
                or detail not in levels or set(overrides) - self._bindings.keys()
                or set(overrides.values()) - levels):
            raise ValueError("同步配置无效")
        with self._lock:
            self._settings = dict(mode=mode, interval=interval, detail=detail, overrides=dict(overrides))
            self._save()
            self._wake.set()
            return self._summary()

    def start(self):
        self._stop.clear()
        self._thread = Thread(target=self._run, daemon=True, name="vlp-source")
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._wake.set()
        self._thread.join()

    def _run(self):
        while not self._stop.is_set():
            self._wake.clear()
            if self._stop.is_set():
                return
            settings = self._settings
            if settings["mode"] == "periodic":
                self.sync(automatic=True)
                self._wake.wait(settings["interval"])
            else:
                self._wake.wait()

    def _expired(self) -> bool:
        return self._expires_at is not None and datetime.now(timezone.utc) >= self._expires_at

    def _isolate(self, reason: str) -> None:
        self._status = reason
        self._state = None
        self._save()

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
                "settings": deepcopy(self._settings), "persistent": bool(self.store),
                "tasks": sorted(self._bindings), "pending": len(self._state.pending_downloads) if self._state else 0,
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

    def sync(self, *, automatic=False) -> dict:
        if not self._lock.acquire(blocking=False):
            return {"instance_id": self.instance_id, "status": "syncing"}
        try:
            if self._expired():
                self._isolate("grant_expired")
                return self._summary()
            mode = self._settings["mode"]
            if mode == "off" or (automatic and mode != "periodic"):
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
                    state = deepcopy(self._state) or SyncState(self.instance_id, self._caller, set(self._bindings))
                    state.catch_up(client)
                    if self._expired():
                        self._isolate("grant_expired")
                    else:
                        self._state = state
                        self._status = "synced"
                        self._updated = datetime.now(timezone.utc).isoformat()
                        self._save()
            except VlpTransportError:
                self._status = "offline"
            except (VlpError, SyncError) as exc:
                self._isolate(exc.code)
            except (VlpProtocolError, ValueError, OSError, TypeError, KeyError, AttributeError):
                self._isolate("invalid_response")
            return self._summary()
        finally:
            self._lock.release()
