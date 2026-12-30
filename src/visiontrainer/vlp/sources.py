"""本机来源同步。连接和调用方由宿主显式登记；管理请求无法指定远端地址或凭据。"""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from threading import Event, Lock, Thread

from .client import VlpClient, VlpProtocolError, VlpTransportError
from .discovery import negotiate, validate_discovery
from .errors import VlpError
from .storage import SourceStore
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
        self._gap = False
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
            self._gap = saved.get("gap", False)
            if self._state:
                self._status = "local"
                self._state._check_cursor_binding(self._state.cursor_for())
            if self._expired():
                self._isolate("grant_expired")

    def _save(self):
        if self.store:
            self.store.save(self._state, self._updated, self._settings, self._gap)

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
        self._gap |= reason == "cursor_invalid"
        if self._settings["mode"] == "periodic" and reason in {
            "unauthorized", "forbidden", "grant_expired", "identity_changed", "version_mismatch"
        }:
            self._settings = {**self._settings, "mode": "manual"}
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
                "gap": self._gap or bool(self._state and self._state.last_gap),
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

    def inventory(self):
        with self._lock:
            if self._expired():
                self._isolate("grant_expired")
            if not self.store or not self._state:
                return []
            cached, held = self.store.inventory()
            return [dict(resource_id=r["resource_id"], task_id=r["task_id"], kind=r["kind"],
                         status=r["status"], observation_id=obs["observation_id"],
                         cached=r["resource_id"] in cached, held=(r["resource_id"], r.get("sha256")) in held)
                    for obs, r in self._resources()]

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
                    if state.narrowed_out and state.narrowed_out.intersection(
                        task["task_id"] for task in client.list_tasks()
                    ):
                        state.rebuild_baseline(client, recoverable_from=state.checkpoint,
                                               old_position=state.checkpoint)
                    if state.cursor is None:
                        visible = state.visible_tasks(client)
                        state.build_baseline(client, task_ids=visible)
                        state.task_ids = set(self._bindings)
                        state.narrowed_out = state.task_ids - visible
                    else:
                        state.catch_up(client, on_invalid=lambda: self._isolate("cursor_invalid"))
                    if self._expired():
                        self._isolate("grant_expired")
                    else:
                        self._state = state
                        self._status = "synced"
                        self._updated = datetime.now(timezone.utc).isoformat()
                        if self.store:
                            self._cache(client)
            except VlpTransportError:
                if self._status != "cursor_invalid":
                    self._status = "offline"
            except (VlpError, SyncError) as exc:
                self._isolate(exc.code)
            except (VlpProtocolError, ValueError, OSError, TypeError, KeyError, AttributeError):
                self._isolate("invalid_response")
            return self._summary()
        finally:
            self._lock.release()

    def _resources(self):
        for obs in self._state.index.values():
            for r in obs.get("resources", []):
                if r["task_id"] != obs["task_id"] or r["observation_id"] != obs["observation_id"]:
                    raise VlpProtocolError("资源归属不一致")
                yield obs, r

    def _download(self, client, r, *, context=None):
        rid, digest = r["resource_id"], r.get("sha256")
        if r["status"] != "available":
            return r["status"]
        if not digest or not r.get("version"):
            return "metadata_missing"
        data = self.store.read(rid, digest) if context is None else None
        got_download = data is None
        if got_download:
            if self._expired():
                raise VlpError("forbidden", "授权到期")
            try:
                got = client.fetch_resource(rid, if_match=r["version"])
            except VlpError as exc:
                if exc.code in ("forbidden", "unauthorized"):
                    raise
                return exc.code
            except VlpTransportError:
                return "offline"
            if got.version != r["version"]:
                return "version_mismatch"
            if not got.verified or got.sha256 != digest or got.kind != r["kind"]:
                return "integrity_error"
            data = got.data
        if len(data) != r.get("size_bytes"):
            return "integrity_error"
        if self._expired():
            raise VlpError("forbidden", "授权到期")
        if got_download:
            self.store.save_bytes(r, data, context=context)
        return "held" if context else "cached"

    def _cache(self, client):
        wanted = {"metadata": (), "thumbnail": ("thumbnail",), "original": ("full", "crop")}
        settings = self._settings
        resources = [r for obs, r in self._resources()
                     if r["kind"] in wanted[settings["overrides"].get(obs["task_id"], settings["detail"])]
                     and r["status"] in ("available", "pending")]
        self._state.pending_downloads = {r["resource_id"] for r in resources}
        self._save()
        for r in resources:
            if self._stop.is_set():
                break
            if self._download(client, r) == "cached":
                self._state.pending_downloads.discard(r["resource_id"])
        self._save()

    def hold(self, ids):
        with self._lock:
            if self._expired():
                self._isolate("grant_expired")
            if not self.store or not self._state or self._settings["mode"] == "off":
                return {rid: "unavailable" for rid in ids}
            resources = {r["resource_id"]: (obs, r) for obs, r in self._resources()}
            result = {}
            try:
                with self._connect() as client:
                    server = client.discover()
                    if validate_discovery(server) or server["role"] != "producer" or not negotiate(
                        registered={"instance_id": self.instance_id}, server=server
                    ).ok:
                        raise VlpError("identity_changed", "连接核验失败")
                    for rid in ids:
                        if rid not in resources:
                            result[rid] = "not_found"
                            continue
                        obs, r = resources[rid]
                        if r["kind"] not in ("full", "crop"):
                            result[rid] = "preview_only"
                            continue
                        # 复核当前授权和版本，不能仅凭旧缓存取得资产。
                        result[rid] = self._download(client, r, context=obs)
            except VlpError as exc:
                self._isolate(exc.code)
                return {rid: result.get(rid, exc.code) for rid in ids}
            except (VlpTransportError, VlpProtocolError):
                return {rid: result.get(rid, "unavailable") for rid in ids}
            return result

    def media(self, rid):
        with self._lock:
            if self._expired():
                self._isolate("grant_expired")
            if self.store and self._state:
                for _, r in self._resources():
                    if r["resource_id"] == rid and r["status"] == "available":
                        return self.store.read(rid, r.get("sha256"))
        return None
