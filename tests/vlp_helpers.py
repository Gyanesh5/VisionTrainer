"""VLP 测试助手：契约校验器、测试专用认证器、替身推理端、走通导出链路的夹具工厂。

契约校验器以 ``tests/vlp_contract/``（vrtoolkit @ f104c1fa 的逐字副本）为唯一真相源：跨文件 ``$ref``
经 ``referencing`` 注册表解析。测试专用认证器只是把一个请求头当作调用方标识——**不是**任何候选凭据
形式的实现，VLP §4.3 凭据形式未决，不得据此推断裁决。
"""

from __future__ import annotations

import hashlib
import httpx
import json
import sys
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

REPO_ROOT = Path(__file__).resolve().parent.parent
CONTRACT_ROOT = REPO_ROOT / "tests" / "vlp_contract"
STUB = str(REPO_ROOT / "tests" / "stub_trainer.py")
STUB_EXPORT = str(REPO_ROOT / "tests" / "stub_export.py")

# ---------------------------------------------------------------- 契约校验

_SCHEMAS: dict[str, dict] = {}
_REGISTRY: Registry | None = None


def schemas() -> dict[str, dict]:
    global _SCHEMAS
    if not _SCHEMAS:
        for p in sorted((CONTRACT_ROOT / "schemas").glob("*.json")):
            _SCHEMAS[p.name] = json.loads(p.read_text(encoding="utf-8"))
    return _SCHEMAS


def registry() -> Registry:
    global _REGISTRY
    if _REGISTRY is None:
        reg = Registry()
        for name, sch in schemas().items():
            res = Resource.from_contents(sch, default_specification=DRAFT202012)
            reg = reg.with_resource(sch["$id"], res)
            reg = reg.with_resource(name, res)
            reg = reg.with_resource(f"https://albert-robotics.github.io/vrtoolkit/vlp/schemas/{name}", res)
        _REGISTRY = reg
    return _REGISTRY


def validator(schema_name: str, *, subschema: str | None = None) -> Draft202012Validator:
    """按文件名取校验器；``subschema`` 形如 ``"/properties/code"`` 或 ``"#/$defs/stats"``。"""
    doc = schemas()[schema_name]
    if subschema:
        node = doc
        if subschema.startswith("#/"):
            for part in subschema[2:].split("/"):
                node = node[part]
            return Draft202012Validator(node, registry=registry())
        else:
            node = {"$ref": subschema, "$defs": doc.get("$defs", {})}
            # 以整个文件为根解析相对 $ref
            node = {"$ref": subschema}
            return Draft202012Validator(node, registry=registry().with_resource(
                f"https://albert-robotics.github.io/vrtoolkit/vlp/schemas/__wrap_{schema_name}",
                Resource.from_contents(doc, default_specification=DRAFT202012)))
    return Draft202012Validator(doc, registry=registry())


def contract_errors(instance: Any, schema_name: str, *, subschema: str | None = None) -> list[str]:
    """返回契约校验错误清单（空 = 合约）。"""
    return [f"{'/'.join(str(p) for p in e.absolute_path)}: {e.message}" for e in validator(schema_name, subschema=subschema).iter_errors(instance)]


def assert_contract(instance: Any, schema_name: str, *, subschema: str | None = None) -> None:
    errors = contract_errors(instance, schema_name, subschema=subschema)
    assert not errors, f"{schema_name} 不合约：{errors}"


def example(rel: str) -> dict:
    """读契约示例：返回 (去掉 ``$`` 元字段的实例本体, 原始用例)。``rel`` 可省略目录名（按子目录查）。"""
    path = CONTRACT_ROOT / "examples" / rel
    if not path.is_file():
        hits = [p for p in (CONTRACT_ROOT / "examples").glob(f"*/{rel}")]
        assert len(hits) == 1, f"契约示例不唯一或不存在：{rel}"
        path = hits[0]
    case = json.loads(path.read_text(encoding="utf-8"))
    return {k: v for k, v in case.items() if not k.startswith("$")}, case


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


ADMIN_ONLY_KEYS = frozenset({"run_uid", "deployment_id", "package_dir", "invalidated", "cleared"})


def face_view(admin: dict) -> dict:
    """管理视图 → 服务面（契约 release）视图：去掉本机账目字段后按契约校验。"""
    return {k: v for k, v in admin.items() if k not in ADMIN_ONLY_KEYS}


# ---------------------------------------------------------------- 测试专用认证器 / 策略

CALLER_HEADER = "X-Test-Caller"


class HeaderAuthenticator:
    """把 ``X-Test-Caller`` 头当调用方标识——仅供测试走通「已认证」路径，不代表任何候选凭据形式。"""

    def authenticate(self, request):
        return request.headers.get(CALLER_HEADER) or None


class AllowAllPolicy:
    """显式允许任何已认证调用方读取任何非草稿发布——**仅测试正向路径用**，按用例显式注入。

    生产缺省是 ``visiontrainer.vlp.distribution.DenyByDefault``（仅已认证不足以开放分发；反向分发
    身份待用户裁决）。夹具不把本策略接进应用启动：需要正向路径的用例自行调用 ``open_distribution``。
    """

    def allows(self, caller, release) -> bool:
        return True


def vlp_face(app):
    """取 /v1 子应用（策略与认证器挂它的 state）；没有子应用时退回主应用。"""
    return getattr(app.state, "vlp_app", None) or app


def open_distribution(app) -> None:
    """按用例显式注入允许读取的策略（裁决后的接点就是 ``vlp_face(app).state.vlp_policy``）。"""
    vlp_face(app).state.vlp_policy = AllowAllPolicy()


# ---------------------------------------------------------------- 应用工厂（含导出链路）

TRAINING_CFG = {
    "python": sys.executable, "trainer_entry": STUB, "export_entry": STUB_EXPORT,
    "check_occupancy": False,
}


def vlp_cfg(tmp_path: Path, *, instance_id: str = "trainer-main", public_base_url: str = "https://trainer.test:8600") -> dict:
    return {
        "training": {**TRAINING_CFG,
                     "db_url": f"sqlite:///{tmp_path / 'vlp.db'}",
                     "runs_dir": str(tmp_path / "runs"),
                     "datasets_dir": str(tmp_path / "datasets"),
                     "model_lib_dir": str(tmp_path / "models"),
                     "release_dir": str(tmp_path / "releases")},
        "vlp": {"instance_id": instance_id, "public_base_url": public_base_url},
        "llm": {"base_url": "http://127.0.0.1:9/v1", "api_key": "test-key"},
        "notifications": {"desktop": False},
    }


_DS_COUNTER = iter(range(1, 10_000))


def trained_run_uid(client, datasets_root, detect_source, *, name: str | None = None) -> str:
    """走 stub 训练链路得到一个 done 的 Run（与 test_m5_deploy 同款）；每次调用建一个独立数据集。"""
    import time

    from conftest import build_dataset

    ds_name = name or f"vlp-ds-{next(_DS_COUNTER)}"
    build_dataset(ds_name, "detect", str(detect_source), ratio=0.8, seed=42)
    r = client.post("/api/v1/tasks", json={"name": "vlp-src", "base_model": "yolo11n", "dataset": ds_name, "epochs": 1})
    assert r.status_code == 200, r.text
    task_id = r.json()["id"]
    deadline = time.time() + 20
    while time.time() < deadline:
        t = client.get(f"/api/v1/tasks/{task_id}").json()
        if t["status"] == "done":
            return t["runs"][0]["uid"]
        time.sleep(0.2)
    raise TimeoutError("训练未在时限内完成")


def deployed(client, run_uid: str) -> int:
    """一键部署并等待导出完成，返回 deployment_id。"""
    import time

    r = client.post(f"/api/v1/runs/{run_uid}/deploy", json={})
    assert r.status_code == 200, r.text
    dep_id = r.json()["deployment_id"]
    deadline = time.time() + 20
    while time.time() < deadline:
        dep = next(d for d in client.get("/api/v1/deployments").json()["deployments"] if d["deployment_id"] == dep_id)
        if dep["verification"].get("status") != "exporting":
            return dep_id
        time.sleep(0.2)
    raise TimeoutError("导出未在时限内完成")


def create_draft(client, deployment_id: int, **overrides) -> dict:
    body = {"deployment_id": deployment_id, "model_family_id": "fam-plate", "model_id": "mdl-plate",
            "model_version_id": "mv-plate-1", "target": {"kind": "explicit_generic"}}
    body.update(overrides)
    r = client.post("/api/v1/vlp/releases", json=body)
    assert r.status_code == 201, r.text
    return r.json()


def transition(client, release_id: str, to: str, **body) -> dict:
    r = client.post(f"/api/v1/vlp/releases/{release_id}/transition", json={"to": to, **body})
    assert r.status_code == 200, r.text
    return r.json()


def published_release(client, datasets_root, detect_source, **overrides) -> dict:
    run_uid = trained_run_uid(client, datasets_root, detect_source)
    dep_id = deployed(client, run_uid)
    draft = create_draft(client, dep_id, **overrides)
    return transition(client, draft["release_id"], "published")


# ---------------------------------------------------------------- 替身推理端（wire 形状，走 httpx.MockTransport）



def _obs(oid: str, task: str, seq_captured: str = "2026-12-28T07:00:00+08:00", resources: list | None = None) -> dict:
    return {"observation_id": oid, "task_id": task, "captured_at": seq_captured,
            "context": {"model_version_id": "mv-defect-v3", "classes": ["ok", "defect"]},
            "resources": resources if resources is not None else [
                {"resource_id": f"res-{oid}", "task_id": task, "observation_id": oid, "kind": "full", "status": "pending"}],
            "per_capture": "missing", "final_decision": {"outcome": "ok"}}


class FakeProducer:
    """推理端替身：按契约 wire 形状回应目录 / 资源 / 同步（参照 vrtoolkit kit/sync.ChangeLog，改为 HTTP 形状）。

    - 变化按到达顺序编号（seq），保留期 ``retention`` 可收紧（模拟离线期间积压被清理）；
    - 基线是截至 ``change_start`` 的数据快照（delete / moved_out 为墓碑）；
    - 游标位置 ``opq:seq:<n>``，越过保留期 → 409 cursor_invalid + recoverable_from；超前 → 400；
    - 绑定核对：游标 instance_id / caller / query 与请求不符 → 409 cursor_invalid；
    - 资源四态：available（带描述头）/ pending → 409 not_ready / write_failed → 500 / expired → 410。
    """

    def __init__(self, *, instance_id="site-a", retention: int | None = None, resumable=True, feedback=False):
        self.instance_id = instance_id
        self.retention = retention
        self.resumable = resumable
        self.feedback = feedback
        self.log: list[dict] = []
        self.tasks = {"task-a": "托盘外观检测", "task-b": "扫码定位"}
        self.resources: dict[str, dict] = {}
        self.blobs: dict[str, bytes] = {}
        self.calls: list[tuple[str, dict]] = []
        self.status_override: dict[str, int] = {}

    # ---- 写入（推理端内部）
    def _resources_of(self, oid: str) -> list[dict]:
        return [dict(v) for v in self.resources.values() if v.get("observation_id") == oid]

    def upsert(self, oid, task="task-a", seq_captured="2026-12-28T07:00:00+08:00", **res):
        self.resources.setdefault(f"res-{oid}", {"resource_id": f"res-{oid}", "task_id": task, "observation_id": oid,
                                                 "kind": "full", "status": "pending"})
        self.resources[f"res-{oid}"].update(res)
        self.log.append({"seq": len(self.log), "op": "upsert", "observation": _obs(oid, task, seq_captured, self._resources_of(oid))})
        return self.log[-1]

    def delete(self, oid, task="task-a"):
        self.log.append({"seq": len(self.log), "op": "delete", "target": {"observation_id": oid, "task_id": task}})

    def resource_expired(self, oid, task="task-a"):
        self.resources[f"res-{oid}"]["status"] = "expired"
        self.log.append({"seq": len(self.log), "op": "resource_expired", "observation": _obs(oid, task, resources=self._resources_of(oid))})

    def feedback_event(self, fid, oid, revision, state="active", task="task-a"):
        self.log.append({"seq": len(self.log), "op": "feedback", "feedback": {
            "feedback_id": fid, "observation_id": oid, "task_id": task, "producer": "plc-3", "type": "grasp_failed",
            "revision": revision, "state": state, "occurred_at": "2026-12-28T08:00:05+08:00"}})

    def trim_to(self, retention: int):
        self.retention = retention

    def earliest(self) -> int:
        return 0 if self.retention is None else max(0, len(self.log) - self.retention)

    # ---- 读（HTTP 处理）
    def _cursor_check(self, cursor: dict, caller: str):
        """服务方绑定核对（§4.2 / §8.4）：来源、调用方、查询范围逐一吻合；任一不符即 cursor_invalid。"""
        if cursor.get("instance_id") != self.instance_id or cursor.get("caller") != caller:
            return {"code": "cursor_invalid", "message": "游标签发的来源或调用方与本请求不符", "request_id": "r", "recoverable_from": "opq:seq:0"}
        if set(cursor.get("query", {}).get("task_ids", [])) != set(cursor.get("scope", {}).get("task_ids", [])):
            return {"code": "cursor_invalid", "message": "游标查询条件不在签发范围内", "request_id": "r", "recoverable_from": "opq:seq:0"}
        return None

    def handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        q: dict[str, list[str]] = {}
        for k, v in request.url.params.multi_items():
            q.setdefault(k, []).append(v)
        self.calls.append((path, q))
        rid = "req-" + str(len(self.calls))
        caller = request.headers.get(CALLER_HEADER, "trainer-main")

        def json_(body, status=200, headers=None):
            return httpx.Response(status, json=body, headers={"X-Request-Id": rid, **(headers or {})})

        def err(code, message, status, **extra):
            return json_({"code": code, "message": message, "request_id": rid, **extra}, status)

        if path == "/v1/discovery":
            return json_({"instance_id": self.instance_id, "role": "producer", "protocol_versions": ["1.0"],
                          "capabilities": {"catalog": {"max_page_size": 200}, "assets": {"resumable": self.resumable},
                                           "sync": {"max_page_size": 500}, **({"feedback": {}} if self.feedback else {})}})
        if path == "/v1/tasks":
            return json_({"tasks": [{"task_id": k, "name": v} for k, v in self.tasks.items()]})
        if path == "/v1/observations/stats":
            return json_({"observation_total": len({c.get("observation", c.get("target", {})).get("observation_id") for c in self.log if c["op"] != "feedback"})})
        if path == "/v1/observations":
            items = [c["observation"] for c in self.log if c["op"] == "upsert"]
            return json_({"items": items, "next": None, "stats": {"observation_total": len(items)},
                          "time_conventions": {"unit": "ms", "timezone_basis": "offset-in-timestamp", "range_bounds": "[start, end)"},
                          "sort": [{"field": "observation_id", "order": "asc"}]})
        if path == "/v1/sync/baseline":
            tasks = q.get("task_ids") or sorted(self.tasks)
            offset = int("".join(ch for ch in (q.get("position") or ["0"])[0] if ch.isdigit()) or 0)
            cut = len(self.log)  # 快照 = 当前日志（替身每页都取同一时刻；分页期间的写入不进入本轮）
            latest: dict[str, dict | None] = {}
            for c in self.log[:cut]:
                if c["op"] in ("upsert", "resource_expired") and c["observation"]["task_id"] in tasks:
                    latest[c["observation"]["observation_id"]] = c["observation"]
                elif c["op"] in ("delete", "moved_out") and c["target"]["task_id"] in tasks:
                    latest[c["observation_id"] if "observation_id" in c else c["target"]["observation_id"]] = None
            ordered = [o for o in (latest[k] for k in sorted(latest)) if o]
            page_size = int((q.get("page_size") or ["100"])[0])
            window = ordered[offset: offset + page_size]
            nxt = str(offset + page_size) if offset + page_size < len(ordered) else None
            return json_({"items": window, "next": nxt, "stats": {"observation_total": len(ordered)},
                          "change_start": {"instance_id": self.instance_id, "caller": caller,
                                           "scope": {"kind": "task_list", "site_id": self.instance_id, "task_ids": sorted(tasks)},
                                           "query": {"task_ids": sorted(tasks)}, "position": f"opq:seq:{cut}"}})
        if path == "/v1/sync/changes":
            cursor = {"instance_id": (q.get("cursor[instance_id]") or [""])[0], "caller": (q.get("cursor[caller]") or [""])[0],
                      "position": (q.get("cursor[position]") or [""])[0],
                      "query": {"task_ids": q.get("cursor[query][task_ids]", [])},
                      "scope": {"kind": (q.get("cursor[scope][kind]") or [""])[0], "site_id": (q.get("cursor[scope][site_id]") or [""])[0],
                                "task_ids": q.get("cursor[scope][task_ids]", [])}}
            bad = self._cursor_check(cursor, caller)
            if bad:
                return json_({**bad, "retryable": False}, 409)
            pos = cursor["position"]
            parts = pos.split(":")
            if len(parts) != 3 or parts[:2] != ["opq", "seq"] or not parts[2].isdigit():
                return err("cursor_invalid", f"游标位置不可解析：{pos}", 409, recoverable_from="opq:seq:0", retryable=False)
            seq = int(parts[2])
            if seq < self.earliest():
                return err("cursor_invalid", f"游标位置 {seq} 已越过保留期", 409, recoverable_from=f"opq:seq:{self.earliest()}", retryable=False)
            if seq > len(self.log):
                return err("cursor_invalid", f"游标位置 {seq} 超前于变化日志末尾", 409, recoverable_from=f"opq:seq:{len(self.log)}", retryable=False)
            limit = int((q.get("page_size") or ["100"])[0])
            window = self.log[seq: seq + limit]
            has_more = seq + limit < len(self.log)
            nxt = f"opq:seq:{seq + limit}" if has_more else None
            return json_({"changes": window, "next": nxt, "has_more": has_more})
        if path == "/v1/resources:batch":
            ids = json.loads(request.content)["resource_ids"]
            items = []
            for i in ids:
                d = self.resources.get(i)
                if d is None:
                    items.append({"resource_id": i, "status": "expired", "code": "expired", "retryable": False})
                elif d["status"] == "available":
                    items.append({"resource_id": i, "status": "available", "descriptor": d})
                else:
                    code = {"pending": "not_ready", "write_failed": "write_failed", "expired": "expired"}[d["status"]]
                    items.append({"resource_id": i, "status": d["status"], "code": code, "retryable": d["status"] == "pending"})
            return json_({"items": items})
        if path.startswith("/v1/resources/"):
            rid_ = path.rsplit("/", 1)[1]
            if rid_ in self.status_override:
                return err("forbidden", "资源不在授权范围内", self.status_override[rid_], retryable=False)
            d = self.resources.get(rid_)
            if d is None:
                return err("not_found", "资源不存在", 404, retryable=False)
            if d["status"] == "pending":
                return err("not_ready", "图片仍在异步写入", 409, retryable=True)
            if d["status"] == "write_failed":
                return err("write_failed", "图片写入失败", 500, retryable=False)
            if d["status"] == "expired":
                return err("expired", "保留期届满", 410, retryable=False)
            data = self.blobs.get(rid_, b"")
            return httpx.Response(200, content=data, headers={"X-Request-Id": rid, "X-VLP-Resource-Version": d.get("version", "v1"),
                                                              "X-VLP-Resource-Sha256": d["sha256"], "X-VLP-Resource-Kind": d["kind"],
                                                              "Content-Length": str(len(data))})
        return err("not_found", "未知路径", 404, retryable=False)

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    def make_available(self, rid: str, data: bytes):
        d = self.resources[rid]
        d.update({"status": "available", "width": 640, "height": 480, "format": "image/png", "size_bytes": len(data),
                  "sha256": sha256(data), "version": "v1"})
        self.blobs[rid] = data

    def make_thumbnail_only(self, rid: str, data: bytes):
        """原图过期、只剩缩略图可读（§7.1 预览不代替原图）。"""
        d = self.resources[rid]
        d.update({"status": "expired"})
        self.resources[f"{rid}-thumb"] = {"resource_id": f"{rid}-thumb", "task_id": d["task_id"], "observation_id": d["observation_id"],
                                          "kind": "thumbnail", "parent_resource_id": rid}
        self.make_available(f"{rid}-thumb", data)
