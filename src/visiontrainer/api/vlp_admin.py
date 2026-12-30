"""VLP 发布管理面（本机 ``/api/v1/vlp``，与 ``/vlp`` 服务面隔离）——薄层，业务在 ``vlp/distribution.py``。

人工在环：草稿由工程师从一次导出部署创建并显式声明模型身份（族 / 模型 / 版本——MUST NOT 从文件名
推断），再经 ``transition`` 发布、弃用、撤回、归档；每次变更记修订、时间与原因。本面是平台自身的
管理接口，沿用 docs/api.md 的错误信封；对推理端只读的契约形状在 ``api/vlp.py``。
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel

from ..vlp import distribution as dist
from ..vlp.errors import VlpError

router = APIRouter(prefix="/vlp", tags=["vlp"])


class Target(BaseModel):
    kind: str  # explicit_generic / allow_list
    site_ids: list[str] = []
    forbidden_site_ids: list[str] = []


class CreateBody(BaseModel):
    deployment_id: int
    model_family_id: str
    model_id: str
    model_version_id: str
    target: Target
    evaluation: str | None = None
    training_source: str | None = None
    release_id: str | None = None


class TransitionBody(BaseModel):
    to: str
    reason: str | None = None
    replaced_by_release_id: str | None = None


class TargetBody(BaseModel):
    target: Target
    reason: str | None = None


def _manager(request: Request):
    return request.app.state.manager


def _maps_errors(fn):
    """ReleaseError / VlpError → 统一错误信封（docs/api.md）；其余异常原样上抛。"""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except dist.ReleaseError as exc:
            raise HTTPException(status_code=exc.status,
                                detail={"error": {"code": exc.code, "message": exc.message, "detail": {}}})
        except VlpError as exc:
            raise HTTPException(status_code=exc.http_status,
                                detail={"error": {"code": exc.code, "message": exc.message, "detail": {}}})

    return wrapper


def _admin_view(rec) -> dict:
    """管理视图 = 契约 release 形状 + 本机账目字段（run / deployment / 包目录 / 清理标注）。"""
    from ..vlp.distribution import release_view

    return {**release_view(rec),
            "run_uid": rec.run_uid, "deployment_id": rec.deployment_id, "package_dir": rec.package_dir,
            "invalidated": rec.invalidated_at is not None, "cleared": rec.cleared_at is not None}


@router.get("/releases")
def list_releases(request: Request, include_draft: bool = True):
    """本机全量清单（含草稿）——推理端只见非草稿（``GET /v1/releases``）。"""
    with _manager(request).Session() as s:
        return {"releases": [_admin_view(r) for r in dist.list_releases(s, include_draft=include_draft)]}


@router.post("/releases", status_code=201)
@_maps_errors
def create_release(body: CreateBody, request: Request):
    """由导出部署创建草稿：复制产物为不可变包 + 生成 manifest.yaml + 自检；失败不落记录、不覆盖。"""
    # 包根随注入配置（测试换址）；未注入时 distribution 回退盘上 config 的 training.release_dir
    release_dir = ((getattr(request.app.state, "cfg", {}) or {}).get("training") or {}).get("release_dir")
    root = Path(release_dir).expanduser() / "vlp" if release_dir else None
    with _manager(request).Session() as s:
        rec = dist.create_draft(s, deployment_id=body.deployment_id, model_family_id=body.model_family_id,
                                model_id=body.model_id, model_version_id=body.model_version_id,
                                target=body.target.model_dump(), evaluation=body.evaluation,
                                training_source=body.training_source, release_id=body.release_id,
                                actor="engineer", package_root=root)
        return _admin_view(rec)


@router.get("/releases/{release_id}")
@_maps_errors
def get_release(release_id: str, request: Request):
    with _manager(request).Session() as s:
        rec = dist.get(s, release_id, include_draft=True)
        if rec is None:
            raise dist.ReleaseError("not_found", f"发布不存在：{release_id}", 404)
        return _admin_view(rec)


@router.post("/releases/{release_id}/transition")
@_maps_errors
def transition(release_id: str, body: TransitionBody, request: Request):
    """人工发布 / 弃用 / 撤回 / 归档（spec §10.3 迁移表；非法迁移 409）。"""
    with _manager(request).Session() as s:
        return _admin_view(dist.transition(s, release_id, body.to, reason=body.reason,
                                           actor="engineer", replaced_by_release_id=body.replaced_by_release_id))


@router.put("/releases/{release_id}/target")
@_maps_errors
def set_target(release_id: str, body: TargetBody, request: Request):
    """修订目标准入（策略按修订变化）。"""
    with _manager(request).Session() as s:
        return _admin_view(dist.set_target(s, release_id, body.target.model_dump(), actor="engineer",
                                           reason=body.reason))


@router.get("/releases/{release_id}/events")
@_maps_errors
def release_events(release_id: str, request: Request):
    """修订账本：每次状态 / 策略变化的修订号、前后状态、原因、时间。"""
    from ..db.models import VlpReleaseEvent

    with _manager(request).Session() as s:
        rec = dist.get(s, release_id, include_draft=True)
        if rec is None:
            raise dist.ReleaseError("not_found", f"发布不存在：{release_id}", 404)
        rows = (s.query(VlpReleaseEvent).filter(VlpReleaseEvent.release_id == release_id)
                .order_by(VlpReleaseEvent.id).all())
        return {"release_id": release_id, "events": [
            {"revision": e.revision, "from_state": e.from_state, "to_state": e.to_state, "kind": e.kind,
             "reason": e.reason, "actor": e.actor,
             "created_at": e.created_at.isoformat(timespec="seconds") if e.created_at else None} for e in rows]}


@router.get("/admission-preview")
@_maps_errors
def admission_preview(site_id: str, kind: str, site_ids: Annotated[list[str] | None, Query()] = None,
                      forbidden_site_ids: Annotated[list[str] | None, Query()] = None):
    """目标准入预览（spec §10.4：明确禁止优先于允许）——管理面给人看，推理端首次切入前自行复核。"""
    target = dist.validate_target({"kind": kind, "site_ids": site_ids or [], "forbidden_site_ids": forbidden_site_ids or []})
    decision, reason = dist.admit(target, site_id)
    return {"site_id": site_id, "decision": decision, "reason": reason}


@router.get("/sources")
def list_sources(request: Request):
    return {"sources": [s.summary() for s in request.app.state.vlp_sources.values()]}


@router.post("/sources/sync")
def sync_source(request: Request, instance_id: str):
    source = _source(request, instance_id)
    return source.sync()


@router.get("/observations")
def local_observations(request: Request, visual_task_id: str):
    return {"items": [item for source in request.app.state.vlp_sources.values()
                      for item in source.observations(visual_task_id)]}


class SyncSettings(BaseModel):
    mode: str
    interval: int
    detail: str
    overrides: dict[str, str] = {}


def _source(request, instance_id):
    source = request.app.state.vlp_sources.get(instance_id)
    if source is None:
        raise HTTPException(404, detail={"error": {"code": "not_found", "message": "未登记来源", "detail": {}}})
    return source


@router.put("/sources/settings")
def configure_source(request: Request, instance_id: str, body: SyncSettings):
    try:
        return _source(request, instance_id).configure(**body.model_dump())
    except ValueError as exc:
        raise HTTPException(400, detail={"error": {"code": "bad_request", "message": str(exc), "detail": {}}})


@router.get("/sources/resources")
def local_resources(request: Request, instance_id: str):
    return {"items": _source(request, instance_id).inventory()}


@router.post("/sources/hold")
def hold_resources(request: Request, instance_id: str, ids: list[str]):
    return {"results": _source(request, instance_id).hold(ids)}


@router.get("/sources/media")
def local_media(request: Request, instance_id: str, resource_id: str):
    from fastapi import Response

    data = _source(request, instance_id).media(resource_id)
    if data is None:
        raise HTTPException(404, detail={"error": {"code": "not_found", "message": "无可读缓存", "detail": {}}})
    return Response(data, media_type="application/octet-stream",
                    headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})


@router.get("/sources/held")
def held_resources(request: Request, instance_id: str):
    store = _source(request, instance_id).store
    return {"items": store.holdings() if store else []}


@router.get("/sources/held/media")
def held_media(request: Request, instance_id: str, resource_id: str, sha256: str):
    from fastapi import Response

    store = _source(request, instance_id).store
    data = store.read(resource_id, sha256, held=True) if store else None
    if data is None:
        raise HTTPException(404, detail={"error": {"code": "not_found", "message": "无可读副本", "detail": {}}})
    return Response(data, media_type="application/octet-stream",
                    headers={"Content-Disposition": "attachment", "X-Content-Type-Options": "nosniff"})
