"""VLP 服务面子应用：发现 + 分发（契约 discovery.yaml / distribution.yaml），挂载于 ``/vlp``。

与单机管理面（``/api``）**隔离**：独立 FastAPI 实例、独立异常处理、只有四个 GET、没有任何写入口。
openspec「仅授权读取发布」场景：不通过发布服务暴露管理能力、凭据或任意文件；发布不会自动切换工位模型。

认证与范围（spec §4.3 两项未决）：发现不授予数据访问权，可匿名响应；三个分发端点每次读取都经 ``auth``
前置，未认证一律 401；已认证调用方再经 ``DistributionPolicy``——**缺省关闭**，策略缺失 / 不可用 / 未明确
允许一律 403，仅已认证不足以开放分发。裁决后只配接点。响应体与错误体一律契约形状
（release.schema.json / error.schema.json），每条错误带 request_id。
"""

from __future__ import annotations

import logging
import uuid

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException

from ..vlp import PROTOCOL_VERSIONS, CONTRACT_PIN
from ..vlp import distribution as dist
from ..vlp import discovery
from ..vlp.auth import Authenticator, FailClosed, authenticator_from
from ..vlp.errors import VlpError, error_body

_MANIFEST_MEDIA = "application/yaml"
_logger = logging.getLogger(__name__)


def _request_id(request: Request) -> str:
    rid = getattr(request.state, "vlp_request_id", None)
    if not rid:
        rid = uuid.uuid4().hex[:12]
        request.state.vlp_request_id = rid
    return rid


def _err(request: Request, code: str, message: str, status: int | None = None, *, retryable=None, extra=None) -> JSONResponse:
    body = error_body(code, message, _request_id(request), retryable=retryable, extra=extra)
    return JSONResponse(status_code=status if status is not None else VlpError(code, message).http_status, content=body)


def create_vlp_app(*, manager, cfg: dict, authenticator: Authenticator | None = None,
                   policy: dist.DistributionPolicy | None = None) -> FastAPI:
    instance_id = str((cfg.get("vlp") or {}).get("instance_id") or "").strip()
    app = FastAPI(title="VisionTrainer VLP face", version=PROTOCOL_VERSIONS[0], docs_url=None, redoc_url=None,
                  description=f"VLP 训练端服务面（评审草案，未冻结；契约 {CONTRACT_PIN['repo']}@{CONTRACT_PIN['commit'][:8]}）")
    app.state.manager = manager
    app.state.cfg = cfg
    app.state.vlp_instance_id = instance_id
    app.state.vlp_authenticator = authenticator if authenticator is not None else FailClosed()
    app.state.vlp_policy = policy if policy is not None else dist.DenyByDefault()  # 缺省关闭：未明确允许即 403

    @app.middleware("http")
    async def _assign_request_id(request: Request, call_next):
        rid = _request_id(request)
        response = await call_next(request)
        response.headers["X-Request-Id"] = rid
        response.headers["X-VLP-Request-Id"] = rid  # 与推理端实现同名的追踪头；契约只规定响应体 request_id
        return response

    @app.exception_handler(VlpError)
    async def _vlp_error(request: Request, exc: VlpError):
        extra = {"recoverable_from": exc.recoverable_from} if exc.recoverable_from else None
        return _err(request, exc.code, exc.message, exc.http_status, retryable=exc.retryable, extra=extra)

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request: Request, exc: StarletteHTTPException):
        # 路由层 404 / 405：本面只有定义过的端点，其余一律 bad_request / not_found 的契约形状
        code = "not_found" if exc.status_code == 404 else "bad_request" if exc.status_code in (405, 422) else "rate_limited" if exc.status_code == 429 else "not_ready"
        return _err(request, code, str(exc.detail) or "请求不可用", exc.status_code)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError):
        return _err(request, "bad_request", "请求形状非法", 400)

    def _unavailable(request: Request) -> JSONResponse | None:
        if app.state.vlp_instance_id:
            return None
        return _err(request, "not_ready", "训练端实例标识未配置（config.toml [vlp] instance_id）：VLP 面未就绪，不伪造身份", 503, retryable=False)

    def _caller(request: Request) -> str:
        auth = authenticator_from(app)
        try:
            caller = auth.authenticate(request)
        except Exception:  # noqa: BLE001 — 认证器故障按未认证处理，不半开、不 500
            _logger.warning("VLP 认证器异常，按未认证拒绝", exc_info=True)
            caller = None
        if not isinstance(caller, str) or not caller:
            raise VlpError("unauthorized", "凭据缺失或无效", request_id=_request_id(request), retryable=False)
        return caller

    def _allows(caller: str, rec) -> bool:
        """策略判定：缺失、不可用（抛异常）或未明确允许一律 False——仅已认证不足以开放分发。"""
        policy = getattr(app.state, "vlp_policy", None)
        if policy is None:
            return False
        try:
            return policy.allows(caller, rec) is True
        except Exception:  # noqa: BLE001
            _logger.warning("VLP 分发策略不可用，按不允许拒绝", exc_info=True)
            return False

    # ---------------------------------------------------------------- 发现（匿名可响应）

    @app.get("/discovery", tags=["发现"], operation_id="discover", summary="发现对端身份、角色、协议版本与能力")
    def get_discovery(request: Request):
        unavailable = _unavailable(request)
        if unavailable is not None:
            return unavailable
        return discovery.trainer_discovery(app.state.vlp_instance_id)

    # ---------------------------------------------------------------- 分发（只读三 GET，每次读取经认证与策略）

    @app.get("/releases", tags=["分发"], operation_id="listReleases", summary="浏览发布清单")
    def list_releases(request: Request, model_family_id: str | None = None, model_version_id: str | None = None):
        caller = _caller(request)
        if (model_family_id is not None and not dist.is_valid_id(model_family_id)) or (
                model_version_id is not None and not dist.is_valid_id(model_version_id)):
            return _err(request, "bad_request", "筛选标识形状非法", 400)
        with app.state.manager.Session() as s:
            rows = dist.list_releases(s, model_family_id=model_family_id, model_version_id=model_version_id)
            return [dist.release_view(r) for r in rows if _allows(caller, r)]  # 清单只列调用方可读的发布

    @app.get("/releases/{release_id}", tags=["分发"], operation_id="getRelease", summary="发布详情")
    def get_release(release_id: str, request: Request):
        rec, denial = _locate(request, release_id)
        if denial is not None:
            return denial
        return dist.release_view(rec)

    def _locate(request: Request, release_id: str):
        """(记录, 拒绝响应)：按 id 取调用方可读的发布；任何拒绝都以契约错误体返回。"""
        caller = _caller(request)
        if not dist.is_valid_id(release_id):
            return None, _err(request, "not_found", "发布不存在", 404)  # 形状非法也按 not_found，不泄露存在性
        with app.state.manager.Session() as s:
            rec = dist.get(s, release_id)
            if rec is None:
                return None, _err(request, "not_found", "发布不存在", 404)
            if not _allows(caller, rec):
                return None, _err(request, "forbidden", "目标不在授权范围内", 403, retryable=False)
            s.expunge(rec)
        return rec, None

    @app.get("/releases/{release_id}/artifacts/{artifact_id}", tags=["分发"], operation_id="downloadArtifact",
             summary="下载发布产物（权重或清单）")
    def download_artifact(release_id: str, artifact_id: str, request: Request):
        rec, denial = _locate(request, release_id)
        if denial is not None:
            return denial
        if not dist.is_valid_id(artifact_id):
            return _err(request, "not_found", "发布无该产物", 404)
        try:
            art = dist.locate(rec, artifact_id)
        except VlpError as exc:
            return _err(request, exc.code, exc.message, exc.http_status)
        if rec.state not in dist.DOWNLOADABLE or rec.cleared_at:
            # 已撤回 / 已归档 / 包已清理：不再返回权重，身份、摘要与撤回事实仍可经详情查询（§10.3）
            return _err(request, "expired", "发布已撤回或归档，不再分发权重", 410, retryable=False)
        path = dist.artifact_path(rec, art)
        if not path.is_file():
            return _err(request, "expired", "发布包已被清理", 410, retryable=False)
        media = _MANIFEST_MEDIA if art.get("format") == "yaml" else dist.MEDIA_TYPES.get(art.get("format"), "application/octet-stream")
        return Response(content=path.read_bytes(), media_type=media,
                        headers={"Content-Disposition": f'attachment; filename="{art["path"]}"'})

    return app

