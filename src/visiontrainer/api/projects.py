"""项目与视觉任务（openspec redesign-vision-training-platform 1.1/1.2）。

本地项目入口：项目（Project）下挂多个视觉任务（VisionTask），每个视觉任务的定义
（Definition）只追加版本——类别表与输入约束按视觉任务隔离，与训练请求（Task）及
运行（Run）分开；训练队列与运行历史仍由 tasks / runs 路由独立管理，本路由不触碰。

契约见 docs/api.md「项目与视觉任务」节。错误信封直挂 body 顶层 `{error:{code,message,detail}}`
（与 datasets 路由同形态），语义码按错误约定枚举：not_found / state_conflict；
参数边界由 pydantic 在网关层 422 拦截。
"""

import functools
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveInt,
    StringConstraints,
    field_validator,
)
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ..db.models import Definition, Project, VisionTask

router = APIRouter(prefix="/projects", tags=["projects"])
TASKS = "/{pid}/vision-tasks"
Name = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)
]
Output = Literal["classify", "detect", "segment", "pose", "obb"]


class Named(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: Name


class Spec(Named):
    """视觉任务定义：输出类型 + 输入尺寸下限 + 类别表（三者按视觉任务隔离）。"""

    output: Output
    min_width: PositiveInt
    min_height: PositiveInt
    classes: list[Name] = Field(min_length=1)

    @field_validator("classes")
    @classmethod
    def unique(cls, names):
        if len(set(names)) != len(names):
            raise ValueError("类别名重复")
        return names


class Revision(Spec):
    """修订：带当前版本号做乐观并发——与库中最新版本不一致即 409，不静默覆盖。"""

    expected_version: PositiveInt


class ProjectError(Exception):
    def __init__(self, status: int, code: str, message: str, detail: dict | None = None):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message
        self.detail = detail or {}


def _maps_errors(fn):
    """ProjectError / IntegrityError → 统一错误信封（docs/api.md 错误约定）；其余异常原样上抛。

    IntegrityError 在路由函数体的 commit 处抛出，此处就地捕获——不能交给 `session` 依赖
    yield 之后的分支：那条路径发生在路由返回之后，异常已离开本装饰器的 try 范围。
    """

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except ProjectError as exc:
            return _envelope(exc.status, exc.code, exc.message, exc.detail)
        except IntegrityError:
            return _envelope(409, "state_conflict", "名称已存在或版本已更新，请刷新后重试", {})

    return wrapper


def _envelope(status: int, code: str, message: str, detail: dict) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"error": {"code": code, "message": message, "detail": detail}},
    )


def session(request: Request):
    with request.app.state.manager.Session() as db:
        try:
            yield db
        except Exception:
            db.rollback()
            raise


DB = Annotated[Session, Depends(session)]


def project(db: Session, pid: int) -> Project:
    item = db.get(Project, pid)
    if not item:
        raise ProjectError(404, "not_found", "项目不存在")
    return item


def task(db: Session, pid: int, tid: int) -> VisionTask:
    item = db.get(VisionTask, tid)
    if not item or item.project_id != pid:
        raise ProjectError(404, "not_found", "项目中没有该视觉任务")
    return item


def current(db: Session, tid: int) -> Definition:
    return db.scalar(
        select(Definition)
        .where(Definition.vision_id == tid)
        .order_by(Definition.version.desc())
        .limit(1)
    )


def _view(item: Project | VisionTask) -> dict:
    return {"id": item.id, "name": item.name}


@router.get("")
@_maps_errors
def projects(db: DB):
    return [_view(p) for p in db.scalars(select(Project).order_by(Project.id))]


@router.post("", status_code=201)
@_maps_errors
def create(body: Named, db: DB):
    item = Project(name=body.name)
    db.add(item)
    db.commit()
    return _view(item)


@router.put("/{pid}")
@_maps_errors
def rename(pid: int, body: Named, db: DB):
    item = project(db, pid)
    item.name = body.name
    db.commit()
    return _view(item)


@router.get(TASKS)
@_maps_errors
def tasks(pid: int, db: DB):
    project(db, pid)
    return [
        _view(t)
        for t in db.scalars(
            select(VisionTask).where(VisionTask.project_id == pid).order_by(VisionTask.id)
        )
    ]


@router.get(TASKS + "/{tid}")
@_maps_errors
def history(pid: int, tid: int, db: DB):
    item = task(db, pid, tid)
    versions = db.scalars(
        select(Definition).where(Definition.vision_id == tid).order_by(Definition.version)
    )
    return {
        "id": item.id,
        "name": item.name,
        "history": [dict(d.spec, version=d.version) for d in versions],
    }


@router.post(TASKS, status_code=201)
@_maps_errors
def add_task(pid: int, body: Spec, db: DB):
    project(db, pid)
    item = VisionTask(project_id=pid, name=body.name)
    db.add(item)
    db.flush()
    db.add(Definition(vision_id=item.id, version=1, spec=body.model_dump()))
    db.commit()
    return _view(item)


@router.put(TASKS + "/{tid}")
@_maps_errors
def revise(pid: int, tid: int, body: Revision, db: DB):
    item = task(db, pid, tid)
    latest = current(db, tid)
    if latest.version != body.expected_version:
        raise ProjectError(
            409, "state_conflict", "定义已更新，请刷新后重试", {"current_version": latest.version}
        )
    item.name = body.name
    db.add(
        Definition(
            vision_id=tid,
            version=body.expected_version + 1,
            spec=body.model_dump(exclude={"expected_version"}),
        )
    )
    db.commit()
    return _view(item)
