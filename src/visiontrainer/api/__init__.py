"""REST 契约层：框架无关——NiceGUI 可整体替换，这一层与 /ws 契约不动。

/health 不版本化；业务端点统一挂 /api/v1（docs/api.md）。VLP 服务面（/v1，对推理端只读的
协议端点）不在此处：它是独立子应用（api/vlp.py，ADR 0021），与本管理面隔离；本层只挂其管理接口。
"""

from fastapi import APIRouter

from .config import router as config_router
from .datasets import router as datasets_router
from .releases import router as releases_router
from .system import router as system_router
from .tasks import router as tasks_router
from .thumbs import router as thumbs_router
from .training import router as training_router
from .vlp_admin import router as vlp_admin_router
from .xal import router as xal_router

router = APIRouter()

v1 = APIRouter(prefix="/v1")
v1.include_router(config_router)
v1.include_router(datasets_router)
v1.include_router(releases_router)
v1.include_router(system_router)
v1.include_router(tasks_router)
v1.include_router(thumbs_router)
v1.include_router(training_router)
v1.include_router(xal_router)
v1.include_router(vlp_admin_router)
router.include_router(v1)


@router.get("/health")
def health() -> dict:
    return {"status": "ok", "version": "0.1.0"}
