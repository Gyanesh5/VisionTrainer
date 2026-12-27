"""队列线程生命周期：lifespan 关闭后出队 / 收养线程必须退出，不得跨测试存活。

风险（CI 间歇失败根因，2026-12-28）：`queue-loop` / `adopter` 是 `while True` daemon 线程，
lifespan 退出无 join；TestClient 关闭后上一测试的出队线程仍可能执行 `check_pool → prepare_pool`，
而 `get_datasets_root` 已被 monkeypatch 到下一测试的根 → 整池 rmtree 与原子写并发，
出现 `FileNotFoundError … .vt-xxx.tmp -> xxx.txt`。
"""

from __future__ import annotations

import sys
import threading
import time

from fastapi.testclient import TestClient

from conftest import isolated_cfg
from visiontrainer.db.models import Run, Task
from visiontrainer.main import create_app


def _thread_names() -> set[str]:
    return {t.name for t in threading.enumerate()}


def _manager_threads() -> set[str]:
    return {n for n in _thread_names() if n in ("queue-loop", "adopter") or n.startswith(("watch-", "adopt-"))}


def test_lifespan_shutdown_joins_queue_threads(tmp_path):
    cfg = isolated_cfg(tmp_path)
    cfg["training"]["python"] = sys.executable
    app = create_app(cfg=cfg, serve_frontend=False)
    with_threads: set[str] = set()
    with TestClient(app) as c:
        c.get("/api/v1/queue")
        with_threads = _manager_threads()
        assert "queue-loop" in with_threads, "lifespan 启动后应有出队线程在跑"
    # 退出 lifespan：线程应已结束（给一个小宽限让 daemon 收尾）
    deadline = time.time() + 3.0
    while time.time() < deadline and _manager_threads() & with_threads:
        time.sleep(0.02)
    leftovers = _manager_threads() & with_threads
    assert not leftovers, f"lifespan 关闭后队列线程仍存活：{leftovers}"
    assert app.state.manager.stopped is True


def test_queue_loop_stops_launching_after_shutdown(tmp_path):
    """关闭后再排入 queued Run，不得被残留线程拉起；同一实例可再次 start 重起线程（既有契约）。"""

    cfg = isolated_cfg(tmp_path)
    cfg["training"]["python"] = sys.executable
    app = create_app(cfg=cfg, serve_frontend=False)
    manager = app.state.manager
    with TestClient(app):
        pass
    assert manager.stopped is True
    # lifespan 已关：直接往库里塞一条 queued Run，等几个轮询周期，不应变成 running
    with manager.Session() as s:
        t = Task(uid="ghosttask00001", name="ghost", base_model="stub", dataset="m8", train_args={"epochs": 1})
        s.add(t)
        s.flush()
        s.add(Run(uid="ghostrun000001", task_id=t.id, round_no=1, status="queued", run_dir=str(tmp_path / "runs" / "ghost")))
        s.commit()
    time.sleep(0.3)
    with manager.Session() as s:
        assert s.query(Run).filter(Run.status != "queued").count() == 0, "已关闭的 manager 仍在出队"
    # 既有契约：同一 app 可多次进出 lifespan——再次 start 重起出队线程，且可再停
    with TestClient(app) as c:
        assert "queue-loop" in _manager_threads()
        assert manager.stopped is False
        c.get("/api/v1/queue")
    assert manager.stopped is True
    time.sleep(0.1)
    assert "queue-loop" not in _manager_threads()
