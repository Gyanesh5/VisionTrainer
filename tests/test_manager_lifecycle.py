"""队列线程生命周期：lifespan 关闭后出队 / 收养线程必须退出，不得跨测试存活。

风险（CI 间歇失败根因，2026-12-28）：`queue-loop` / `adopter` 是 `while True` daemon 线程，
lifespan 退出无 join；TestClient 关闭后上一测试的出队线程仍可能执行 `check_pool → prepare_pool`，
而 `get_datasets_root` 已被 monkeypatch 到下一测试的根 → 整池 rmtree 与原子写并发，
出现 `FileNotFoundError … .vt-xxx.tmp -> xxx.txt`。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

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


# ---------------------------------------------------------------- 在途出队 vs stop（协调者 2026-12-28 复核）

class _FakeProc:
    """替代 SubprocessHandle：记录是否被构造（= 是否启动了新进程）。"""

    constructed: list[list[str]] = []

    def __init__(self, cmd, log_f):
        _FakeProc.constructed.append(cmd)
        self.pid = 99999

    def poll(self):
        return 0


def _queue_a_run(manager, tmp_path, uid="pending0000001"):
    with manager.Session() as s:
        t = Task(uid=f"task{uid[:8]}", name="t-" + uid[:6], base_model="stub", dataset="m8", train_args={"epochs": 1})
        s.add(t)
        s.flush()
        s.add(Run(uid=uid, task_id=t.id, round_no=1, status="queued", run_dir=str(tmp_path / "runs" / uid)))
        s.commit()
        return t.id


def test_stop_during_inflight_launch_does_not_start_process(tmp_path, monkeypatch, datasets_root, detect_source):
    """出队已过 current is None、卡在 check_pool 时 stop：放行后不得启动新进程，Run 回 queued。

    夹具：`datasets_root` 显式换址——真托管集 `build_dataset` 落本测 tmp_path（首版漏此夹具，
    数据集经 get_datasets_root() 回落写进了生产根 m8，会话对账抓到 0→22 文件）。
    """
    import threading as _th

    from conftest import build_dataset

    from visiontrainer.training import manager as mgr_mod

    # 真托管集：task_inputs 才能走通；root= 显式落本测数据集根，不靠 get_datasets_root() 解析
    build_dataset("m8", "detect", str(detect_source), ratio=0.5, seed=42, root=datasets_root)
    assert (datasets_root / "m8" / "dataset.json").is_file(), "托管集须落在本测 tmp_path 的数据集根"
    cfg = isolated_cfg(tmp_path)
    cfg["training"]["python"] = sys.executable
    app = create_app(cfg=cfg, serve_frontend=False)
    manager = app.state.manager
    entered = _th.Event()
    release = _th.Event()

    def slow_check_pool(*a, **kw):
        entered.set()
        release.wait(5)
        return {}

    monkeypatch.setattr(mgr_mod.ds, "check_pool", slow_check_pool)
    monkeypatch.setattr(mgr_mod, "SubprocessHandle", _FakeProc)
    _FakeProc.constructed.clear()
    with TestClient(app):
        _queue_a_run(manager, tmp_path)
        assert entered.wait(5), "出队线程应已进入 check_pool"
        assert manager.stop(timeout=0.2) is False, "在途 stop 超时须如实返回 False，不得冒充已退出"
        release.set()
    time.sleep(0.3)
    assert _FakeProc.constructed == [], f"stop 后仍启动了新进程：{_FakeProc.constructed}"
    with manager.Session() as s:
        r = s.query(Run).filter(Run.uid == "pending0000001").first()
        assert r.status == "queued", "未启动的 Run 应回 queued 而非 running（否则重启后被误判孤儿）"
        assert r.pid is None and r.run_dir is None, "回滚须清 pid/run_dir——残留会被 adopt 当孤儿"


def test_stop_reports_real_exit_not_just_timeout(tmp_path, monkeypatch):
    """stop() 返回值须如实反映线程是否真退出；超时不算退出；重复 stop 可核实真实退出。"""
    import threading as _th

    from visiontrainer.training import manager as mgr_mod

    cfg = isolated_cfg(tmp_path)
    cfg["training"]["python"] = sys.executable
    app = create_app(cfg=cfg, serve_frontend=False)
    manager = app.state.manager
    entered = _th.Event()
    release = _th.Event()

    def stuck_launch_next():
        entered.set()
        release.wait(5)

    monkeypatch.setattr(manager, "_try_launch_next", stuck_launch_next)
    manager.start()
    assert entered.wait(5)
    first = manager.stop(timeout=0.1)
    assert first is False, "线程仍卡着，stop 不得报已退出"
    assert manager.queue_thread_alive() is True
    assert manager.stopped is True, "停机信号已置位（stopped 表示意图，不表示线程已退）"
    release.set()
    second = manager.stop(timeout=5.0)
    assert second is True, "放行后重复 stop 应核实真实退出"
    assert manager.queue_thread_alive() is False
    assert manager.stop() is True  # 幂等


def test_stop_does_not_kill_child_and_restart_adopts_it(tmp_path, datasets_root):
    """stop 不杀训练子进程、不清 current；重启（再 start）时 adopt 仍能接管 running 且 pid 存活的 Run。

    收尾必须让受控进程退出、watchdog 落终态——草稿用 pid=本进程，ExternalProc.poll 永远「存活」，
    watchdog 线程永不退出，泄漏进下一测试的 _manager_threads() 断言（2026-12-28 实测）。
    """
    run_dir = tmp_path / "runs" / "adopt"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "payload.json").write_text(json.dumps(
        {"run_dir": str(run_dir), "base_model": "stub",
         "data_yaml": str(run_dir / "data.yaml"), "args": {"epochs": 1}}), encoding="utf-8")
    stub = Path(__file__).parent / "stub_trainer.py"
    proc = subprocess.Popen([sys.executable, str(stub), str(run_dir / "payload.json")],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    cfg = isolated_cfg(tmp_path)
    cfg["training"]["python"] = sys.executable
    app = create_app(cfg=cfg, serve_frontend=False)
    manager = app.state.manager
    try:
        with manager.Session() as s:
            t = Task(uid="adopttask0001", name="adopt", base_model="stub", dataset="adoptds",
                     train_args={"epochs": 1})
            s.add(t)
            s.flush()
            s.add(Run(uid="adoptrun00001", task_id=t.id, round_no=1, status="running",
                      pid=proc.pid, run_dir=str(run_dir)))
            s.commit()
        manager.start()  # adopter 收养存活进程
        deadline = time.time() + 5
        while time.time() < deadline and manager.current is None:
            time.sleep(0.02)
        assert manager.current is not None and manager.current.uid == "adoptrun00001", "首次 start 未收养"
        assert manager.stop(timeout=5) is True
        assert manager.current is not None, "stop 不得清 current（不杀、不弃管正在跑的 Run）"
        assert proc.poll() is None, "stop 不得杀训练子进程（重启后由 adopt 收养）"
        manager.start()  # 再 start：同一实例重入 lifespan，收养能力仍在
        deadline = time.time() + 5
        while time.time() < deadline and (manager.current is None or manager.current.uid != "adoptrun00001"):
            time.sleep(0.02)
        assert manager.current is not None and manager.current.uid == "adoptrun00001", "重启后未收养存活的训练进程"
        # 受控进程退出 → watchdog 落终态退出（不留线程）
        proc.wait(timeout=10)
        wd = manager.current.watchdog
        wd.join(timeout=10)
        assert not wd.is_alive(), "进程退出后 watchdog 应退出，不得泄漏"
        with manager.Session() as s:
            r = s.query(Run).filter(Run.uid == "adoptrun00001").one()
            assert r.status in ("done", "failed"), f"受控进程退出后应落终态，实际 {r.status}"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        manager.stop(timeout=5)
    deadline = time.time() + 3
    while time.time() < deadline and _manager_threads():
        time.sleep(0.02)
    assert not _manager_threads(), f"manager 停机后残留线程：{_manager_threads()}"


def test_restart_right_after_timed_out_stop_keeps_single_live_queue_thread(tmp_path, monkeypatch):
    """stop 超时（出队线程仍活在慢操作里）后立即 start()：不得起第二条 queue-loop，
    也不得让队列永久停摆（旧线程醒来见停机信号即退、新线程又没起 = 假成功重启）。"""
    import threading as _th

    cfg = isolated_cfg(tmp_path)
    cfg["training"]["python"] = sys.executable
    app = create_app(cfg=cfg, serve_frontend=False)
    manager = app.state.manager
    entered = _th.Event()
    release = _th.Event()

    def stuck_launch_next():
        entered.set()
        release.wait(5)

    monkeypatch.setattr(manager, "_try_launch_next", stuck_launch_next)
    manager.start()
    assert entered.wait(5)
    assert manager.stop(timeout=0.1) is False  # 超时：旧线程仍卡着
    manager.start()  # 立即重启（旧线程尚未退出）
    time.sleep(0.05)
    live = [t for t in threading.enumerate() if t.name == "queue-loop" and t.is_alive()]
    assert len(live) == 1, f"立即重启后 queue-loop 存活数应为 1，实际 {len(live)}"
    release.set()
    time.sleep(0.3)  # 旧线程放行：停机信号须已被 start 清掉，线程继续运转而非退出
    live = [t for t in threading.enumerate() if t.name == "queue-loop" and t.is_alive()]
    assert len(live) == 1, "重启后放行旧线程，queue-loop 应仍唯一存活"
    assert manager.queue_thread_alive() is True and manager.stopped is False
    assert manager.stop(timeout=5) is True  # 仍可正常停机
    assert manager.queue_thread_alive() is False and manager.stop() is True


def test_stop_timed_out_during_slow_adopt_reports_false_and_leaks_no_thread(tmp_path, monkeypatch):
    """慢 adopt 期间的 stop：返回值只如实反映 queue-loop（stop 的 join 范围）是否退出；
    放行后 adopter 自然走完退出，停机后零残留线程、零新子进程。

    契约边界：adopter 是一次性 daemon 线程（跑完 adopt() 即退，不循环），不在 stop 的
    join 范围——所以慢 adopt 期间 stop() 返回 True 是**如实**的（queue-loop 确已退出），
    不得为了「看起来稳」把它改成 False。本测锚定这一语义，并断言最终零残留。
    """
    import threading as _th

    from visiontrainer.training import manager as mgr_mod

    cfg = isolated_cfg(tmp_path)
    cfg["training"]["python"] = sys.executable
    app = create_app(cfg=cfg, serve_frontend=False)
    manager = app.state.manager
    entered = _th.Event()
    release = _th.Event()
    real_adopt = manager.adopt

    def slow_adopt():
        entered.set()
        release.wait(5)
        real_adopt()  # 空库：无 running Run，收养循环空转返回

    monkeypatch.setattr(manager, "adopt", slow_adopt)
    _FakeProc.constructed.clear()
    monkeypatch.setattr(mgr_mod, "SubprocessHandle", _FakeProc)
    manager.start()
    assert entered.wait(5), "adopter 线程应已进入慢 adopt"
    assert any(t.name == "adopter" for t in threading.enumerate())
    during = manager.stop(timeout=0.5)  # queue-loop 空闲即退；adopter 仍卡着
    assert during is True and manager.queue_thread_alive() is False, "queue-loop 已退，stop 须如实返回 True"
    assert any(t.name == "adopter" for t in threading.enumerate()), "adopter 仍在慢操作中（stop 不等它）"
    release.set()
    deadline = time.time() + 5
    while time.time() < deadline and any(t.name == "adopter" for t in threading.enumerate()):
        time.sleep(0.02)
    assert not _manager_threads(), f"放行后残留线程：{_manager_threads()}"
    assert manager.stop() is True  # 幂等
    time.sleep(0.2)
    assert _FakeProc.constructed == [], "停机后不应再拉起子进程"


def test_adopt_with_controlled_process_exit_leaks_no_watchdog(tmp_path, datasets_root, detect_source):
    """收养一条受控子进程的 Run：进程退出后 watchdog 落终态退出，不留线程。

    用真实子进程（stub_trainer 1 轮即退）而不是 pid=本进程——pid 指向测试进程自身时
    ExternalProc.poll 永远「存活」，watchdog 线程会跨测试泄漏（草稿 adopt 测试即此形态）。
    """
    from conftest import build_dataset

    build_dataset("ctrl", "detect", str(detect_source), ratio=0.5, seed=42, root=datasets_root)
    cfg = isolated_cfg(tmp_path)
    cfg["training"]["python"] = sys.executable
    app = create_app(cfg=cfg, serve_frontend=False)
    manager = app.state.manager
    run_dir = tmp_path / "runs" / "ctrl"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "payload.json").write_text(json.dumps(
        {"run_dir": str(run_dir), "base_model": "stub",
         "data_yaml": str(run_dir / "data.yaml"), "args": {"epochs": 1}}), encoding="utf-8")
    stub = Path(__file__).parent / "stub_trainer.py"
    proc = subprocess.Popen([sys.executable, str(stub), str(run_dir / "payload.json")],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        with manager.Session() as s:
            t = Task(uid="ctrlproc000001", name="ctrl", base_model="stub", dataset="ctrl",
                     train_args={"epochs": 1})
            s.add(t)
            s.flush()
            s.add(Run(uid="ctrlrun000001", task_id=t.id, round_no=1, status="running",
                      pid=proc.pid, run_dir=str(run_dir)))
            s.commit()
        manager.start()  # adopter 收养 pid 存活的 running Run
        # _attach 先置 current 再挂 watchdog 再 start：须等到 watchdog 就位且存活，不能只等 current
        deadline = time.time() + 10
        wd = None
        while time.time() < deadline:
            cur = manager.current
            wd = cur.watchdog if cur is not None and cur.uid == "ctrlrun000001" else None
            if wd is not None and wd.is_alive():
                break
            time.sleep(0.02)
        assert manager.current is not None and manager.current.uid == "ctrlrun000001", "未收养受控子进程"
        assert wd is not None and wd.is_alive(), "收养后 watchdog 应已挂起并存活"
        proc.wait(timeout=10)  # 受控进程自然退出
        wd.join(timeout=10)
        assert not wd.is_alive(), "进程退出后 watchdog 应落终态并退出，不得泄漏"
        with manager.Session() as s:
            r = s.query(Run).filter(Run.uid == "ctrlrun000001").one()
            assert r.status in ("done", "failed"), f"受控进程退出后应落终态，实际 {r.status}"
        assert manager.current is None, "终态后 current 槽位应释放（否则压队列）"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        manager.stop(timeout=5)
    deadline = time.time() + 3
    while time.time() < deadline and _manager_threads():
        time.sleep(0.02)
    assert not _manager_threads(), f"manager 停机后残留线程：{_manager_threads()}"


# ---------------------------------------------------------------- lifespan 对 stop() 返回值的处置（协调者复核）

def _lifespan_stop_warnings(caplog) -> list[str]:
    import logging

    return [r for r in caplog.records if r.levelno >= logging.WARNING
            and r.name == "visiontrainer.main" and "出队线程" in r.getMessage()]


def test_lifespan_warns_when_stop_times_out_instead_of_swallowing(tmp_path, monkeypatch, caplog):
    """stop() 超时返回 False 时，lifespan 关闭必须留下 warning——不得静默吞掉「线程未退」。

    契约：lifespan 不能因 join 超时而抛异常中断关闭链（后续清理仍须走完），但也不能
    装作已退出：日志须点名线程仍活、下次 start() 会复用它。
    """
    import logging as _logging

    cfg = isolated_cfg(tmp_path)
    cfg["training"]["python"] = sys.executable
    app = create_app(cfg=cfg, serve_frontend=False)
    manager = app.state.manager
    entered = threading.Event()
    release = threading.Event()

    def stuck_launch_next():
        entered.set()
        release.wait(30)  # 比 lifespan 默认 stop(timeout=5) 更久：stop 必然在途超时

    with caplog.at_level(_logging.WARNING, logger="visiontrainer.main"):
        monkeypatch.setattr(manager, "_try_launch_next", stuck_launch_next)
        with TestClient(app):  # 退出 lifespan：stop 在途超时
            assert entered.wait(5)
        try:
            assert manager.queue_thread_alive() is True, "前置：线程应仍卡着（stop 超时）"
            warnings = _lifespan_stop_warnings(caplog)
            assert warnings, "stop() 返回 False 被 lifespan 静默吞掉——须有 warning"
            assert "queue-loop" in warnings[0].getMessage()
        finally:
            release.set()
            assert manager.stop(timeout=5) is True


def test_lifespan_quiet_when_stop_exits_cleanly(tmp_path, monkeypatch, caplog):
    """对照：stop() 返回 True（线程已退）时 lifespan 关闭不发告警——告警须有信息量。"""
    import logging as _logging

    cfg = isolated_cfg(tmp_path)
    cfg["training"]["python"] = sys.executable
    app = create_app(cfg=cfg, serve_frontend=False)
    with caplog.at_level(_logging.WARNING, logger="visiontrainer.main"):
        with TestClient(app):
            pass
        assert app.state.manager.queue_thread_alive() is False
        assert _lifespan_stop_warnings(caplog) == []


# ---------------------------------------------------------------- 同一 app 快速重入 lifespan（协调者复核）

def test_fast_lifespan_reentry_never_runs_two_adopts_concurrently(tmp_path, monkeypatch):
    """同一 app 刚退出 lifespan 就重入：旧 adopter 若仍在慢 adopt 中，新 lifespan 不得再起一个
    adopter 与之并发——两个 adopt() 会对同一 running Run 双重 _attach（双 watchdog、双收割）。

    断言三件事：① adopt() 任意时刻并发数 ≤ 1；② 重入后 adopter 线程至多一个存活；
    ③ 重入后队列线程唯一且运转（与「立即重启无重复线程」同一契约）。
    """
    import threading as _th

    cfg = isolated_cfg(tmp_path)
    cfg["training"]["python"] = sys.executable
    app = create_app(cfg=cfg, serve_frontend=False)
    manager = app.state.manager
    in_adopt = {"n": 0, "max": 0}
    gate = _th.Event()
    first_entered = _th.Event()
    real_adopt = manager.adopt
    lock = _th.Lock()
    calls = {"n": 0}

    def gated_adopt():
        with lock:
            calls["n"] += 1
            call_no = calls["n"]
            in_adopt["n"] += 1
            in_adopt["max"] = max(in_adopt["max"], in_adopt["n"])
        try:
            if call_no == 1:
                first_entered.set()
                gate.wait(10)  # 第一次 adopt 卡住，模拟慢 I/O
            real_adopt()  # 空库：无 running Run，直接返回
        finally:
            with lock:
                in_adopt["n"] -= 1

    monkeypatch.setattr(manager, "adopt", gated_adopt)
    with TestClient(app):  # 第一次 lifespan
        assert first_entered.wait(5)
    # 退出 lifespan：stop 只 join queue-loop，旧 adopter 仍卡在 gated_adopt
    assert any(t.name == "adopter" and t.is_alive() for t in threading.enumerate()), "前置：旧 adopter 仍在慢 adopt"
    old_adopter = next(t for t in threading.enumerate() if t.name == "adopter")
    with TestClient(app):  # 立即重入
        time.sleep(0.2)
        live_adopters = [t for t in threading.enumerate() if t.name == "adopter" and t.is_alive()]
        queue_loops = [t for t in threading.enumerate() if t.name == "queue-loop" and t.is_alive()]
        assert in_adopt["max"] <= 1, f"重入后出现并发 adopt：峰值 {in_adopt['max']}"
        assert len(queue_loops) == 1, f"重入后 queue-loop 应唯一，实际 {len(queue_loops)}"
        assert manager.stopped is False
        gate.set()  # 放行旧 adopter
        old_adopter.join(timeout=5)
        assert not old_adopter.is_alive()
        deadline = time.time() + 5
        while time.time() < deadline and any(t.name == "adopter" for t in threading.enumerate()):
            time.sleep(0.02)
        live_adopters = [t for t in threading.enumerate() if t.name == "adopter" and t.is_alive()]
        assert len(live_adopters) <= 1, f"放行后 adopter 残留：{live_adopters}"
        assert in_adopt["max"] <= 1, "全过程不得出现并发 adopt"


# ---------------------------------------------------------------- 先收养再出队（单飞保证，协调者探测）

def test_queue_waits_for_adopt_before_launching_single_flight(tmp_path, monkeypatch):
    """单飞保证：adopter 尚未完成时，出队不得拉起新 Run。

    探测（b2dbdb5 隔离）：m.adopt 等待放行期间 _try_launch_next 已进入。出队只查 queued，
    不看「库里有 running/stopping 但尚未收养」——旧孤儿还在跑，新训练又启动，同时两份训练。
    契约：start 顺序 = 先收养（完成或明确失败）再出队；停机中止时不放行新启动。
    """
    import threading as _th

    from visiontrainer.training import manager as mgr_mod

    cfg = isolated_cfg(tmp_path)
    cfg["training"]["python"] = sys.executable
    app = create_app(cfg=cfg, serve_frontend=False)
    manager = app.state.manager
    adopt_entered = _th.Event()
    release_adopt = _th.Event()
    launch_entered = _th.Event()
    real_adopt = manager.adopt

    def slow_adopt():
        adopt_entered.set()
        release_adopt.wait(5)
        real_adopt()  # 空库：无孤儿

    def spy_launch_next():
        launch_entered.set()
        return real_launch_next()

    real_launch_next = manager._try_launch_next
    monkeypatch.setattr(manager, "adopt", slow_adopt)
    monkeypatch.setattr(manager, "_try_launch_next", spy_launch_next)
    _FakeProc.constructed.clear()
    monkeypatch.setattr(mgr_mod, "SubprocessHandle", _FakeProc)
    _queue_a_run(manager, tmp_path, uid="single0000001")
    manager.start()
    assert adopt_entered.wait(5), "adopter 应已进入"
    time.sleep(0.3)  # 给出队若干轮询周期
    assert not launch_entered.wait(0.2), "收养未完成就出队：单飞窗口（旧孤儿未收养 + 新启动 = 双训练）"
    assert _FakeProc.constructed == []
    release_adopt.set()
    assert launch_entered.wait(5), "收养完成后出队应放行"
    deadline = time.time() + 5
    while time.time() < deadline and not _FakeProc.constructed:
        time.sleep(0.02)
    assert len(_FakeProc.constructed) == 1, "收养完成后恰好拉起一个"
    assert manager.stop(timeout=5) is True


def test_stop_during_adopt_blocks_launch_even_after_release(tmp_path, monkeypatch):
    """停机发生在 adopt 进行中：放行 adopt 后也不得放行新启动（停机中止优先）。"""
    import threading as _th

    from visiontrainer.training import manager as mgr_mod

    cfg = isolated_cfg(tmp_path)
    cfg["training"]["python"] = sys.executable
    app = create_app(cfg=cfg, serve_frontend=False)
    manager = app.state.manager
    adopt_entered = _th.Event()
    release_adopt = _th.Event()
    real_adopt = manager.adopt

    def slow_adopt():
        adopt_entered.set()
        release_adopt.wait(5)
        real_adopt()

    monkeypatch.setattr(manager, "adopt", slow_adopt)
    _FakeProc.constructed.clear()
    monkeypatch.setattr(mgr_mod, "SubprocessHandle", _FakeProc)
    _queue_a_run(manager, tmp_path, uid="stopadopt00001")
    manager.start()
    assert adopt_entered.wait(5)
    manager.stop(timeout=0.3)  # adopt 进行中停机
    release_adopt.set()  # 之后才放行 adopt
    time.sleep(0.3)
    assert _FakeProc.constructed == [], "停机后仍拉起了子进程"
    with manager.Session() as s:
        r = s.query(Run).filter(Run.uid == "stopadopt00001").one()
        assert r.status == "queued", "未启动的 Run 应回 queued"
    assert manager.stop(timeout=5) is True


def test_adopt_failure_is_kept_as_block_reason_and_queue_proceeds(tmp_path, monkeypatch):
    """收养失败（异常）须保留原因：不得静默吞掉，也不得永久堵死队列。"""
    import threading as _th

    from visiontrainer.training import manager as mgr_mod

    cfg = isolated_cfg(tmp_path)
    cfg["training"]["python"] = sys.executable
    app = create_app(cfg=cfg, serve_frontend=False)
    manager = app.state.manager

    def exploding_adopt():
        raise RuntimeError("收养时数据库忙")

    monkeypatch.setattr(manager, "adopt", exploding_adopt)
    _FakeProc.constructed.clear()
    monkeypatch.setattr(mgr_mod, "SubprocessHandle", _FakeProc)
    _queue_a_run(manager, tmp_path, uid="adoptfail0001")
    manager.start()
    deadline = time.time() + 5
    while time.time() < deadline and not _FakeProc.constructed:
        time.sleep(0.02)
    assert len(_FakeProc.constructed) == 1, "收养失败不应永久堵死队列"
    assert manager.adopt_error and "收养时数据库忙" in manager.adopt_error, \
        f"收养失败原因须保留供排障，实际 {manager.adopt_error!r}"
    assert manager.stop(timeout=5) is True
