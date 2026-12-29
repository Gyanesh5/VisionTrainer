"""跨应用联调的推理端进程（VisionMonitor 只读服务）——用 VisionMonitor 的 venv / Python 3.10 运行，不是本仓测试模块。

用法（由 tests/test_vlp_cross_app_e2e.py 以子进程拉起）：

    <vision-monitor .venv>/bin/python vlp_e2e_producer_runner.py \
        --tree <VisionMonitor 导出树> --data-root <dir> --cert <pem> --key <pem> \
        --control <dir> --ready <file>

职责：在该导出树上装配 VisionMonitor 的 VLP 读服务（与 services/vision-monitor/tests/vlp/conftest.py
同款合成工位与测试认证替身），用 uvicorn 在 127.0.0.1 以 **HTTPS** 真实起 ``create_app()``；按 ``--control``
目录里的 JSON 指令文件模拟「工位继续生产」（新增结果 / 迟到图片 / 原图清理 / 授权收窄）。就绪后把端口与
实例标识写进 ``--ready`` 文件。本脚本只读 VisionMonitor 代码，不改其仓库。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import socket
import threading
import time
from pathlib import Path

SITE = os.environ["VLP_E2E_SITE"]
TASK_A = "task-aaaa0000-0000-4000-8000-000000000001"
TASK_B = "task-bbbb0000-0000-4000-8000-000000000002"
CALLER_ALL = "trainer-main"
CALLER_A = "trainer-a"

POLICY_ALL = f"""
instance_id: {SITE}
display_name: 跨应用联调工位
grants:
  {CALLER_ALL}:
    kind: site_all_tasks
    site_id: {SITE}
  {CALLER_A}:
    kind: task_list
    site_id: {SITE}
    task_ids: [{TASK_A}]
"""

POLICY_NARROW = f"""
instance_id: {SITE}
display_name: 跨应用联调工位
grants:
  {CALLER_ALL}:
    kind: task_list
    site_id: {SITE}
    task_ids: [{TASK_A}]
  {CALLER_A}:
    kind: task_list
    site_id: {SITE}
    task_ids: [{TASK_A}]
"""


def _load_conftest(tree: Path):
    path = tree / "services" / "vision-monitor" / "tests" / "vlp" / "conftest.py"
    spec = importlib.util.spec_from_file_location("vm_vlp_conftest", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--cert", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--control", required=True)
    ap.add_argument("--ready", required=True)
    args = ap.parse_args()
    tree = Path(args.tree).resolve()

    # 代码必须来自导出树（PYTHONPATH 由调用方前置），不能是别处的 editable 安装
    import vision_monitor

    assert Path(vision_monitor.__file__).resolve().is_relative_to(tree), vision_monitor.__file__
    from vision_monitor.vlp.catalog import observation_id_of
    from vision_monitor.webapi.app import create_app

    ct = _load_conftest(tree)
    site = ct.SiteData(Path(args.data_root))
    policy_path = Path(args.data_root) / "vlp.yaml"
    if not policy_path.exists():
        policy_path.write_text(POLICY_ALL, encoding="utf-8")
    # 真实时钟 + 每次请求都刷新索引且逐次复核文件存在性（其夹具缺省用冻结时钟与 30s stat 节流，适合单测不适合联调）
    service, scanner = ct.make_service(site, policy_path, time.time, refresh_interval_s=0.0, stat_interval_s=0.0)

    ct.reset_web_context()
    ct.set_web_context(ct.WebContext(manager=ct._ManagerStub(), frame_store=None, logger=None, modbus_service=None,
                                      device_manager=None, reconfigurator=ct._ReconfigStub(), started_at=0.0,
                                      version=os.environ.get("VLP_E2E_VM_COMMIT", "unknown")))
    ct.attach(service)
    app = create_app()

    state = {"ts": 1_800_000_000.0, "frame": 1}

    seed_info: dict = {}

    def seed() -> None:
        """首批：任务甲 7 条结果 + 原图；任务乙 2 条；再加 1 条迟到图片（结果先到——首批先不落图）。"""
        for i in range(7):
            oid = site.add(TASK_A, state["frame"], state["ts"], model_id="mdl-x", model_sha8="ab12cd34")
            if i == 0:
                seed_info["first"] = {"observation_id": oid, "frame": state["frame"], "ts": state["ts"]}
            state["frame"] += 1
            state["ts"] += 1.0
        for _ in range(2):
            site.add(TASK_B, state["frame"], state["ts"])
            state["frame"] += 1
            state["ts"] += 1.0
        site.add_result(TASK_A, state["frame"], state["ts"], model_id="mdl-x", model_sha8="ab12cd34")  # 迟到图片：只落结果
        seed_info["late"] = {"observation_id": observation_id_of(TASK_A, state["ts"], state["frame"]),
                             "frame": state["frame"], "ts": state["ts"]}
        state["frame"] += 1
        state["ts"] += 1.0

    def control_loop() -> None:
        control = Path(args.control)
        control.mkdir(parents=True, exist_ok=True)
        while True:
            for cmd_file in sorted(control.glob("*.json")):
                try:
                    cmd = json.loads(cmd_file.read_text(encoding="utf-8"))
                except ValueError:
                    continue
                op = cmd.get("op")
                ack = {"op": op, "ok": True}
                try:
                    if op == "late_image":  # 迟到图片落盘：同任务 / 同帧号
                        site.add_image(TASK_A, cmd["frame"], cmd["ts"], delay=1.0)
                    elif op == "add":  # 工位继续生产：新结果 + 原图（可指定更早的采集时间）
                        ack["observation_id"] = site.add(cmd["task_id"], cmd["frame"], cmd["ts"], model_id="mdl-x", model_sha8="ab12cd34")
                    elif op == "remove_image":  # 原图被清理（保留期届满）
                        site.remove_image_file(cmd["task_id"], cmd["frame"], cmd["ts"])
                    elif op == "delete_record":  # 用户删图：索引行移除
                        site.rewrite_index_without(cmd["task_id"], cmd["frame"])
                    elif op == "narrow_grants":  # 授权收窄：trainer-main 从 site_all_tasks 退到只许任务甲
                        policy_path.write_text(POLICY_NARROW, encoding="utf-8")
                        os.utime(policy_path, None)
                        service.refresh(force=True)
                    elif op == "ping":
                        pass
                    else:
                        ack = {"op": op, "ok": False, "error": f"未知指令 {op!r}"}
                except Exception as exc:  # noqa: BLE001 — 回报给调用方，不让工位进程死掉
                    ack = {"op": op, "ok": False, "error": f"{type(exc).__name__}: {exc}"}
                tmp = cmd_file.with_suffix(".tmp")
                tmp.write_text(json.dumps(ack, ensure_ascii=False), encoding="utf-8")
                tmp.replace(cmd_file.with_suffix(".ack"))
                cmd_file.unlink()
            time.sleep(0.05)

    # 重启（同一数据根）不重复播种：首批留痕只落一次，重启后目录应与重启前一致（§5.2 身份不变、记录可定位）
    marker = Path(args.data_root) / ".seeded.json"
    if marker.exists():
        seed_info.update(json.loads(marker.read_text(encoding="utf-8")))
    else:
        seed()
        marker.write_text(json.dumps(seed_info), encoding="utf-8")
    service.refresh(force=True)
    threading.Thread(target=control_loop, daemon=True, name="e2e-control").start()

    import uvicorn

    class Server(uvicorn.Server):
        async def startup(self, sockets=None):
            await super().startup(sockets=sockets)
            if self.started:
                ready = Path(args.ready)
                payload = {"port": sockets[0].getsockname()[1], "instance_id": SITE,
                           "vision_monitor_file": vision_monitor.__file__, **seed_info}
                ready.with_suffix(".tmp").write_text(json.dumps(payload), encoding="utf-8")
                ready.with_suffix(".tmp").replace(ready)

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        config = uvicorn.Config(app, log_level="warning", ssl_certfile=args.cert, ssl_keyfile=args.key)
        Server(config).run(sockets=[sock])


if __name__ == "__main__":
    main()
