"""跨应用真实 HTTP(S) 联调（可选）：VisionTrainer 消费端 ↔ VisionMonitor 推理端只读服务。

协调者 2026-12-30：VisionMonitor 首批读服务已合入其 feature/vlp-integration@89e11a8；两应用之间的契约
MUST 以真实 HTTP 实测，不以单仓模拟替代。本用例把双方**作为两个进程**跑起来：

- 推理端：用 `git archive` 把锁定的 VisionMonitor 提交 导出到临时目录（只读，不改其仓库），以其工作区
  `.venv`（Python 3.10）运行 ``tests/vlp_e2e_producer_runner.py``——装配 VisionMonitor 自己的 VLP 读服务与
  Web 应用，uvicorn 在 127.0.0.1 以 **HTTPS** 真实起服务；合成工位与认证替身与其 ``tests/vlp/conftest.py`` 同款。
- 训练端：本仓 ``visiontrainer.vlp.client.VlpClient`` / ``sync.SyncState`` / ``assets`` / ``catalog``，
  仅 HTTPS、证书恒校验——信任根是本用例用 openssl 现场签的**本地 CA**（IP SAN=127.0.0.1），不关闭校验。
- 显式测试认证：请求头 ``x-test-caller``（双方契约测试同款替身，spec §4.3 允许；凭据形式未决）。

覆盖 VisionMonitor 联调计划第 6 节步骤 1–7（发现 / 基线 / 增量 / 资源 / 范围 / 撤权 / 重启）；分发（步骤 8）
依赖反向分发身份裁决与对端消费实现，本用例不覆盖。跳过条件：本机无含该提交的 VisionMonitor 检出、无其
`.venv`、无 openssl——CI 环境即跳过，不依赖本用例。

单一测试函数按阶段执行：xdist 并行下多测试函数的顺序不可控，阶段必须串行。
"""

from __future__ import annotations

import json
from contextlib import ExitStack
import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

from visiontrainer.vlp.assets import fetch, is_saved
from visiontrainer.vlp.client import VlpClient, VlpConfigError, VlpTransportError
from visiontrainer.vlp.discovery import negotiate, validate_discovery
from visiontrainer.vlp.errors import VlpError
from visiontrainer.vlp.sync import SyncState
from visiontrainer.vlp.sources import Source
from vlp_helpers import assert_contract

INITIAL = "89e11a8772e02d2ea990b2e5a9008b0fbb734bd6"
PERSISTENT = "334a28c3f8ffa242d244021bbbd1e1735d76dc3a"
VM_COMMIT = os.environ.get("VLP_VM_COMMIT", PERSISTENT)
VT_COMMIT_FILE = Path(__file__).parent / "vlp_contract" / "PIN.json"
_CANDIDATES = [os.environ.get("VLP_VISIONMONITOR_PATH", "")]
SITE = "site-test-0001"
CALLER_ALL = {"x-test-caller": "trainer-main"}
CALLER_A = {"x-test-caller": "trainer-a"}
TASK_A = "task-aaaa0000-0000-4000-8000-000000000001"
TASK_B = "task-bbbb0000-0000-4000-8000-000000000002"


# ---------------------------------------------------------------- 前置：VisionMonitor 导出树 / venv / 证书


def _locate_vm() -> Path | None:
    for cand in _CANDIDATES:
        if cand and (Path(cand) / ".git").exists() and (Path(cand) / ".venv" / "bin" / "python").exists():
            return Path(cand)
    return None


def _preconditions() -> tuple[Path, Path]:
    if VM_COMMIT not in (INITIAL, PERSISTENT):
        pytest.fail("VLP_VM_COMMIT 须选用受测的完整提交号")
    root = _locate_vm()
    if root is None:
        pytest.skip("未找到带 .venv 的 VisionMonitor 检出：跨应用联调需本机有该仓（设 VLP_VISIONMONITOR_PATH）")
    if subprocess.run(["git", "-C", str(root), "cat-file", "-e", f"{VM_COMMIT}^{{commit}}"], capture_output=True).returncode != 0:
        pytest.skip(f"本地 VisionMonitor 没有提交 {VM_COMMIT[:8]}（fetch feature/vlp-integration 后可测）")
    if shutil.which("openssl") is None:
        pytest.skip("无 openssl：无法现场签发本地 CA 与服务端证书")
    py = root / ".venv" / "bin" / "python"
    ver = subprocess.run([str(py), "-c", "import sys;print(sys.version_info[:2])"], capture_output=True, text=True).stdout.strip()
    if ver != "(3, 10)":
        pytest.skip(f"VisionMonitor .venv 不是其 requires-python（==3.10.*）的解释器：{ver}")
    return root, py


def _make_certs(tmp: Path) -> tuple[Path, Path, Path, Path]:
    """本地 CA + 服务端证书（IP SAN=127.0.0.1）。返回 (ca_pem, server_pem, server_key, 另一无关 CA)。"""
    d = tmp / "tls"
    d.mkdir()
    run = lambda *a: subprocess.run(["openssl", *a], check=True, capture_output=True, cwd=d)  # noqa: E731
    run("req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", "ca.key", "-out", "ca.pem", "-days", "2",
        "-subj", "/CN=VLP E2E Local CA", "-addext", "basicConstraints=critical,CA:TRUE",
        "-addext", "keyUsage=critical,keyCertSign,cRLSign")
    run("req", "-newkey", "rsa:2048", "-nodes", "-keyout", "server.key", "-out", "server.csr", "-subj", "/CN=127.0.0.1")
    (d / "san.ext").write_text("subjectAltName=IP:127.0.0.1,DNS:localhost\n", encoding="utf-8")
    run("x509", "-req", "-in", "server.csr", "-CA", "ca.pem", "-CAkey", "ca.key", "-CAcreateserial",
        "-out", "server.pem", "-days", "2", "-extfile", "san.ext")
    # 另一无关 CA：证明客户端不是「接受任意证书」
    run("req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", "other.key", "-out", "other-ca.pem", "-days", "2",
        "-subj", "/CN=Unrelated CA")
    return d / "ca.pem", d / "server.pem", d / "server.key", d / "other-ca.pem"


class Producer:
    """推理端子进程句柄：拉起、就绪等待、控制指令、停止。"""

    def __init__(self, tmp: Path, tree: Path, py: Path, certs: tuple[Path, Path, Path, Path], label: str, site=SITE):
        self.site = site
        self.clients = ExitStack()
        self.tmp, self.tree, self.py = tmp, tree, py
        self.cert, self.key = str(certs[1]), str(certs[2])
        self.data_root = tmp / "site"
        self.control = tmp / f"control-{label}"
        self.ready = tmp / f"ready-{label}.json"
        self.proc: subprocess.Popen | None = None
        self.port: int | None = None
        self.info: dict = {}

    def start(self) -> "Producer":
        self.data_root.mkdir(parents=True, exist_ok=True)
        self.control.mkdir(parents=True, exist_ok=True)
        self.ready.unlink(missing_ok=True)
        env = {**os.environ,
               "PYTHONPATH": os.pathsep.join([str(self.tree / "services" / "vision-monitor" / "src"),
                                              str(self.tree / "packages" / "protocol" / "src")]),
               "VLP_E2E_SITE": self.site, "VLP_E2E_VM_COMMIT": VM_COMMIT[:8], "PYTHONDONTWRITEBYTECODE": "1"}
        log = self.clients.enter_context((self.tmp / (self.ready.stem + ".log")).open("w+"))
        self.proc = subprocess.Popen(
            [str(self.py), str(Path(__file__).with_name("vlp_e2e_producer_runner.py")),
             "--tree", str(self.tree), "--data-root", str(self.data_root), "--cert", self.cert, "--key", self.key,
             "--control", str(self.control), "--ready", str(self.ready)],
            env=env, stdout=log, stderr=subprocess.STDOUT, text=True)
        deadline = time.time() + 40
        while time.time() < deadline and not self.ready.exists():
            if self.proc.poll() is not None:
                log.seek(0)
                out = log.read()
                raise RuntimeError(f"推理端进程提前退出（{self.proc.returncode}）：\n{out[-4000:]}")
            time.sleep(0.1)
        assert self.ready.exists(), "推理端未在时限内就绪"
        self.info = json.loads(self.ready.read_text(encoding="utf-8"))
        self.port = self.info["port"]
        return self

    def cmd(self, **command) -> dict:
        """向工位发一条控制指令并等回执（模拟「工位继续生产」）。"""
        name = f"{time.time_ns():020d}-{command['op']}"
        (self.control / f"{name}.json").write_text(json.dumps(command), encoding="utf-8")
        ack = self.control / f"{name}.ack"
        deadline = time.time() + 10
        while time.time() < deadline and not ack.exists():
            time.sleep(0.05)
        assert ack.exists(), f"工位未回执 {command}"
        return json.loads(ack.read_text(encoding="utf-8"))

    def client(self, *, ca_file: str, headers: dict | None = None) -> VlpClient:
        def auth(request):
            for k, v in (headers or {}).items():
                request.headers[k] = v
            return request

        return self.clients.enter_context(VlpClient(f"https://127.0.0.1:{self.port}", auth=auth, ca_file=ca_file, timeout=20.0))

    def stop(self) -> None:
        self.clients.close()
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()


# ---------------------------------------------------------------- 联调


def test_trainer_consumes_real_vision_monitor_over_https(tmp_path, record_property, request):
    vm_root, vm_py = _preconditions()
    tree = tmp_path / f"vision-monitor-{VM_COMMIT[:8]}"
    tree.mkdir()
    archive = subprocess.run(["git", "-C", str(vm_root), "archive", VM_COMMIT], capture_output=True, check=True).stdout
    import io
    import tarfile

    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(tree, filter="data")
    certs = _make_certs(tmp_path)
    ca_pem, other_ca = str(certs[0]), str(certs[3])
    vt_commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                               cwd=Path(__file__).resolve().parent.parent).stdout.strip()
    evidence: dict = {"vision_monitor_commit": VM_COMMIT, "vision_monitor_python": subprocess.run(
        [str(vm_py), "-c", "import sys;print(sys.version.split()[0])"], capture_output=True, text=True).stdout.strip(),
        "visiontrainer_commit": vt_commit, "contract_pin": json.loads(VT_COMMIT_FILE.read_text(encoding="utf-8"))["upstream_commit"],
        "tls": "openssl 本地 CA（IP SAN=127.0.0.1）+ 服务端证书；客户端 ca_file 校验，未关闭校验",
        "auth": "x-test-caller 测试替身（双方 conftest 同款；凭据形式未决）", "steps": {}}
    producer = Producer(tmp_path, tree, vm_py, certs, label="run1")
    request.addfinalizer(producer.stop)
    producer.start()
    evidence["vision_monitor_module"] = producer.info["vision_monitor_file"]
    try:
        # ---- 步骤 0：传输保护是真的（§4.3）：系统信任根 / 无关 CA 都握手失败；只有本地 CA 可通；明文被拒
        with pytest.raises(VlpTransportError):  # 系统信任根不含本地 CA → 握手失败
            with VlpClient(f"https://127.0.0.1:{producer.port}", timeout=10.0) as untrusted:
                untrusted.discover()
        with pytest.raises(VlpTransportError):
            producer.client(ca_file=other_ca).discover()
        with pytest.raises(VlpConfigError):
            VlpClient(f"http://127.0.0.1:{producer.port}")
        c = producer.client(ca_file=ca_pem, headers=CALLER_ALL)
        assert c.verify == ca_pem
        evidence["steps"]["0-tls"] = "系统信任根与无关 CA 均握手失败（证书校验生效），本地 CA 通过，http:// 被拒"

        # ---- 步骤 1：发现与协商（发现可匿名）
        anon = producer.client(ca_file=ca_pem)
        server = anon.discover()
        assert_contract(server, "discovery.schema.json")
        assert server["instance_id"] == SITE and server["role"] == "producer" and server["protocol_versions"] == ["1.0"]
        assert set(server["capabilities"]) == {"catalog", "assets", "sync"}  # 未声明续传 / 反馈：不声明未提供的能力
        assert validate_discovery(server) == []
        result = negotiate(registered=None, server=server)
        assert result.ok and result.resume_enabled is False and result.consumer_behavior == "whole_file_retry"
        again = negotiate(registered={"instance_id": SITE}, server=server)
        assert again.ok and again.identity_changed is False
        evidence["steps"]["1-discovery"] = {"instance_id": server["instance_id"], "capabilities": server["capabilities"],
                                            "outcome": result.outcome, "consumer_behavior": result.consumer_behavior}

        # 独立信任根、独立工位根，故意复用任务、观测和资源标识。
        other_dir = tmp_path / "other"
        other_dir.mkdir()
        other_certs = _make_certs(other_dir)
        other = Producer(other_dir, tree, vm_py, other_certs, "other", site="site-test-0002")
        request.addfinalizer(other.stop)
        other.start()
        mappings = {TASK_A: {"project1", "project2"}}
        first = Source(SITE, "trainer-main", mappings, lambda: producer.client(ca_file=ca_pem, headers=CALLER_ALL))
        second = Source(other.site, "trainer-main", mappings,
                        lambda: other.client(ca_file=str(other_certs[0]), headers=CALLER_ALL))
        assert first.sync()["count"] == second.sync()["count"] == 7
        rows = first.observations("project1") + second.observations("project1")
        assert len({r["observation"]["observation_id"] for r in rows}) == 7
        assert len({(r["instance_id"], r["observation"]["observation_id"]) for r in rows}) == 14
        assert first.observations("project1") == first.observations("project2")
        other.stop()
        assert second.sync()["status"] == "offline"
        assert first.sync()["status"] == "synced"
        evidence["steps"]["dual"] = {"unique_local": len(rows), "unique_remote_ids": 7,
                                      "offline": other.site, "synced": SITE}
        # ---- 步骤 2：目录 + 基线（翻完所有页，唯一观测数 == observation_total）
        tasks = c.list_tasks()
        assert {t["task_id"] for t in tasks} == {TASK_A, TASK_B}
        stats_all = c.stats()
        assert_contract(stats_all, "page.schema.json", subschema="#/$defs/stats")
        ids, position = [], None
        pages = 0
        while True:
            page = c.list_observations(page_size=3, position=position)
            assert_contract(page, "page.schema.json")
            pages += 1
            ids += [o["observation_id"] for o in page["items"]]
            position = page["next"]
            if position is None:
                break
        assert len(ids) == len(set(ids)) == stats_all["observation_total"], "遍历全部页的唯一观测数 MUST == 统计"
        detail = c.get_observation(ids[0])
        assert_contract(detail, "observation.schema.json")
        assert detail["per_capture"] == "missing" and detail["resources"] and all(r["kind"] == "full" for r in detail["resources"])
        st = SyncState(instance_id=SITE, caller="trainer-main", task_ids={TASK_A, TASK_B})
        st.build_baseline(c, task_ids={TASK_A, TASK_B}, page_size=3)
        assert len(st.index) == stats_all["observation_total"]
        assert st.cursor["instance_id"] == SITE and st.cursor["caller"] == "trainer-main"
        assert set(st.cursor["query"]["task_ids"]) == {TASK_A, TASK_B}
        baseline_page = c.sync_baseline(task_ids=[TASK_A, TASK_B], page_size=2)
        assert_contract(baseline_page, "page.schema.json")
        changes_page = c.sync_changes(st.cursor)
        assert_contract(changes_page, "changes.schema.json")
        assert changes_page["has_more"] is False and changes_page["changes"] == []
        evidence["steps"]["2-baseline"] = {"pages": pages, "observation_total": stats_all["observation_total"], "indexed": len(st.index)}

        # ---- 步骤 4（先于增量做）：资源——按标识下载并核对长度与 sha256，再批量取描述
        rid = detail["resources"][0]["resource_id"]
        got = c.fetch_resource(rid)
        assert got.verified and got.kind == "full" and got.version, (got.sha256, len(got.data))
        desc = {r["resource_id"]: r for r in c.get_observation(ids[0])["resources"]}
        res = fetch(c, desc[rid])
        assert is_saved(res, wanted="full")
        batch = c.fetch_resources_batch([rid, rid])
        assert [i["resource_id"] for i in batch] == [rid, rid] and batch[0]["status"] == "available"
        assert_contract(batch[0]["descriptor"], "resource.schema.json")
        # 续传：对端未声明；If-Match 不匹配 → 412 version_mismatch（MUST NOT 拼接）
        with pytest.raises(VlpError) as pi:
            c.fetch_resource(rid, if_match="not-the-version")
        assert pi.value.code == "version_mismatch" and pi.value.http_status == 412
        evidence["steps"]["4-resources"] = {"resource_id": rid, "bytes": len(got.data), "sha256_prefix": got.sha256[:12],
                                            "if_match_mismatch": pi.value.code}

        # ---- 步骤 3：增量——工位继续生产（迟到图片、更早采集时间的记录、原图被清理），重放不重复
        late = producer.info["late"]
        before = dict(st.index)
        ack = producer.cmd(op="late_image", frame=late["frame"], ts=late["ts"])
        assert ack["ok"], ack
        ack = producer.cmd(op="add", task_id=TASK_A, frame=9001, ts=late["ts"] + 5.0)
        assert ack["ok"], ack
        early_ts = producer.info["first"]["ts"] + 0.5  # 比基线已读页末条更早的采集时间
        ack = producer.cmd(op="add", task_id=TASK_A, frame=9002, ts=early_ts)
        assert ack["ok"], ack
        victim = producer.info["first"]
        ack = producer.cmd(op="remove_image", task_id=TASK_A, frame=victim["frame"], ts=victim["ts"])
        assert ack["ok"], ack
        assert st.catch_up(c, page_size=2) is False  # 无缺口：增量读到
        stats_after = c.stats()
        assert len(st.index) == stats_after["observation_total"]
        assert late["observation_id"] in st.index, "迟到图片补齐后观测出现"
        expired = st.index[victim["observation_id"]]
        assert any(r["status"] == "expired" for r in expired["resources"]), "原图被清理 → resource_expired"
        assert st.index[victim["observation_id"]]["resources"], "记录仍在"
        # 重放：再读一次追平页不产生重复、不改变索引
        snapshot = {k: json.dumps(v, sort_keys=True) for k, v in st.index.items()}
        st.catch_up(c)
        assert {k: json.dumps(v, sort_keys=True) for k, v in st.index.items()} == snapshot
        evidence["steps"]["3-incremental"] = {"before": len(before), "after": len(st.index), "late_arrived": late["observation_id"],
                                              "expired": victim["observation_id"], "catch_up_gap": st.last_gap}

        # ---- 步骤 5：范围——任务清单授权的调用方请求范围外任务 / 资源 / 他人游标 → forbidden / cursor_invalid
        ca = producer.client(ca_file=ca_pem, headers=CALLER_A)
        assert [t["task_id"] for t in ca.list_tasks()] == [TASK_A]
        for call in (lambda: ca.stats(task_ids=[TASK_B]), lambda: ca.list_observations(task_ids=[TASK_B]),
                     lambda: ca.sync_baseline(task_ids=[TASK_B])):
            with pytest.raises(VlpError) as pi:
                call()
            assert pi.value.code == "forbidden" and pi.value.http_status == 403, (pi.value.code, pi.value.http_status)
        obs_b = next(o for o in st.index.values() if o["task_id"] == TASK_B)
        with pytest.raises(VlpError) as pi:
            ca.get_observation(obs_b["observation_id"])
        assert pi.value.code == "forbidden"
        with pytest.raises(VlpError) as pi:
            ca.fetch_resource(obs_b["resources"][0]["resource_id"])
        assert pi.value.code == "forbidden"
        with pytest.raises(VlpError) as pi:  # trainer-main 签发的游标给 trainer-a 用 → 拒收（签发对象绑定）
            ca.sync_changes(st.cursor)
        assert pi.value.code == "cursor_invalid" and pi.value.recoverable_from
        with pytest.raises(VlpError) as pi:  # 未认证：数据读取 401
            anon.list_tasks()
        assert pi.value.code == "unauthorized"
        evidence["steps"]["5-scope"] = "范围外任务 / 资源 / 他人游标 → forbidden / cursor_invalid；未认证 401"

        # ---- 步骤 6：撤权——收窄授权后沿用旧游标 → 409 cursor_invalid 带 recoverable_from → 重建基线
        assert producer.cmd(op="narrow_grants")["ok"]
        old_pos = st.cursor["position"]
        assert st.catch_up(c) is True  # 游标失效 → 重建 → 报缺口
        assert st.last_gap and st.last_gap[0] == old_pos and st.last_gap[1]
        assert all(o["task_id"] == TASK_A for o in st.index.values()), "重建后的可见范围只剩任务甲"
        assert st.task_ids == {TASK_A, TASK_B}  # 本地范围未改；服务方已按新授权收窄
        with pytest.raises(VlpError) as pi:
            c.stats(task_ids=[TASK_B])
        assert pi.value.code == "forbidden"
        assert len(st.index) == c.stats()["observation_total"]
        evidence["steps"]["6-revoke"] = {"old_position": old_pos, "recoverable_from": st.last_gap[1], "rebuilt": len(st.index)}

        assert not st.catch_up(c)
        # ---- 步骤 7：同数据根、同授权重启
        producer.stop()
        restarted = Producer(tmp_path, tree, vm_py, certs, label="run2")
        restarted.data_root = producer.data_root  # 同一数据根；控制目录与就绪文件独立
        request.addfinalizer(restarted.stop)
        restarted.start()
        assert restarted.info["instance_id"] == SITE  # 重启后实例标识不变（§5.2）
        c2 = restarted.client(ca_file=ca_pem, headers=CALLER_ALL)
        server2 = c2.discover()
        assert server2["instance_id"] == SITE
        st2 = SyncState(instance_id=SITE, caller="trainer-main", task_ids={TASK_A})
        st2.build_baseline(c2, task_ids={TASK_A}, page_size=3)
        if VM_COMMIT == INITIAL:
            assert st.catch_up(c2) is True
        else:
            assert st.catch_up(c2) is False
        assert set(st2.index) == set(st.index)
        assert len(st2.index) == c2.stats()["observation_total"]
        evidence["steps"]["7-restart"] = {"instance_id_stable": True, "indexed": len(st2.index),
                                            "resumed": VM_COMMIT != INITIAL}
        restarted.stop()
    finally:
        producer.stop()

    evidence["not_covered"] = [
        "分发（步骤 8）：推理端消费训练端 /v1 面——依赖 §4.3 反向分发身份裁决与对端实现，本用例不覆盖",
        "真实凭据交换：双方均为 x-test-caller 测试替身（凭据形式未决）",
        "续传分段：推理端首批不声明 resumable（整文件重试已验证）",
        "现场反馈：推理端首批不声明 feedback",
        "逐拍 / 裁剪 / 缩略图：推理端首批只装配原图为 full 资源，per_capture 恒 missing",
        "生产负载下的隔离与限流（推理端任务 3.5 / 6.4，须真机）",
    ]
    evidence["result"] = "passed"
    out = Path(os.environ.get("VLP_EVIDENCE_DIR", tmp_path))
    out.mkdir(parents=True, exist_ok=True)
    (out / f"evidence-{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    record_property("vlp_e2e_evidence", json.dumps(evidence, ensure_ascii=False))
