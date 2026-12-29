"""跨仓 HTTP 契约实测（可选）：VisionTrainer /v1 面 ↔ vrtoolkit 一致性套件（推理端行为参照）。

协调者 2026-12-30：两应用之间的 HTTP 契约要实测，不以单仓模拟替代最终联调。VisionMonitor 的 VLP 面尚未
开工，本文件先以 **vrtoolkit 契约提交自带的 kit** 作推理端参照：本进程用 uvicorn 在回环地址真实起
VisionTrainer 的 /v1 面，用 httpx 取发现 / 清单 / 详情 / 产物字节，喂给 ``kit.negotiate``、
``kit.distribution.ReleaseCatalog`` / ``detail`` / ``check_package`` / ``admit``——推理端参照模型接受，
即证明训练端发出的 HTTP 形状可被同版契约的消费方消费。

运行条件：本机存在 vrtoolkit 检出且含契约 pin 提交（f104c1fa）对象；kit 以 ``git archive`` 从该提交取到
临时目录导入，不看检出的当前 HEAD。路径取 ``VLP_VRTOOLKIT_PATH`` 或常见位置；不满足即跳过并打印原因
（CI 无该检出，不依赖本用例）。全程只读，不改 vrtoolkit。

回环明文仅为本测试夹具的进程内传输；生产连接的 HTTPS 强制由 tests/test_vlp_client.py 单独验证。
"""

from __future__ import annotations

import importlib
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from visiontrainer.vlp import CONTRACT_PIN
from vlp_helpers import CALLER_HEADER, AllowAllPolicy, HeaderAuthenticator, sha256

_CANDIDATES = [
    os.environ.get("VLP_VRTOOLKIT_PATH", ""),
    "/home/wuguang/orca/workspaces/vrtoolkit/vlp-runtime",
    "/home/wuguang/Desktop/workspace/vrtoolkit",
]


def _locate_vrtoolkit() -> Path | None:
    for cand in _CANDIDATES:
        if not cand:
            continue
        p = Path(cand)
        if (p / ".git").exists() and (p / "vlp" / "kit" / "distribution.py").is_file():
            return p
    return None


def _kit(tmp_path: Path):
    """只读导入 **契约 pin 提交**的 vrtoolkit kit；不依赖检出的当前 HEAD。

    以 ``git archive <pin> vlp/kit`` 把该提交的 kit 原样取到临时目录再导入——对 vrtoolkit 仓只读、
    不受其工作树当前分支影响。检出缺失或没有该提交对象即跳过（原因打印在 skip 里）。
    """
    root = _locate_vrtoolkit()
    if root is None:
        pytest.skip("未找到 vrtoolkit 检出：跨仓 HTTP 实测需本机有 vlp/kit（设 VLP_VRTOOLKIT_PATH）")
    pin = CONTRACT_PIN["commit"]
    if subprocess.run(["git", "-C", str(root), "cat-file", "-e", f"{pin}^{{commit}}"], capture_output=True).returncode != 0:
        pytest.skip(f"本地 vrtoolkit 没有契约 pin 提交 {pin[:8]}（fetch feature/vlp-integration 后可测）")
    target = tmp_path / f"vrtoolkit-{pin[:8]}"
    target.mkdir()
    archive = subprocess.run(["git", "-C", str(root), "archive", pin, "vlp/kit"], capture_output=True, check=True).stdout
    import io
    import tarfile

    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(target, filter="data")
    if str(target / "vlp") not in sys.path:
        sys.path.insert(0, str(target / "vlp"))  # 以 vlp/ 为包根（kit.__init__ 口径）
    return importlib.import_module("kit")


@pytest.fixture()
def live_server(tmp_path, datasets_root, detect_source, monkeypatch):
    """真实起 VisionTrainer /v1 面（uvicorn + 回环明文，仅夹具）；测试专用认证器 + 显式允许策略。"""
    kit = _kit(tmp_path)
    from visiontrainer import config as config_module
    from visiontrainer.main import create_app
    from vlp_helpers import vlp_cfg

    cfg = vlp_cfg(tmp_path)
    monkeypatch.setattr(config_module, "load_config", lambda path=None: cfg)
    app = create_app(cfg=cfg, serve_frontend=False, vlp_authenticator=HeaderAuthenticator(), vlp_policy=AllowAllPolicy())
    import uvicorn

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True, name="vlp-cross-repo")
    thread.start()
    deadline = time.time() + 15
    while time.time() < deadline and not server.started:
        time.sleep(0.05)
    assert server.started, "uvicorn 未在时限内启动"
    try:
        yield f"http://127.0.0.1:{port}", app, kit
    finally:
        server.should_exit = True
        thread.join(timeout=10)


class _Package:
    """推理端拿到下载字节后的「模型包」替身：manifest + read(path)。"""

    def __init__(self, manifest: dict[str, Any], files: dict[str, bytes]):
        self.manifest = manifest
        self._files = files

    def read(self, path: str) -> bytes | None:
        return self._files.get(path)


class _Machine:
    formats = frozenset({"onnx"})
    precisions = frozenset({"fp32"})
    preprocess = frozenset({"resize", "color_order", "normalize", "hwc_to_chw", "letterbox"})


def test_trainer_face_is_consumable_by_vrtoolkit_reference_over_real_http(live_server, datasets_root, detect_source):
    base, app, kit = live_server
    negotiate = importlib.import_module("kit.negotiate")
    dist = importlib.import_module("kit.distribution")
    # 管理面走进程外 HTTP 走通：stub 训练 → 导出 → 草稿 → 发布
    from vlp_helpers import create_draft, deployed, trained_run_uid

    with httpx.Client(base_url=base, timeout=30) as admin:
        run_uid = trained_run_uid(admin, datasets_root, detect_source)
        dep_id = deployed(admin, run_uid)
        draft = create_draft(admin, dep_id, model_family_id="fam-plate", model_id="mdl-plate", model_version_id="mv-plate-1",
                             evaluation="召回 0.97", training_source="plate 2026-12",
                             target={"kind": "allow_list", "site_ids": ["site-a"], "forbidden_site_ids": ["site-b"]})
        rid = draft["release_id"]
        r = admin.post(f"/api/v1/vlp/releases/{rid}/transition", json={"to": "published"})
        assert r.status_code == 200, r.text

    headers = {CALLER_HEADER: "site-a"}
    with httpx.Client(base_url=base, timeout=30, headers=headers) as c:
        # 1) 发现 → 协商参照：推理端连训练端，版本与能力协商 ok
        server = c.get("/v1/discovery").json()
        # 推理端已登记过本训练端：实例标识不变 → ok（kit.negotiate 以已登记来源为输入，不接受 None）
        result = negotiate.negotiate(registered={"instance_id": server["instance_id"], "address": base, "role": "trainer"},
                                     reconnect_address=base, server=server, consumer_versions=["1.0"])
        assert result["outcome"] == "ok" and result["common_versions"] == ["1.0"] and result["identity_changed"] is False
        # 同址换站：参照模型判 identity_changed（与 VisionTrainer 侧 negotiate 结论一致）
        other = negotiate.negotiate(registered={"instance_id": "trainer-other", "address": base, "role": "trainer"},
                                    reconnect_address=base, server=server, consumer_versions=["1.0"])
        assert other["outcome"] == "identity_changed" and other["old_checkpoint_reusable"] is False
        assert server["role"] == "trainer" and set(server["capabilities"]) == {"distribution"}

        # 2) 清单 → ReleaseCatalog（发布不漂移、同身份不换字节）
        releases = c.get("/v1/releases").json()
        assert [x["release_id"] for x in releases] == [rid]
        catalog = dist.ReleaseCatalog()
        for rel in releases:
            catalog.add(rel)
        selected = catalog.select(rid)
        assert catalog.resolve(selected)["release_id"] == rid
        assert dist.student_family(selected) == "fam-plate"
        assert dist.base_model_status(selected) == "present" and dist.base_model_version_id(selected) == "yolo11n"

        # 3) 详情 → 缺失明示 / 准入
        detail = dist.detail(c.get(f"/v1/releases/{rid}").json())
        assert detail["evaluation"] == "召回 0.97" and detail["training_source"] == "plate 2026-12"
        assert dist.admit(detail["target"], "site-a") == ("allowed", "")
        assert dist.admit(detail["target"], "site-b") == ("forbidden", "site-b")  # 明确禁止优先于允许
        assert dist.admit(detail["target"], "site-z") == ("not_allowed", "site-z")

        # 4) 下载 → check_package：身份一致、声明式边界、字节摘要、类别映射、本机预处理能力
        files: dict[str, bytes] = {}
        for a in detail["artifacts"]:
            resp = c.get(f"/v1/releases/{rid}/artifacts/{a['artifact_id']}")
            assert resp.status_code == 200 and resp.headers["x-request-id"]
            assert sha256(resp.content) == a["sha256"] and len(resp.content) == a["size_bytes"]
            files[a["path"]] = resp.content
        import yaml

        manifest = yaml.safe_load(files["manifest.yaml"])
        report = dist.check_package(_Package(manifest, files), _Machine,
                                    expected={"model_family_id": "fam-plate", "model_id": "mdl-plate", "model_version_id": "mv-plate-1"})
        assert report.ok, report.reasons
        assert report.selected_weight["path"] == "model.onnx"
        assert [m["name"] for m in report.interpretation.class_map] == ["car", "person"]
        # 类别顺序以清单为准：任务要求同序 → 无冲突；换序 → 只报冲突项，不排序
        assert dist.check_task_class_order(report.interpretation.class_map, [{"index": 0, "name": "car"}, {"index": 1, "name": "person"}]) is None
        assert dist.check_task_class_order(report.interpretation.class_map, [{"index": 0, "name": "person"}, {"index": 1, "name": "car"}])

    # 5) 撤回后：详情仍可查（无地址）、下载 410——与 ReleaseStore「不再返回权重、元数据仍可查」同义
    with httpx.Client(base_url=base, timeout=30, headers=headers) as c:
        r = c.post(f"/api/v1/vlp/releases/{rid}/transition", json={"to": "withdrawn", "reason": "跨仓实测撤回"})
        assert r.status_code == 200, r.text
        after = c.get(f"/v1/releases/{rid}")
        assert after.status_code == 200 and all("url" not in a for a in after.json()["artifacts"])
        assert after.json()["withdrawal"]["reason"] == "跨仓实测撤回"
        gone = c.get(f"/v1/releases/{rid}/artifacts/{rid}.model.onnx")
        assert gone.status_code == 410 and gone.json()["code"] == "expired"
        # 未认证：推理端参照默认关闭——训练端 fail-closed 语义在真实 HTTP 上同样成立
        with httpx.Client(base_url=base, timeout=30) as anon:
            assert anon.get("/v1/releases").status_code == 401
            assert anon.get("/v1/discovery").status_code == 200
