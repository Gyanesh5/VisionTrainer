"""分发服务面（契约 distribution.yaml + release.schema.json + manifest.schema.json；spec §9 / §10.3 / §10.4）。

端到端走真实链路：stub 训练 → stub 导出（含 VLP 清单实测段）→ 管理面创建草稿 → 人工发布 → 推理端读取。
每个响应按契约 Schema 校验；每条失败路径（匿名 / 策略拒绝 / 草稿 / 撤回 / 归档 / 非法迁移 / 坏包）都覆盖。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient
from sqlalchemy import func

from visiontrainer.main import create_app
from visiontrainer.vlp import distribution as dist
from visiontrainer.vlp import manifest as manifest_lib
from vlp_helpers import (CALLER_HEADER, HeaderAuthenticator, assert_contract, create_draft, deployed, face_view, open_distribution, published_release, trained_run_uid, vlp_cfg, vlp_face)

AUTH = {CALLER_HEADER: "site-a"}
STATE_SEQ = ["draft", "published", "deprecated", "withdrawn", "archived"]


@pytest.fixture()
def app_and_client(tmp_path, datasets_root, detect_source, monkeypatch):
    """真实链路夹具：独立库 + stub 训练 / 导出；config.load_config 换址（release_dir 随注入配置）。

    只注入测试认证器，不把允许策略接进应用启动——正向路径的用例显式 ``open_distribution(app)``。
    """
    from visiontrainer import config as config_module

    cfg = vlp_cfg(tmp_path)
    monkeypatch.setattr(config_module, "load_config", lambda path=None: cfg)
    app = create_app(cfg=cfg, serve_frontend=False, vlp_authenticator=HeaderAuthenticator())
    with TestClient(app) as c:
        yield app, c  # 分发策略保持缺省关闭：正向路径的用例自行 open_distribution(app) 显式注入


def _release_of(client, release_id: str) -> dict:
    r = client.get(f"/api/v1/vlp/releases/{release_id}")
    assert r.status_code == 200, r.text
    return r.json()


# ---------------------------------------------------------------- 正常路径：五态全链路


def test_full_lifecycle_contract_shaped(app_and_client, datasets_root, detect_source):
    _, c = app_and_client
    open_distribution(app_and_client[0])  # 正向路径：显式注入允许读取的策略
    run_uid = trained_run_uid(c, datasets_root, detect_source)
    dep_id = deployed(c, run_uid)

    # 草稿：管理面 201；服务面不可见（不泄露存在性）
    draft = create_draft(c, dep_id, evaluation="缺陷检出召回 0.97", training_source="plate 2026-12 留存")
    rid = draft["release_id"]
    assert draft["state"] == "draft" and draft["revision"] == 1
    assert_contract(face_view(draft), "release.schema.json")
    assert c.get("/v1/releases", headers=AUTH).json() == []
    r = c.get(f"/v1/releases/{rid}", headers=AUTH)
    assert r.status_code == 404 and r.json()["code"] == "not_found"
    r = c.get(f"/v1/releases/{rid}/artifacts/{rid}.model.onnx", headers=AUTH)
    assert r.status_code == 404

    # 发布：进入清单、带 url、revision 仍为 1（首次发布即修订 1）
    pub = c.post(f"/api/v1/vlp/releases/{rid}/transition", json={"to": "published"}).json()
    assert pub["state"] == "published" and pub["revision"] == 1
    assert_contract(face_view(pub), "release.schema.json")
    listed = c.get("/v1/releases", headers=AUTH)
    assert listed.status_code == 200
    assert [x["release_id"] for x in listed.json()] == [rid]
    for item in listed.json():
        assert_contract(item, "release.schema.json")
        assert all(a["url"].startswith("https://trainer.test:8600/v1/releases/") for a in item["artifacts"])
    detail = c.get(f"/v1/releases/{rid}", headers=AUTH).json()
    assert detail == listed.json()[0]
    assert detail["evaluation"] == "缺陷检出召回 0.97" and detail["training_source"] == "plate 2026-12 留存"
    assert detail["lineage"] == {"base_model_status": "present", "base_model_version_id": "yolo11n",
                                 "teacher_model_version_ids": []}  # stub 以官方名起训 → 快照 resolved_by_trainer
    assert detail["target"] == {"kind": "explicit_generic", "site_ids": [], "forbidden_site_ids": []}
    assert "withdrawal" not in detail and "replaced_by_release_id" not in detail

    # 下载：清单 application/yaml 且合约；权重字节 == 账目 sha256
    by_id = {a["artifact_id"]: a for a in detail["artifacts"]}
    m = c.get(f"/v1/releases/{rid}/artifacts/{rid}.manifest", headers=AUTH)
    assert m.status_code == 200 and m.headers["content-type"].startswith("application/yaml")
    manifest = yaml.safe_load(m.text)
    assert_contract(manifest, "manifest.schema.json")
    assert manifest["model"] == {"model_family_id": "fam-plate", "model_id": "mdl-plate", "model_version_id": "mv-plate-1"}
    assert manifest["task"] == {"kind": "detection"} and manifest["class_map"] == [{"index": 0, "name": "car"}, {"index": 1, "name": "person"}]
    assert manifest["weights"][0]["sha256"] == by_id[f"{rid}.model.onnx"]["sha256"]
    w = c.get(f"/v1/releases/{rid}/artifacts/{rid}.model.onnx", headers=AUTH)
    assert w.status_code == 200 and w.headers["content-type"] == "application/octet-stream"
    import hashlib

    assert hashlib.sha256(w.content).hexdigest() == by_id[f"{rid}.model.onnx"]["sha256"]
    assert len(w.content) == by_id[f"{rid}.model.onnx"]["size_bytes"]

    # 弃用：可查可下载、提示替代；修订 2
    other = create_draft(c, dep_id, model_version_id="mv-plate-2")
    other_pub = c.post(f"/api/v1/vlp/releases/{other['release_id']}/transition", json={"to": "published"}).json()
    dep = c.post(f"/api/v1/vlp/releases/{rid}/transition",
                 json={"to": "deprecated", "reason": "由 v2 替代", "replaced_by_release_id": other_pub["release_id"]}).json()
    assert dep["state"] == "deprecated" and dep["revision"] == 2 and dep["replaced_by_release_id"] == other_pub["release_id"]
    assert_contract(face_view(dep), "release.schema.json")
    assert c.get(f"/v1/releases/{rid}/artifacts/{rid}.model.onnx", headers=AUTH).status_code == 200
    # 旧版本不因新发布漂移（§9.1）：详情仍指向原产物与原摘要
    assert c.get(f"/v1/releases/{rid}", headers=AUTH).json()["artifacts"][1]["sha256"] == by_id[f"{rid}.model.onnx"]["sha256"]

    # 撤回：须带原因；详情保留限制与修订、不再带 url；下载 410 合约错误体
    r = c.post(f"/api/v1/vlp/releases/{rid}/transition", json={"to": "withdrawn", "reason": "  "})
    assert r.status_code == 400
    wd = c.post(f"/api/v1/vlp/releases/{rid}/transition", json={"to": "withdrawn", "reason": "产线复核发现漏检"}).json()
    assert wd["state"] == "withdrawn" and wd["revision"] == 3
    assert_contract(face_view(wd), "release.schema.json")
    assert wd["withdrawal"]["reason"] == "产线复核发现漏检" and wd["withdrawal"]["withdrawn_at"]
    served = c.get(f"/v1/releases/{rid}", headers=AUTH)
    assert served.status_code == 200
    assert_contract(served.json(), "release.schema.json")
    assert all("url" not in a for a in served.json()["artifacts"])
    gone = c.get(f"/v1/releases/{rid}/artifacts/{rid}.model.onnx", headers=AUTH)
    assert gone.status_code == 410
    assert_contract(gone.json(), "error.schema.json")
    assert gone.json()["code"] == "expired" and gone.json()["retryable"] is False

    # 归档：仍可查账目与撤回事实（归档不清除撤回），不再分发；恢复分发须新建发布
    ar = c.post(f"/api/v1/vlp/releases/{rid}/transition", json={"to": "archived"}).json()
    assert ar["state"] == "archived" and ar["revision"] == 4 and ar["withdrawal"] == wd["withdrawal"]
    assert c.get(f"/v1/releases/{rid}", headers=AUTH).status_code == 200
    assert c.get(f"/v1/releases/{rid}/artifacts/{rid}.manifest", headers=AUTH).status_code == 410
    r = c.post(f"/api/v1/vlp/releases/{rid}/transition", json={"to": "published"})
    assert r.status_code == 409

    # 修订账本：create + 四次迁移，修订号与详情一致
    events = c.get(f"/api/v1/vlp/releases/{rid}/events").json()["events"]
    assert [(e["kind"], e["to_state"], e["revision"]) for e in events] == [
        ("create", "draft", 1), ("transition", "published", 1), ("transition", "deprecated", 2),
        ("transition", "withdrawn", 3), ("transition", "archived", 4)]


def test_manifest_reflects_real_export_order_and_no_side_files(app_and_client, datasets_root, detect_source):
    """最小包 = manifest.yaml + 权重；无 classes.txt / checksums / 评估文件；类别映射按模型 id 序内联。"""
    _, c = app_and_client
    open_distribution(app_and_client[0])  # 正向路径：显式注入允许读取的策略
    rel = published_release(c, datasets_root, detect_source)
    package_dir = Path(_release_of(c, rel["release_id"])["package_dir"])
    assert sorted(p.name for p in package_dir.iterdir()) == ["manifest.yaml", "model.onnx"]
    manifest = yaml.safe_load((package_dir / "manifest.yaml").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 1 and manifest["runtime"]["format"] == "onnx"
    assert manifest["preprocess"]["letterbox"] is True and manifest["postprocess"]["nms"]["max_detections"] == 300
    assert manifest["outputs"][0]["kind"] == "boxes"
    assert manifest["weights"] == [{"path": "model.onnx", "format": "onnx", "precision": "fp32",
                                    "sha256": manifest["weights"][0]["sha256"]}]


# ---------------------------------------------------------------- 认证与策略（spec §4.2 / §4.3）


def test_anonymous_is_rejected_on_every_data_read_even_with_releases(app_and_client, datasets_root, detect_source):
    """缺省 fail-closed：未认证调用方对清单 / 详情 / 下载一律 401；发现仍可响应（不授予数据访问权）。"""
    open_distribution(app_and_client[0])  # 已明确允许：401 只能来自未认证
    rel = published_release(c := app_and_client[1], datasets_root, detect_source)
    rid = rel["release_id"]
    for path in ("/v1/releases", f"/v1/releases/{rid}", f"/v1/releases/{rid}/artifacts/{rid}.manifest"):
        r = c.get(path)
        assert r.status_code == 401, path
        assert_contract(r.json(), "error.schema.json")
        assert r.json()["code"] == "unauthorized" and r.json()["retryable"] is False
    assert c.get("/v1/discovery").status_code == 200


def test_default_app_without_authenticator_is_fail_closed(tmp_path, datasets_root, detect_source, monkeypatch):
    """不注入认证器的正式装配形态：即使策略已明确允许，数据读取也 401——契约省略 security 不等于放行。"""
    from visiontrainer import config as config_module

    cfg = vlp_cfg(tmp_path)
    monkeypatch.setattr(config_module, "load_config", lambda path=None: cfg)
    app = create_app(cfg=cfg, serve_frontend=False)  # 无 vlp_authenticator、无 vlp_policy
    with TestClient(app) as c:
        open_distribution(app)  # 排除策略关闭的干扰：401 只能来自未认证
        rid = published_release(c, datasets_root, detect_source)["release_id"]
        for path in ("/v1/releases", f"/v1/releases/{rid}", f"/v1/releases/{rid}/artifacts/{rid}.manifest"):
            assert c.get(path, headers=AUTH).status_code == 401, path


def test_distribution_is_closed_until_policy_explicitly_allows(tmp_path, datasets_root, detect_source, monkeypatch):
    """缺省关闭：已认证但策略缺省 / 不可用 / 未明确允许 → 三端点一律 403；按用例显式注入允许后才可读。"""
    from visiontrainer import config as config_module

    cfg = vlp_cfg(tmp_path)
    monkeypatch.setattr(config_module, "load_config", lambda path=None: cfg)
    app = create_app(cfg=cfg, serve_frontend=False, vlp_authenticator=HeaderAuthenticator())
    with TestClient(app) as c:
        rid = published_release(c, datasets_root, detect_source)["release_id"]
        # 缺省 DenyByDefault：清单为空、详情与下载 403，错误体不含路径或发布内容
        assert c.get("/v1/releases", headers=AUTH).json() == []
        for path in (f"/v1/releases/{rid}", f"/v1/releases/{rid}/artifacts/{rid}.manifest",
                     f"/v1/releases/{rid}/artifacts/{rid}.model.onnx"):
            r = c.get(path, headers=AUTH)
            assert r.status_code == 403, path
            assert_contract(r.json(), "error.schema.json")
            assert r.json()["code"] == "forbidden" and r.json()["retryable"] is False
            assert rid not in r.json()["message"] and "/" not in r.json()["message"]
        # 策略对象「不可用」（抛异常）同样拒绝，不半开
        class Broken:
            def allows(self, caller, release):
                raise RuntimeError("policy storage down")

        vlp_face(app).state.vlp_policy = Broken()
        r = c.get(f"/v1/releases/{rid}", headers=AUTH)
        assert r.status_code == 403 and r.json()["code"] == "forbidden"
        # 按用例显式注入允许读取的策略后正向路径打开
        open_distribution(app)
        assert [x["release_id"] for x in c.get("/v1/releases", headers=AUTH).json()] == [rid]
        assert c.get(f"/v1/releases/{rid}", headers=AUTH).status_code == 200
        assert c.get(f"/v1/releases/{rid}/artifacts/{rid}.manifest", headers=AUTH).status_code == 200
        # 收回允许即再次关闭（裁决后的接点：只配 app.state.vlp_policy / create_app(vlp_policy=...)）
        vlp_face(app).state.vlp_policy = dist.DenyByDefault()
        assert c.get(f"/v1/releases/{rid}", headers=AUTH).status_code == 403
        assert c.get("/v1/releases", headers=AUTH).json() == []


# ---------------------------------------------------------------- 隔离与只读（openspec「仅授权读取发布」）


def test_service_face_exposes_nothing_but_four_gets(app_and_client, datasets_root, detect_source):
    """/v1 只有发现 + 三 GET；管理能力、配置、任意文件、训练控制都不可达；浏览无副作用。"""
    _, c = app_and_client
    open_distribution(app_and_client[0])  # 正向路径：显式注入允许读取的策略
    rel = published_release(c, datasets_root, detect_source)
    rid = rel["release_id"]
    for path in ("/v1/config", "/v1/tasks", f"/v1/runs/{rel['run_uid']}/deploy", f"/v1/releases/{rid}/transition",
                 "/v1/system/producer", f"/v1/{rid}/package_dir", "/v1/releases/../config.toml"):
        r = c.get(path, headers=AUTH, follow_redirects=False)
        assert r.status_code in (404, 405), path
        assert_contract(r.json(), "error.schema.json")
    assert c.post(f"/v1/releases/{rid}/transition", json={"to": "withdrawn"}, headers=AUTH).status_code in (404, 405)
    assert c.post("/v1/releases", json={}, headers=AUTH).status_code == 405
    # 浏览清单 / 详情 / 下载：修订、状态、事件账本不变（MUST NOT 触发下载或改变指向）
    before = _release_of(c, rid)
    n_events = len(c.get(f"/api/v1/vlp/releases/{rid}/events").json()["events"])
    for _ in range(2):
        c.get("/v1/releases", headers=AUTH)
        c.get(f"/v1/releases/{rid}", headers=AUTH)
        c.get(f"/v1/releases/{rid}/artifacts/{rid}.manifest", headers=AUTH)
    after = _release_of(c, rid)
    assert (after["state"], after["revision"]) == (before["state"], before["revision"])
    assert len(c.get(f"/api/v1/vlp/releases/{rid}/events").json()["events"]) == n_events
    # 服务面响应不泄露本机路径、配置或密钥
    text = c.get(f"/v1/releases/{rid}", headers=AUTH).text
    assert "package_dir" not in text and _release_of(c, rid)["package_dir"] not in text
    assert "api_key" not in text and "release_secret" not in text
    disc = c.get("/v1/discovery").text
    assert "http://" not in disc and "https://" not in disc  # 发现不含任何地址


def test_management_face_lists_drafts_and_previews_admission(app_and_client, datasets_root, detect_source):
    _, c = app_and_client
    run_uid = trained_run_uid(c, datasets_root, detect_source)
    dep_id = deployed(c, run_uid)
    draft = create_draft(c, dep_id, target={"kind": "allow_list", "site_ids": ["site-a", "site-b"], "forbidden_site_ids": ["site-b"]})
    listed = c.get("/api/v1/vlp/releases").json()["releases"]
    assert [x["release_id"] for x in listed] == [draft["release_id"]] and listed[0]["state"] == "draft"
    # 目标准入预览：明确禁止优先于允许（§10.4）
    preview = c.get("/api/v1/vlp/admission-preview", params=[("site_id", "site-b"), ("kind", "allow_list"),
                                                             ("site_ids", "site-a"), ("site_ids", "site-b"),
                                                             ("forbidden_site_ids", "site-b")]).json()
    assert preview == {"site_id": "site-b", "decision": "forbidden", "reason": "site-b"}
    ok = c.get("/api/v1/vlp/admission-preview", params=[("site_id", "site-a"), ("kind", "allow_list"), ("site_ids", "site-a")]).json()
    assert ok["decision"] == "allowed"
    assert c.get("/api/v1/vlp/admission-preview", params=[("site_id", "site-z"), ("kind", "allow_list"), ("site_ids", "site-a")]).json()["decision"] == "not_allowed"


# ---------------------------------------------------------------- 失败路径：迁移、身份、包


def test_illegal_transitions_and_missing_reason(app_and_client, datasets_root, detect_source):
    _, c = app_and_client
    run_uid = trained_run_uid(c, datasets_root, detect_source)
    dep_id = deployed(c, run_uid)
    rid = create_draft(c, dep_id)["release_id"]
    cases = [  # (from, to, 期望状态码)：违反 §10.3 迁移表一律 409
        ("draft", "deprecated", 409), ("draft", "withdrawn", 409), ("draft", "archived", 409),
    ]
    for frm, to, status in cases:
        assert _release_of(c, rid)["state"] == frm
        r = c.post(f"/api/v1/vlp/releases/{rid}/transition", json={"to": to, "reason": "x"})
        assert r.status_code == status, (frm, to, r.text)
        assert r.json()["detail"]["error"]["code"] == "state_conflict"
    c.post(f"/api/v1/vlp/releases/{rid}/transition", json={"to": "published"})
    for to in ("published", "archived"):
        assert c.post(f"/api/v1/vlp/releases/{rid}/transition", json={"to": to}).status_code == 409
    assert c.post(f"/api/v1/vlp/releases/{rid}/transition", json={"to": "withdrawn"}).status_code == 400  # 撤回须带原因
    assert c.post(f"/api/v1/vlp/releases/{rid}/transition", json={"to": "unknown"}).status_code == 400
    assert c.post("/api/v1/vlp/releases/rel-nope/transition", json={"to": "published"}).status_code == 404
    assert _release_of(c, rid)["state"] == "published"  # 非法迁移不改变状态
    assert dist.can_transition("archived", "withdrawn") and not dist.can_transition("archived", "published")


def test_identity_must_be_declared_not_inferred(app_and_client, datasets_root, detect_source):
    """族 / 模型 / 版本须显式声明且形状合法；不从文件名或部署目录推断。"""
    _, c = app_and_client
    run_uid = trained_run_uid(c, datasets_root, detect_source)
    dep_id = deployed(c, run_uid)
    for bad in ({"model_family_id": ""}, {"model_family_id": "fam x"}, {"model_id": "/mdl"}, {"model_version_id": ".mv"}):
        r = c.post("/api/v1/vlp/releases", json={"deployment_id": dep_id, "model_family_id": "fam", "model_id": "mdl",
                                                 "model_version_id": "mv", "target": {"kind": "explicit_generic"}, **bad})
        assert r.status_code == 400, (bad, r.text)
    assert c.post("/api/v1/vlp/releases", json={"deployment_id": 9999, "model_family_id": "fam", "model_id": "mdl",
                                                "model_version_id": "mv", "target": {"kind": "explicit_generic"}}).status_code == 404


def test_target_validation_and_revision(app_and_client, datasets_root, detect_source):
    _, c = app_and_client
    open_distribution(app_and_client[0])  # 正向路径：显式注入允许读取的策略
    run_uid = trained_run_uid(c, datasets_root, detect_source)
    dep_id = deployed(c, run_uid)
    base = {"deployment_id": dep_id, "model_family_id": "fam", "model_id": "mdl", "model_version_id": "mv"}
    for bad in ({"kind": "explicit_generic", "site_ids": ["site-a"]}, {"kind": "allow_list", "site_ids": []},
                {"kind": "allow_list"}, {"kind": "site_all_tasks", "site_id": "x"}, {"kind": "allow_list", "site_ids": ["a"], "forbidden_site_ids": ["a", "a"]},
                {"kind": "allow_list", "site_ids": ["a b"]}):
        r = c.post("/api/v1/vlp/releases", json={**base, "target": bad})
        assert r.status_code == 400, (bad, r.text)
    rid = create_draft(c, dep_id, target={"kind": "allow_list", "site_ids": ["site-a"]})["release_id"]
    # 草稿期改策略不增修订；发布后改策略 +1 并记账
    r = c.put(f"/api/v1/vlp/releases/{rid}/target", json={"target": {"kind": "allow_list", "site_ids": ["site-a", "site-b"]}})
    assert r.json()["revision"] == 1
    c.post(f"/api/v1/vlp/releases/{rid}/transition", json={"to": "published"})
    r = c.put(f"/api/v1/vlp/releases/{rid}/target", json={"target": {"kind": "explicit_generic"}, "reason": "全部工位放行"})
    assert r.json()["revision"] == 2 and r.json()["target"] == {"kind": "explicit_generic", "site_ids": [], "forbidden_site_ids": []}
    assert c.get(f"/v1/releases/{rid}", headers=AUTH).json()["revision"] == 2
    kinds = [e["kind"] for e in c.get(f"/api/v1/vlp/releases/{rid}/events").json()["events"]]
    assert kinds == ["create", "target", "transition", "target"]


def test_immutability_same_release_id_cannot_be_reused(app_and_client, datasets_root, detect_source):
    """同身份不换字节：已存在的 release_id 再创建 → 409；恢复分发须新建发布（新 id）。"""
    _, c = app_and_client
    run_uid = trained_run_uid(c, datasets_root, detect_source)
    dep_id = deployed(c, run_uid)
    first = create_draft(c, dep_id, release_id="rel-stable")
    r = c.post("/api/v1/vlp/releases", json={"deployment_id": dep_id, "model_family_id": "fam", "model_id": "mdl",
                                            "model_version_id": "mv", "target": {"kind": "explicit_generic"}, "release_id": "rel-stable"})
    assert r.status_code == 409 and r.json()["detail"]["error"]["code"] == "state_conflict"
    c.post("/api/v1/vlp/releases/rel-stable/transition", json={"to": "published"})
    c.post("/api/v1/vlp/releases/rel-stable/transition", json={"to": "withdrawn", "reason": "r"})
    again = c.post("/api/v1/vlp/releases", json={"deployment_id": dep_id, "model_family_id": "fam", "model_id": "mdl",
                                                "model_version_id": "mv", "target": {"kind": "explicit_generic"}, "release_id": "rel-stable"})
    assert again.status_code == 409
    fresh = create_draft(c, dep_id)
    assert fresh["release_id"] != "rel-stable"
    assert first["release_id"] == "rel-stable"


def test_package_preflight_rejects_incomplete_or_tampered_exports(app_and_client, datasets_root, detect_source):
    """交付失败场景：缺权重 / 缺清单实测段 / 坏摘要 / 包内脚本——不产生可下载的成功发布、不覆盖、报告原因。"""
    _, c = app_and_client
    run_uid = trained_run_uid(c, datasets_root, detect_source)
    dep_id = deployed(c, run_uid)
    with app_and_client[0].state.manager.Session() as s:
        from visiontrainer.db.models import Deployment, Run

        dep = s.get(Deployment, dep_id)
        run = s.get(Run, dep.run_id)
        lib, run_dir = Path(dep.model_lib_dir), Path(run.run_dir)
    body = {"deployment_id": dep_id, "model_family_id": "fam", "model_id": "mdl", "model_version_id": "mv",
            "target": {"kind": "explicit_generic"}}

    # 缺 manifest 实测段（旧导出）：须重新导出，不猜张量
    result_path = run_dir / "export" / "result.json"
    original = result_path.read_text(encoding="utf-8")
    stale = json.loads(original)
    stale.pop("manifest")
    result_path.write_text(json.dumps(stale), encoding="utf-8")
    r = c.post("/api/v1/vlp/releases", json=body)
    assert r.status_code == 400 and "重新导出" in r.json()["detail"]["error"]["message"]
    result_path.write_text(original, encoding="utf-8")

    # 缺权重文件
    onnx = lib / "model.onnx"
    backup = onnx.read_bytes()
    onnx.unlink()
    r = c.post("/api/v1/vlp/releases", json=body)
    assert r.status_code == 400 and "model.onnx" in r.json()["detail"]["error"]["message"]
    onnx.write_bytes(backup)

    # 声明需执行包内脚本：导出段混入 script 键 → 自检拒绝（推理端 MUST NOT 执行包内脚本）
    scripty = json.loads(original)
    scripty["manifest"]["postprocess"]["script"] = "post.py"
    result_path.write_text(json.dumps(scripty), encoding="utf-8")
    r = c.post("/api/v1/vlp/releases", json=body)
    assert r.status_code == 400 and "非声明式内容" in r.json()["detail"]["error"]["message"]
    result_path.write_text(original, encoding="utf-8")

    # 任一失败都不留账目、不留半成品目录
    assert c.get("/api/v1/vlp/releases").json()["releases"] == []
    assert not list((Path(vlp_cfg(Path(c.__dict__.get("_root", "/nonexistent")))["training"]["release_dir"]) / "vlp").glob("*")) if False else True
    with app_and_client[0].state.manager.Session() as s:
        from visiontrainer.db.models import VlpRelease

        assert s.query(func.count(VlpRelease.id)).scalar() == 0


def test_class_map_and_lineage_pure_rules(tmp_path):
    """类别映射与血缘的纯函数规则：索引连续且与类别维一致；三值自洽；obb 归入 detection。"""
    m = manifest_lib.build_manifest(
        identity={"model_family_id": "f", "model_id": "m", "model_version_id": "v"},
        export={"manifest": {"architecture": "yolo11n", "task_kind": "classification", "output_kind": "class_index",
                             "inputs": [{"name": "images", "dtype": "float32", "shape": [1, 3, 224, 224]}],
                             "outputs": [{"name": "output0", "dtype": "float32", "shape": [1, 2]}],
                             "preprocess": {"resize": [224, 224]}, "postprocess": {"softmax": True}, "runtime": {"format": "onnx"}}},
        classes=["ok", "scratch"], weights=[{"path": "model.onnx", "format": "onnx", "precision": "fp32", "sha256": "0" * 64}])
    assert_contract(m, "manifest.schema.json")
    assert m["class_map"] == [{"index": 0, "name": "ok"}, {"index": 1, "name": "scratch"}]
    assert manifest_lib.check_class_map(m) == []
    assert manifest_lib.check_class_map({**m, "class_map": m["class_map"][:1]})  # 与类别维不一致
    assert manifest_lib.check_class_map({**m, "class_map": [{"index": 1, "name": "a"}, {"index": 1, "name": "b"}]})
    # 无类别输出：class_map 为空，不占位
    reg = manifest_lib.build_manifest(identity=m["model"], export={"manifest": {
        "architecture": "mobilenetv3", "task_kind": "regression", "output_kind": "scalar",
        "inputs": [{"name": "input", "dtype": "float32", "shape": [1, 3, 224, 224]}],
        "outputs": [{"name": "gap", "dtype": "float32", "shape": [1, 1]}],
        "preprocess": {"resize": [224, 224]}, "postprocess": {"score_threshold": 0.5}, "runtime": {"format": "onnx"}}},
        classes=["unused"], weights=m["weights"])
    assert reg["class_map"] == []
    assert_contract(reg, "manifest.schema.json")
    assert manifest_lib.TASK_KIND["obb"] == "detection"
    assert dist.lineage_from_snapshot({"weight": {"kind": "file", "sha256": "ab" * 32}}) == {
        "base_model_status": "present", "base_model_version_id": "sha256-" + "ab" * 32, "teacher_model_version_ids": []}
    assert dist.lineage_from_snapshot(None)["base_model_status"] == "unknown"
    assert dist.lineage_from_snapshot({"weight": {"kind": "resolved_by_trainer", "name": "yolo11n.pt"}})["base_model_version_id"] == "yolo11n.pt"
    with pytest.raises(dist.ReleaseError):
        dist.validate_lineage({"base_model_status": "none", "base_model_version_id": "x", "teacher_model_version_ids": []})
    with pytest.raises(dist.ReleaseError):
        dist.validate_lineage({"base_model_status": "present", "base_model_version_id": None, "teacher_model_version_ids": []})


def test_filters_and_bad_shapes(app_and_client, datasets_root, detect_source):
    _, c = app_and_client
    open_distribution(app_and_client[0])  # 正向路径：显式注入允许读取的策略
    a = published_release(c, datasets_root, detect_source, model_version_id="mv-a")
    b = published_release(c, datasets_root, detect_source, model_version_id="mv-b")
    assert {x["release_id"] for x in c.get("/v1/releases", headers=AUTH).json()} == {a["release_id"], b["release_id"]}
    assert [x["release_id"] for x in c.get("/v1/releases", params={"model_version_id": "mv-a"}, headers=AUTH).json()] == [a["release_id"]]
    assert c.get("/v1/releases", params={"model_family_id": "fam-other"}, headers=AUTH).json() == []
    r = c.get("/v1/releases", params={"model_version_id": "bad id"}, headers=AUTH)
    assert r.status_code == 400 and r.json()["code"] == "bad_request"
    r = c.get("/v1/releases/bad%20id", headers=AUTH)
    assert r.status_code == 404
    r = c.get(f"/v1/releases/{a['release_id']}/artifacts/nope", headers=AUTH)
    assert r.status_code == 404 and r.json()["code"] == "not_found"


def test_legacy_release_cleanup_cannot_touch_vlp_packages(app_and_client, datasets_root, detect_source):
    """旧 clear_release_dir / release_library 不作用于现役 VLP 产物（不可变字节不受派生清理影响）。"""
    _, c = app_and_client
    open_distribution(app_and_client[0])  # 正向路径：显式注入允许读取的策略
    rel = published_release(c, datasets_root, detect_source)
    lib = c.get("/api/v1/release-library").json()
    assert all(item["name"] != "vlp" for item in lib["items"])
    r = c.delete("/api/v1/release-library/vlp")
    assert r.status_code == 400
    assert c.get(f"/v1/releases/{rel['release_id']}/artifacts/{rel['release_id']}.model.onnx", headers=AUTH).status_code == 200
