"""分发服务面（契约 ``openapi/distribution.yaml`` + ``schemas/release.schema.json``；spec §9 / §10.3 / §10.4）。

训练端是分发能力的服务方：提供发布清单、稳定发布标识、模型身份与版本、发布详情，并**仅为可下载
状态**提供模型包。与 vrtoolkit ``kit/distribution.py`` 的 ``ReleaseStore`` / ``ReleaseCatalog`` 对照：

- **发布不漂移**（§9.1）：以 release_id 定位；同一模型版本多次发布各有独立 release_id，详情与下载
  指向选定版本，不因新发布而漂移。浏览清单与详情 MUST NOT 触发下载或改变推理端生产任务指向——
  本模块的读路径没有任何写操作。
- **地址与字节绑定**（§9.5 / §10.3）：权重与清单不可原位替换；同一 release_id 换字节 → 拒绝
  （``immutable_artifact``），恢复分发须创建新发布。
- **可下载状态受控**（§10.3）：published / deprecated 提供权重；draft 不对外可见；withdrawn /
  archived 之后下载以 410 报告，但身份、摘要、状态与撤回事实仍可查。
- **状态迁移**（§10.3）：draft→published；published→deprecated / withdrawn；deprecated→withdrawn /
  archived；withdrawn→archived；archived→withdrawn（归档后发现问题的追加撤回）。恢复分发 MUST 新建发布。
- **缺失明示**（§9.1 / §9.5）：evaluation / training_source 缺失以 null 表达；基线 present / none /
  unknown 三值分开，不用哨兵字符串。

**未决项**（spec §4.3「反向分发身份」）：推理端以何种身份读训练端、范围如何表达尚未裁决。本模块以
``DistributionPolicy`` 为接入点，**缺省关闭**（``DenyByDefault``）：策略缺失、不可用或未明确允许时三个分发
端点一律 403，仅已认证不足以开放分发。裁决后实现策略并注入即可，不改端点形状。凭据形式同样未决：认证由
``auth.Authenticator`` 承担，缺省 fail-closed。
"""

from __future__ import annotations

import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..db.models import Deployment, Run, Task, VlpRelease, VlpReleaseEvent
from . import manifest as manifest_lib
from .errors import VlpError

STATES = ("draft", "published", "deprecated", "withdrawn", "archived")
DOWNLOADABLE = frozenset({"published", "deprecated"})
# 发布状态迁移表（spec §10.3）：from → 允许的 to 集合
TRANSITIONS: dict[str, frozenset[str]] = {
    "draft": frozenset({"published"}),
    "published": frozenset({"deprecated", "withdrawn"}),
    "deprecated": frozenset({"withdrawn", "archived"}),
    "withdrawn": frozenset({"archived"}),
    # 归档后发现问题仍可追加撤回标记；恢复分发 MUST 创建新发布，不得回到 published
    "archived": frozenset({"withdrawn"}),
}


class ReleaseError(Exception):
    """发布账本操作被拒；``code`` 为本仓管理面语义码（非 VLP 公共错误码）。"""

    def __init__(self, code: str, message: str, status: int = 409) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status


def can_transition(frm: str, to: str) -> bool:
    return to in TRANSITIONS.get(frm, frozenset())


# ---------------------------------------------------------------- 身份与校验


def is_valid_id(value: Any) -> bool:
    return manifest_lib.is_id(value)


def validate_target(target: Any) -> dict[str, Any]:
    """目标准入（§10.4）：explicit_generic 时 site_ids 为空；allow_list 时非空；禁止优先由消费方判定。"""
    if not isinstance(target, dict):
        raise ReleaseError("invalid_args", "target 须为对象", 400)
    kind = target.get("kind")
    site_ids, forbidden = target.get("site_ids", []), target.get("forbidden_site_ids", [])
    if not isinstance(site_ids, list) or not isinstance(forbidden, list):
        raise ReleaseError("invalid_args", "target.site_ids / forbidden_site_ids 须为数组", 400)
    if not all(is_valid_id(s) for s in site_ids + forbidden):
        raise ReleaseError("invalid_args", "工位实例标识不合规", 400)
    if len(set(site_ids)) != len(site_ids) or len(set(forbidden)) != len(forbidden):
        raise ReleaseError("invalid_args", "工位清单不得重复", 400)
    if kind == "explicit_generic":
        if site_ids:
            raise ReleaseError("invalid_args", "explicit_generic 的 site_ids 须为空", 400)
        return {"kind": "explicit_generic", "site_ids": [], "forbidden_site_ids": list(forbidden)}
    if kind == "allow_list":
        if not site_ids:
            raise ReleaseError("invalid_args", "allow_list 的 site_ids 须非空", 400)
        return {"kind": "allow_list", "site_ids": list(site_ids), "forbidden_site_ids": list(forbidden)}
    raise ReleaseError("invalid_args", "target.kind 须为 explicit_generic 或 allow_list", 400)


def validate_lineage(lineage: Any) -> dict[str, Any]:
    """血缘三值自洽：present → 字符串；none / unknown → null（契约 lineage allOf）。"""
    if not isinstance(lineage, dict):
        raise ReleaseError("invalid_args", "lineage 须为对象", 400)
    status = lineage.get("base_model_status")
    base = lineage.get("base_model_version_id")
    teachers = lineage.get("teacher_model_version_ids", [])
    if status not in ("present", "none", "unknown"):
        raise ReleaseError("invalid_args", "base_model_status 须为 present / none / unknown", 400)
    if status == "present":
        if not is_valid_id(base):
            raise ReleaseError("invalid_args", "base_model_status=present 时须给出合法 base_model_version_id", 400)
    elif base is not None:
        raise ReleaseError("invalid_args", f"base_model_status={status} 时 base_model_version_id 须为 null", 400)
    if not isinstance(teachers, list) or not all(is_valid_id(t) for t in teachers):
        raise ReleaseError("invalid_args", "teacher_model_version_ids 须为合法标识数组", 400)
    return {"base_model_status": status, "base_model_version_id": base if status == "present" else None,
            "teacher_model_version_ids": list(dict.fromkeys(teachers))}


def new_release_id() -> str:
    return f"rel-{uuid.uuid4().hex[:12]}"


def lineage_from_snapshot(snapshot: dict | None) -> dict[str, Any]:
    """由运行快照 weight 段推出 VLP 血缘（ADR 0018 冻结口径 → VLP 三值）。

    - 本地文件起训（kind=file，含 sha256）→ present，基线身份 = 权重内容 ``sha256-<hex>``（与各发布
      产物摘要同算法同编码，推理端可据此与另一发布的产物对上）；
    - 官方预训练名（resolved_by_trainer）→ present，基线身份 = 快照记录的官方名（如 yolo11n.pt）；
    - 无快照 / 无 weight 段 → unknown（基线信息缺失，MUST NOT 伪造无父版本）。
    ``none``（明确从零训练）本平台 YOLO 链路不会自动产生，留待显式声明。
    """
    weight = (snapshot or {}).get("weight")
    if not isinstance(weight, dict):
        return {"base_model_status": "unknown", "base_model_version_id": None, "teacher_model_version_ids": []}
    if weight.get("kind") == "file" and weight.get("sha256"):
        return {"base_model_status": "present", "base_model_version_id": f"sha256-{weight['sha256']}",
                "teacher_model_version_ids": []}
    if weight.get("kind") == "resolved_by_trainer" and weight.get("name"):
        return {"base_model_status": "present", "base_model_version_id": str(weight["name"]),
                "teacher_model_version_ids": []}
    return {"base_model_status": "unknown", "base_model_version_id": None, "teacher_model_version_ids": []}


# ---------------------------------------------------------------- 策略（未决项接入点）


class DistributionPolicy:
    """分发面按调用方的范围判定——spec §4.3「反向分发身份」未决，**缺省关闭**。

    协调者 2026-12-30 裁决：仅已认证不足以开放分发；策略缺失、不可用或未明确允许时三个分发端点一律
    拒绝（403 forbidden）。裁决后实现本类并在 ``create_app(..., vlp_policy=...)`` 注入即可——端点形状与
    认证接点不变，独立契约实现不受影响。
    """

    def allows(self, caller: str, release: "VlpRelease") -> bool:
        return False


class DenyByDefault(DistributionPolicy):
    """缺省策略：任何调用方都不允许读取任何发布（显式允许前分发面保持关闭）。"""

    def allows(self, caller: str, release: "VlpRelease") -> bool:
        return False


# ---------------------------------------------------------------- 账本操作


def _artifact_id(release_id: str, suffix: str) -> str:
    return f"{release_id}.{suffix}"


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def create_draft(session, *, deployment_id: int, model_family_id: str, model_id: str, model_version_id: str,
                 target: dict, evaluation: str | None = None, training_source: str | None = None,
                 release_id: str | None = None, actor: str | None = None,
                 package_root: Path | None = None) -> VlpRelease:
    """由一次导出部署创建草稿发布：复制导出产物为不可变包、生成 manifest.yaml、自检后入账。

    草稿不对外可见；须经 ``transition(..., to="published")`` 才进入清单。任一校验失败不落任何记录、
    不覆盖既有发布（openspec「交付失败」场景）。
    """
    import json

    from ..training.service import _dataset_meta_of_task, _model_class_order, _snapshot_classes_of
    from ..training.snapshot import load_snapshot

    dep = session.get(Deployment, deployment_id)
    if dep is None:
        raise ReleaseError("not_found", f"部署记录不存在：{deployment_id}", 404)
    run = session.get(Run, dep.run_id)
    if run is None or not run.run_dir:
        raise ReleaseError("not_found", "部署所属 Run 不存在或无产物目录", 404)
    for name, value in (("model_family_id", model_family_id), ("model_id", model_id), ("model_version_id", model_version_id)):
        if not is_valid_id(value):
            raise ReleaseError("invalid_args", f"{name} 不合规：{value!r}（须显式声明，不从文件名推断）", 400)
    if release_id is not None and not is_valid_id(release_id):
        raise ReleaseError("invalid_args", f"release_id 不合规：{release_id!r}", 400)
    if evaluation is not None and (not isinstance(evaluation, str) or not evaluation.strip()):
        raise ReleaseError("invalid_args", "evaluation 须为非空字符串或 null", 400)
    if training_source is not None and (not isinstance(training_source, str) or not training_source.strip()):
        raise ReleaseError("invalid_args", "training_source 须为非空字符串或 null", 400)
    target = validate_target(target)

    src_dir = Path(dep.model_lib_dir)
    result_path = Path(run.run_dir) / "export" / "result.json"
    if not result_path.is_file():
        raise ReleaseError("invalid_args", "导出结果缺失（export/result.json）：请重新导出后再发布", 400)
    export = json.loads(result_path.read_text(encoding="utf-8"))
    onnx_src = src_dir / "model.onnx"
    if not onnx_src.is_file():
        raise ReleaseError("invalid_args", f"导出产物缺 model.onnx：{src_dir}", 400)

    rid = release_id or new_release_id()
    if session.query(VlpRelease).filter(VlpRelease.release_id == rid).first() is not None:
        raise ReleaseError("state_conflict", f"发布标识已存在：{rid}（权重与清单不可原位替换，须新建发布）", 409)

    task = session.get(Task, run.task_id)
    task_type = _dataset_meta_of_task(task).get("task_type", "detect") if task is not None else "detect"
    classes = _model_class_order(task_type, _snapshot_classes_of(run) or [])
    # 类别型输出才有类别映射；无类别输出 MUST NOT 要求占位类别
    hints = export.get("manifest") or {}
    class_typed = hints.get("output_kind") in manifest_lib.CLASS_TYPED_KINDS
    weights = [{"path": "model.onnx", "format": "onnx", "precision": hints.get("precision") or "fp32",
                "sha256": manifest_lib.sha256_file(onnx_src)}]
    try:
        manifest = manifest_lib.build_manifest(
            identity={"model_family_id": model_family_id, "model_id": model_id, "model_version_id": model_version_id},
            export=export, classes=classes if class_typed else [], weights=weights)
    except ValueError as exc:
        raise ReleaseError("invalid_args", str(exc), 400) from exc

    package_dir = (package_root or _default_package_root()) / rid
    if package_dir.exists():
        raise ReleaseError("state_conflict", f"发布包目录已存在：{package_dir}", 409)
    package_dir.mkdir(parents=True)
    try:
        shutil.copy2(onnx_src, package_dir / "model.onnx")
        (package_dir / "manifest.yaml").write_text(manifest_lib.dump_manifest_yaml(manifest), encoding="utf-8")
        problems = manifest_lib.validate_package(package_dir, manifest)
        if problems:
            raise ReleaseError("package_invalid", "模型包自检未通过：" + "；".join(problems), 400)
        manifest_sha = manifest_lib.sha256_file(package_dir / "manifest.yaml")
        artifacts = [
            {"artifact_id": _artifact_id(rid, "manifest"), "kind": "manifest", "path": "manifest.yaml",
             "format": "yaml", "precision": "none", "sha256": manifest_sha,
             "size_bytes": (package_dir / "manifest.yaml").stat().st_size},
            {"artifact_id": _artifact_id(rid, "model.onnx"), "kind": "weights", "path": "model.onnx",
             "format": "onnx", "precision": weights[0]["precision"], "sha256": weights[0]["sha256"],
             "size_bytes": onnx_src.stat().st_size},
        ]
        record = VlpRelease(
            release_id=rid, model_family_id=model_family_id, model_id=model_id, model_version_id=model_version_id,
            run_id=run.id, run_uid=run.uid, deployment_id=deployment_id, state="draft", revision=1,
            package_dir=str(package_dir), artifacts=artifacts,
            lineage=lineage_from_snapshot(load_snapshot(run.run_dir)), target=target,
            evaluation=evaluation, training_source=training_source,
        )
        session.add(record)
        session.add(VlpReleaseEvent(release_id=rid, revision=1, from_state=None, to_state="draft",
                                    kind="create", reason="由导出部署创建草稿", actor=actor))
        session.commit()
        return record
    except Exception:
        session.rollback()
        shutil.rmtree(package_dir, ignore_errors=True)
        raise


def _default_package_root() -> Path:
    from ..config import load_config

    cfg = load_config().get("training", {})
    return Path(cfg.get("release_dir", "~/visiontrainer/releases")).expanduser() / "vlp"


def transition(session, release_id: str, to: str, *, reason: str | None = None, actor: str | None = None,
               replaced_by_release_id: str | None = None) -> VlpRelease:
    """状态迁移（spec §10.3）。撤回须带原因；弃用可提示替代发布；迁移记入修订账本并 +1。"""
    if to not in STATES:
        raise ReleaseError("invalid_args", f"未知发布状态：{to!r}", 400)
    rec = session.query(VlpRelease).filter(VlpRelease.release_id == release_id).one_or_none()
    if rec is None:
        raise ReleaseError("not_found", f"发布不存在：{release_id}", 404)
    if not can_transition(rec.state, to):
        raise ReleaseError("state_conflict", f"发布状态不允许 {rec.state} → {to}", 409)
    if to == "withdrawn":
        if not (reason and reason.strip()):
            raise ReleaseError("invalid_args", "撤回须带原因（spec §10.3：可查原因；归档后追加撤回同样须带）", 400)
        rec.withdrawal = {"reason": reason.strip(), "withdrawn_at": _now_iso()}
    if to == "deprecated" and replaced_by_release_id:
        if not is_valid_id(replaced_by_release_id):
            raise ReleaseError("invalid_args", "replaced_by_release_id 不合规", 400)
        rec.replaced_by_release_id = replaced_by_release_id
    frm = rec.state
    rec.state = to
    # 草稿经人工发布：首次发布即修订 1（与契约示例一致）；其后每次状态 / 策略变化 +1
    if frm != "draft":
        rec.revision += 1
    session.add(VlpReleaseEvent(release_id=release_id, revision=rec.revision, from_state=frm, to_state=to,
                                kind="transition", reason=reason, actor=actor))
    session.commit()
    session.refresh(rec)
    return rec


def set_target(session, release_id: str, target: dict, *, actor: str | None = None, reason: str | None = None) -> VlpRelease:
    """修订目标准入（策略按修订变化，§10.3）。权重与清单不变；草稿期不增修订。"""
    rec = session.query(VlpRelease).filter(VlpRelease.release_id == release_id).one_or_none()
    if rec is None:
        raise ReleaseError("not_found", f"发布不存在：{release_id}", 404)
    if rec.state == "archived":
        raise ReleaseError("state_conflict", "已归档发布停止分发，不修订策略", 409)
    rec.target = validate_target(target)
    if rec.state != "draft":
        rec.revision += 1
    session.add(VlpReleaseEvent(release_id=release_id, revision=rec.revision, from_state=rec.state, to_state=rec.state,
                                kind="target", reason=reason or "修订目标准入", actor=actor))
    session.commit()
    session.refresh(rec)
    return rec


def get(session, release_id: str, *, include_draft: bool = False) -> VlpRelease | None:
    rec = session.query(VlpRelease).filter(VlpRelease.release_id == release_id).one_or_none()
    if rec is None or (rec.state == "draft" and not include_draft):
        return None
    return rec


def list_releases(session, *, model_family_id: str | None = None, model_version_id: str | None = None,
                  include_draft: bool = False) -> list[VlpRelease]:
    """浏览清单：只读；草稿不对外可见（§10.3）。"""
    q = session.query(VlpRelease)
    if not include_draft:
        q = q.filter(VlpRelease.state != "draft")
    if model_family_id:
        q = q.filter(VlpRelease.model_family_id == model_family_id)
    if model_version_id:
        q = q.filter(VlpRelease.model_version_id == model_version_id)
    return q.order_by(VlpRelease.id).all()


# ---------------------------------------------------------------- 视图（契约 release 形状）


def _https_base() -> str | None:
    """对外可达基址（仅 HTTPS）；未配置或非 HTTPS 则产物不带 url（消费方仍可按 artifact_id 经端点下载）。"""
    from ..config import load_config

    base = str(load_config().get("vlp", {}).get("public_base_url") or "").strip()
    if not base.lower().startswith("https://"):
        return None
    return base.rstrip("/")


def release_view(rec: VlpRelease, *, policy: DistributionPolicy | None = None, caller: str | None = None) -> dict[str, Any]:
    """把账目行投影为契约 release 形状：可下载状态才带 url；evaluation / training_source 缺失以 null 明示。"""
    base = _https_base()
    downloadable = rec.state in DOWNLOADABLE and not rec.cleared_at
    artifacts = []
    for a in rec.artifacts or ():
        art = {k: a[k] for k in ("artifact_id", "kind", "path", "format", "precision", "sha256", "size_bytes")}
        if downloadable and base:
            art["url"] = f"{base}/v1/releases/{rec.release_id}/artifacts/{a['artifact_id']}"
        artifacts.append(art)
    out: dict[str, Any] = {
        "release_id": rec.release_id,
        "model_family_id": rec.model_family_id,
        "model_id": rec.model_id,
        "model_version_id": rec.model_version_id,
        "revision": rec.revision,
        "state": rec.state,
        "created_at": rec.created_at.astimezone().isoformat(timespec="seconds") if rec.created_at else _now_iso(),
        "artifacts": artifacts,
        "evaluation": rec.evaluation if rec.evaluation else None,
        "training_source": rec.training_source if rec.training_source else None,
        "lineage": dict(rec.lineage or {}),
        "target": dict(rec.target or {}),
    }
    if rec.withdrawal:
        out["withdrawal"] = dict(rec.withdrawal)
    if rec.replaced_by_release_id:
        out["replaced_by_release_id"] = rec.replaced_by_release_id
    return out


def locate(rec: VlpRelease, artifact_id: str) -> dict[str, Any]:
    """按（来源, 发布, 产物）定位不可变字节；不存在按 not_found。"""
    for art in rec.artifacts or ():
        if art.get("artifact_id") == artifact_id:
            return art
    raise VlpError("not_found", f"发布 {rec.release_id} 无产物 {artifact_id}", request_id="", http_status=404)


def artifact_path(rec: VlpRelease, artifact: dict[str, Any]) -> Path:
    p = Path(rec.package_dir) / artifact["path"]
    root = Path(rec.package_dir).resolve()
    if not p.resolve().is_relative_to(root):
        raise VlpError("not_found", "产物路径越出发布包", request_id="", http_status=404)
    return p


MEDIA_TYPES = {"yaml": "application/yaml", "onnx": "application/octet-stream"}


def admit(target: dict[str, Any], site_id: str) -> tuple[str, str]:
    """目标准入（spec §10.4）：明确禁止优先于允许。返回 (判定, 原因)。供管理面预览与推理端对照。"""
    if site_id in (target.get("forbidden_site_ids") or ()):
        return ("forbidden", site_id)
    if target.get("kind") == "explicit_generic":
        return ("allowed", "")
    if site_id in (target.get("site_ids") or ()):
        return ("allowed", "")
    return ("not_allowed", site_id)
