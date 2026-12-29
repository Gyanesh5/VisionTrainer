"""声明式模型包清单（``manifest.yaml``；契约 ``schemas/manifest.schema.json``；spec §9.2 / §9.3）。

清单是运行信息的**单一来源**：模型身份与版本、任务、架构、输入输出、预处理与后处理、运行要求，以及
各权重的相对路径、格式、精度与校验值。类别型输出 MUST 给出与预测索引对应的类别映射，顺序以实际
模型为准（本仓 = 运行快照 ``format.class_map`` 的 id 序，ADR 0017：classify 为字母序）；无类别输出
MUST NOT 要求占位类别。MUST NOT 要求包内另有 labels / checksums / evaluation 文件。

形状知识分工：

- 张量 / 预后处理 / 运行要求由**导出子进程**实测后写入 ``export/result.json`` 的 ``manifest`` 段
  （``training/export_entry.py`` 在训练 venv 里读 ONNX 图）；平台零 cv2 / onnx 依赖，只转抄。
- 平台侧补身份、类别映射与权重摘要，并做**发布前自检**（``validate_package``）：身份、声明式边界
  （无脚本 / 无依赖安装）、权重字节摘要、类别映射（唯一且从 0 连续、与类别维一致）。任一问题即
  不产生可下载的发布（openspec「交付失败」场景）。
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import yaml

SCHEMA_VERSION = 1
# 平台任务类型 → 契约 task.kind。obb（旋转框检测）在契约枚举里没有对应值，按检测归入 detection
# （登记于 docs/vlp-deviations.md）。
TASK_KIND: dict[str, str] = {
    "detect": "detection", "segment": "segmentation", "obb": "detection",
    "pose": "keypoint", "classify": "classification",
}
# 类别型输出 kind：detect / segment / obb / pose 的首输出是框（含类别索引）；classify 是类别索引
CLASS_TYPED_KINDS = frozenset({"class_index", "class_probs", "boxes"})
# 非声明式内容：出现在 preprocess / postprocess / runtime 任一节即拒绝（推理端 MUST NOT 执行包内脚本）
FORBIDDEN_SECTION_KEYS = frozenset({"script", "scripts", "entrypoint", "pip", "requirements", "install", "shell", "cmd"})
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_WEIGHT_PATH = re.compile(r"^(?!/)(?!.*://)(?!\.\.).+$")


def is_id(value: Any) -> bool:
    return isinstance(value, str) and _ID.match(value) is not None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_class_map(manifest: dict[str, Any]) -> list[str]:
    """类别映射：索引唯一且从 0 连续；数量与类别型输出的类别维一致（JSON Schema 不表达的部分）。"""
    reasons: list[str] = []
    cm = manifest.get("class_map") or []
    indices = [item["index"] for item in cm]
    if len(set(indices)) != len(indices):
        reasons.append(f"class_map 索引重复：{indices}")
    if indices and sorted(indices) != list(range(len(indices))):
        reasons.append(f"class_map 索引须从 0 连续：{sorted(indices)}")
    for out in manifest.get("outputs") or ():
        if out.get("kind") in CLASS_TYPED_KINDS and out.get("kind") != "boxes":
            shape = out.get("shape") or []
            if shape and isinstance(shape[-1], int) and shape[-1] != len(cm):
                reasons.append(f"class_map 数量 {len(cm)} 与输出 {out.get('name')} 类别维 {shape[-1]} 不一致")
    return reasons


def validate_package(package_dir: Path, manifest: dict[str, Any]) -> list[str]:
    """发布前自检，列出全部已发现的问题（空列表 = 可发布）。

    顺序即优先级：身份 → 声明式边界 → 权重字节 → 类别映射。与 vrtoolkit ``kit/distribution.check_package``
    的服务端半边同口径：推理端下载后还会再校验一遍，这里保证训练端不发出注定被拒的包。
    """
    reasons: list[str] = []
    if manifest.get("schema_version") != SCHEMA_VERSION:
        reasons.append(f"schema_version 须为 {SCHEMA_VERSION}，实得 {manifest.get('schema_version')!r}")
    model = manifest.get("model") or {}
    for key in ("model_family_id", "model_id", "model_version_id"):
        if not is_id(model.get(key)):
            reasons.append(f"model.{key} 不合规：{model.get(key)!r}")
    for section in ("preprocess", "postprocess", "runtime"):
        hit = FORBIDDEN_SECTION_KEYS & set((manifest.get(section) or {}).keys())
        if hit:
            reasons.append(f"{section}: 含非声明式内容 {sorted(hit)}；推理端 MUST NOT 执行包内脚本或安装依赖")
    weights = manifest.get("weights") or ()
    if not weights:
        reasons.append("weights: 至少一个权重文件（spec §9.2）")
    for w in weights:
        path = str(w.get("path", ""))
        if not _WEIGHT_PATH.match(path):
            reasons.append(f"weights: 路径不合规（不得为地址 / 绝对路径 / 越出包目录）：{path!r}")
            continue
        target = package_dir / path
        if not target.is_file():
            reasons.append(f"weights: 缺权重文件 {path}")
            continue
        if not isinstance(w.get("sha256"), str) or not _SHA256.match(w["sha256"]):
            reasons.append(f"weights: {path} 的 sha256 不合规")
            continue
        actual = sha256_file(target)
        if actual != w["sha256"]:
            reasons.append(f"weights: {path} sha256 校验失败（期望 {w['sha256'][:12]}…，实得 {actual[:12]}…）")
    reasons.extend(check_class_map(manifest))
    return reasons


def build_manifest(*, identity: dict[str, str], export: dict[str, Any], classes: list[str],
                   weights: list[dict[str, Any]]) -> dict[str, Any]:
    """由导出结果（``result.json``）与类别表拼出清单。

    ``export`` 须含 ``manifest`` 段（``export_entry`` 写入：architecture / task_kind / tensors /
    preprocess / postprocess / runtime）；缺段的旧导出 → ``ValueError``（须重新导出，不猜张量形状）。
    """
    hints = export.get("manifest")
    if not isinstance(hints, dict):
        raise ValueError("导出结果缺 manifest 段（张量 / 预后处理声明须由导出子进程实测写入）：请重新导出")
    outputs = []
    for o in hints.get("outputs") or ():
        out = dict(o)
        if "kind" not in out:
            out["kind"] = hints.get("output_kind", "boxes" if hints.get("task_kind") != "classification" else "class_index")
        outputs.append(out)
    class_typed = any(o.get("kind") in CLASS_TYPED_KINDS for o in outputs)
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "model": dict(identity),
        "task": {"kind": hints["task_kind"]},
        "architecture": hints["architecture"],
        "inputs": list(hints.get("inputs") or []),
        "outputs": outputs,
        "preprocess": dict(hints.get("preprocess") or {}),
        "postprocess": dict(hints.get("postprocess") or {}),
        "runtime": dict(hints.get("runtime") or {}),
        "class_map": [{"index": i, "name": n} for i, n in enumerate(classes)] if class_typed else [],
        "weights": list(weights),
    }
    return manifest


def dump_manifest_yaml(manifest: dict[str, Any]) -> str:
    return yaml.safe_dump(manifest, allow_unicode=True, sort_keys=False)


def load_manifest(text: str) -> dict[str, Any]:
    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError("manifest.yaml 须为映射")
    return data
