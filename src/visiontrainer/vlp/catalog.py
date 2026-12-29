"""目录消费端纯函数（spec §6、§10.1、§10.2；契约 observation / prediction / resource schema）。

与 vrtoolkit ``kit/catalog.py`` 对照（行为参照，非实现）：训练端从推理端读到的目录页与观测详情，
须经本模块的几条规则才成为可检索索引。

- **身份幂等**（§6.1 / §6.2）：索引以（来源实例, observation_id）为键——重放页、重叠页、两站同名
  任务、相机重启复用帧号都不产生第二条记录；不同来源即使字节相同也各自保留。
- **逐拍可回溯**（§6.3）：``trace()`` 把一张裁剪图还原为「父图 → 区域 → 该拍预测」；整轮判定单独
  取得，不混入任何拍的预测；历史记录缺逐拍时保持缺失，不伪造。
- **坐标方向**（§10.2）：区域变换固定「裁剪 → 父图」，``Trace.to_parent`` 是唯一入口，含缩放。
- **不自动成标签**（§6.4 / §10.1）：``auto_labels()`` 对任何观测恒返回空——四种预测状态都读得到
  图片，没有一种会产生人工标签；成功零检出不是负样本。
- **反馈只读归并**（§6.5 / §8.5）：按 feedback_id 只保留最大修订；归并不触碰 captures。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class CatalogError(Exception):
    """无法回溯或归并；``code`` 取公共错误码的词（not_found / bad_request），仅本地使用。"""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


PREDICTION_STATES = frozenset({"not_run", "failed", "no_detection", "pending", "ok"})
KIND_FULL, KIND_CROP, KIND_THUMB = "full", "crop", "thumbnail"


def _key(instance_id: str, observation_id: str) -> tuple[str, str]:
    return (instance_id, observation_id)


def build_index(pages: list[dict[str, Any]], *, instance_id: str) -> dict[tuple[str, str], dict[str, Any]]:
    """把若干页合并为索引：按（实例, observation_id）幂等去重；后到的同标识记录覆盖先到的。"""
    index: dict[tuple[str, str], dict[str, Any]] = {}
    for page in pages:
        for item in page.get("items") or ():
            index[_key(instance_id, item["observation_id"])] = item
    return index


def merge_indexes(indexes: list[dict[tuple[str, str], dict[str, Any]]]) -> dict[tuple[str, str], dict[str, Any]]:
    """合并多个来源的索引：键含实例，不同来源的同名观测互不覆盖。"""
    merged: dict[tuple[str, str], dict[str, Any]] = {}
    for idx in indexes:
        merged.update(idx)
    return merged


def _resources_by_id(obs: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {r["resource_id"]: r for r in obs.get("resources") or ()}


def resources_of_kind(obs: dict[str, Any], kind: str) -> list[dict[str, Any]]:
    return [r for r in obs.get("resources") or () if r.get("kind") == kind]


def captures(obs: dict[str, Any]) -> list[dict[str, Any]]:
    """逐拍留痕；``per_capture=missing`` 时为空（MUST NOT 用整轮判定填充）。"""
    return list(obs.get("captures") or ()) if obs.get("per_capture") == "recorded" else []


def final_decision(obs: dict[str, Any]) -> dict[str, Any] | None:
    """整轮最终判定，单独取得（§6.3）。"""
    return obs.get("final_decision")


@dataclass(frozen=True)
class Trace:
    """裁剪图 → 父图 → 区域 → 该拍预测的回溯结果。"""

    crop: dict[str, Any]
    parent: dict[str, Any]
    region: dict[str, Any]
    capture: dict[str, Any] | None
    predictions: tuple[dict[str, Any], ...]

    def to_parent(self, point: tuple[float, float]) -> tuple[float, float]:
        """裁剪图像素 (u, v) → 父图像素 (x + u·W/w, y + v·H/h)，含缩放（契约 resource.schema.json crop_region）。"""
        x, y, w, h = self.region["x"], self.region["y"], self.region["width"], self.region["height"]
        cw, ch = self.crop["width"], self.crop["height"]
        return (x + point[0] * w / cw, y + point[1] * h / ch)


def trace(obs: dict[str, Any], resource_id: str) -> Trace:
    """回溯一张裁剪图（§6.3 / §10.2）。父图不在本观测资源内（范围外或未留痕）按 not_found。"""
    res = _resources_by_id(obs)
    crop = res.get(resource_id)
    if crop is None or crop.get("kind") != KIND_CROP:
        raise CatalogError("not_found", f"观测 {obs.get('observation_id')} 无裁剪图 {resource_id}")
    parent_id = crop.get("parent_resource_id")
    region = crop.get("crop_region")
    parent = res.get(parent_id) if parent_id else None
    if parent is None or not region:
        raise CatalogError("not_found", f"裁剪图 {resource_id} 缺父图或区域（派生关系不完整）")
    cap_id = crop.get("capture_id")
    cap = next((c for c in captures(obs) if c.get("capture_id") == cap_id), None)
    preds = tuple(p for p in (cap or {}).get("predictions") or ()
                  if p.get("input_resource_id") in ((cap or {}).get("input_resource_ids") or []))
    return Trace(crop=crop, parent=parent, region=region, capture=cap, predictions=preds)


def prediction_statuses(obs: dict[str, Any]) -> set[str]:
    out: set[str] = set()
    for cap in captures(obs):
        for p in cap.get("predictions") or ():
            out.add(p.get("status", ""))
    return out


def readable_images(obs: dict[str, Any]) -> list[dict[str, Any]]:
    """任一预测状态下都可无标签读取的图片：资源清单原样透出，不按预测状态过滤（§6.4 / §10.1）。"""
    return list(obs.get("resources") or ())


def auto_labels(obs: dict[str, Any]) -> list[dict[str, Any]]:
    """恒空：预测不自动成标签，成功零检出不是人工确认的负样本。"""
    return []


def _ownership_reason(obs: dict[str, Any], fb: dict[str, Any]) -> str | None:
    if fb.get("task_id") != obs.get("task_id"):
        return "task_mismatch"
    if fb.get("observation_id") != obs.get("observation_id"):
        return "observation_mismatch"
    return None


def merge_feedback_report(obs: dict[str, Any], feedback: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    """把一条反馈并入观测的 feedback 列表（只保留最大修订），返回 (新观测, 拒绝原因或 None)。

    归并不触碰 captures / predictions（反馈 MUST NOT 修改现场预测，§6.5）。
    """
    reason = _ownership_reason(obs, feedback)
    if reason:
        return obs, reason
    fid = feedback["feedback_id"]
    existing = list(obs.get("feedback") or ())
    prior = next((f for f in existing if f.get("feedback_id") == fid), None)
    if prior is None or feedback["revision"] >= prior["revision"]:
        existing = [f for f in existing if f.get("feedback_id") != fid] + [feedback]  # 只保留最大修订
    out = {**obs, "feedback": existing}
    return out, None
