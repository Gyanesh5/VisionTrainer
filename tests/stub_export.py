"""测试用 stub 导出器：模拟真实导出链路的产物与结果文件。

读取 payload → 生成假 model.onnx + config.yaml（按真实模板字段）+ result.json。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import yaml

payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
run_dir = Path(payload["run_dir"])
target = Path(payload["target_dir"])
target.mkdir(parents=True, exist_ok=True)

time.sleep(0.3)  # 模拟导出耗时

(target / "model.onnx").write_bytes(b"ONNX-STUB" + b"\x00" * 64)
from visiontrainer.training.export_entry import desktop_type  # 与真实导出器同规则（04 号票）

config = {
    "type": desktop_type(payload.get("base_model", ""), payload.get("task_type", "detect")),
    "name": payload["name"],
    "provider": "VisionTrainer",
    "display_name": payload["display_name"],
    "model_path": "model.onnx",
    "iou_threshold": payload.get("iou", 0.45),
    "conf_threshold": payload.get("conf", 0.25),
    "classes": payload["classes"],
}
(target / "config.yaml").write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
                                    encoding="utf-8")

verified = payload.get("verify_image") is not None
# VLP 清单实测段（与真实导出器 export_entry.manifest_hints 同形；stub 不读 ONNX，按任务类型给固定张量）
from visiontrainer.training.export_entry import family_slug  # noqa: E402

task_type = payload.get("task_type", "detect")
nc = len(payload.get("classes") or [])
is_cls = task_type == "classify"
manifest = {
    "architecture": family_slug(payload.get("base_model", "")),
    "task_kind": {"detect": "detection", "segment": "segmentation", "obb": "detection", "pose": "keypoint",
                  "classify": "classification"}.get(task_type, "detection"),
    "output_kind": "class_index" if is_cls else "boxes",
    "precision": "fp32",
    "inputs": [{"name": "images", "dtype": "float32", "shape": [1, 3, 640, 640]}],
    "outputs": ([{"name": "output0", "dtype": "float32", "shape": [1, max(nc, 1)]}] if is_cls
                else [{"name": "output0", "dtype": "float32", "shape": [1, 4 + max(nc, 1), 8400]}]),
    "preprocess": {"resize": [640, 640], "color_order": "rgb",
                   "normalize": {"mean": [0.0, 0.0, 0.0], "std": [255.0, 255.0, 255.0]},
                   "hwc_to_chw": True, "letterbox": not is_cls},
    "postprocess": ({"softmax": True} if is_cls else
                    {"nms": {"iou_threshold": payload.get("iou", 0.45),
                             "score_threshold": payload.get("conf", 0.25), "max_detections": 300}}),
    "runtime": {"format": "onnx", "opset": 13},
}
result = {
    "status": "done",
    "onnx_path": str(target / "model.onnx"),
    "model_lib_dir": str(target),
    "config": config,
    "manifest": manifest,
    "verification": ({"verified": True, "pt_boxes": 2, "onnx_boxes": 2}
                     if verified else {"verified": False, "detail": "无验证图片"}),
}
(run_dir / "export").mkdir(parents=True, exist_ok=True)
(run_dir / "export" / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                                encoding="utf-8")
