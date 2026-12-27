"""只读迁移预览：盘点托管数据集根，产出映射清单与冲突清单（openspec redesign 3.1）。

design.md:56——「先以副本盘点托管数据集、类别表、标注、切分、运行和外部引用，生成可重复预览的
映射及冲突清单……源文件保持不变。」本测试用临时数据集根造旧托管目录形状，验证：
盘点全程只读（目录指纹零变动）、可重跑且结果一致、冲突分类正确、运行引用与外部引用被列出。
"""

from __future__ import annotations

import json
from pathlib import Path

from visiontrainer.datasets.inventory import Inventory, preview_migration


def _touch(p: Path, text: str = "x") -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def _make_root(tmp_path: Path) -> Path:
    """旧托管目录副本：两个托管集（一个完整、一个缺标注）+ 一个外部引用。"""
    root = tmp_path / "datasets"
    # 完整托管集
    a = root / "plate"
    _touch(a / "dataset.json", json.dumps({"name": "plate", "task_type": "detect"}))
    _touch(a / "classes.txt", "car\nperson\n")
    _touch(a / "source" / "c1.png", "png")
    _touch(a / "source" / "c1.json", json.dumps({"shapes": [{"label": "car"}]}))
    _touch(a / "splits" / "s1" / "split.json", json.dumps({"uid": "s1", "train": ["c1.png"]}))
    # 缺标注的托管集（图有、JSON 无）+ 类别表为空
    b = root / "crack"
    _touch(b / "dataset.json", json.dumps({"name": "crack", "task_type": "detect"}))
    _touch(b / "classes.txt", "")
    _touch(b / "source" / "k1.png", "png")
    # 外部引用
    _touch(root / ".external" / "legacy.json", json.dumps({"name": "legacy", "path": "/elsewhere/legacy"}))
    # 派生缓存 / 导出 / 回收区：盘点应跳过
    _touch(a / "derived" / "yolo" / "derived.json", "{}")
    _touch(a / "exports" / "e.txt", "x")
    _touch(a / "_delete_" / "old.png", "png")
    return root


def _fingerprint(root: Path) -> dict:
    return {str(p.relative_to(root)): (p.stat().st_mtime_ns, p.stat().st_size)
            for p in root.rglob("*") if p.is_file()}


def test_preview_is_read_only_and_repeatable(tmp_path):
    root = _make_root(tmp_path)
    before = _fingerprint(root)
    inv1 = preview_migration(root)
    assert _fingerprint(root) == before, "盘点不得写源目录"
    inv2 = preview_migration(root)
    assert inv1 == inv2, "可重跑：两次预览结果一致"
    assert inv1.root == root


def test_preview_lists_managed_external_and_runs(tmp_path):
    root = _make_root(tmp_path)
    inv = preview_migration(root)
    assert [d.name for d in inv.managed] == ["crack", "plate"]  # 名字排序，稳定
    plate = next(d for d in inv.managed if d.name == "plate")
    assert plate.task_type == "detect"
    assert plate.classes == ("car", "person")
    assert plate.images == 1 and plate.annotations == 1
    assert [s.uid for s in plate.splits] == ["s1"]
    assert [e.name for e in inv.external] == ["legacy"]
    # 派生缓存 / 导出 / 回收区不进盘点
    assert all("derived" not in str(p) for d in inv.managed for p in d.files)


def test_preview_conflicts_missing_annotations_empty_classes_bad_json(tmp_path):
    root = _make_root(tmp_path)
    # 再加一个类别行带空白的（顺序/空白冲突）+ 坏 JSON
    c = root / "messy"
    _touch(c / "dataset.json", json.dumps({"name": "messy", "task_type": "detect"}))
    _touch(c / "classes.txt", "car\n car \n\n")
    _touch(c / "source" / "m.png", "png")
    _touch(c / "source" / "m.json", "{broken")
    inv = preview_migration(root)
    kinds = {(c.dataset, c.kind, c.detail) for c in inv.conflicts}
    assert ("crack", "missing_annotation", "k1.png") in kinds
    assert ("crack", "empty_classes", "") in kinds
    assert ("messy", "class_whitespace", " car ") in kinds
    assert ("messy", "class_blank_line", "") in kinds
    assert ("messy", "unreadable_annotation", "m.json") in kinds
    # 完整集零冲突
    assert not [c for c in inv.conflicts if c.dataset == "plate"]


def test_preview_flags_duplicate_dataset_identity(tmp_path):
    """重复登记（3.1）：同名目录与 .external 同名登记并存 → 冲突，不猜哪个是对的。"""
    root = _make_root(tmp_path)
    _touch(root / "legacy" / "dataset.json", json.dumps({"name": "legacy", "task_type": "detect"}))
    _touch(root / "legacy" / "classes.txt", "a\n")
    _touch(root / "legacy" / "source" / "l.png", "png")
    inv = preview_migration(root)
    assert any(c.kind == "duplicate_registration" and c.dataset == "legacy" for c in inv.conflicts)


def test_preview_run_references_come_from_caller_not_fs(tmp_path):
    """运行引用由调用方传入（只读盘点不碰库）：传入的 Run → 数据集映射原样进清单，不丢。"""
    root = _make_root(tmp_path)
    runs = [{"uid": "r1", "dataset": "plate", "split_uid": "s1"}, {"uid": "r2", "dataset": "ghost", "split_uid": None}]
    inv = preview_migration(root, runs=runs)
    assert [r["uid"] for r in inv.runs] == ["r1", "r2"]
    # 指向不存在数据集的 Run 是未关联项（3.2「记录未关联项」）
    assert inv.unlinked_runs == ("r2",)


def test_preview_handles_missing_root(tmp_path):
    inv = preview_migration(tmp_path / "nope")
    assert inv.managed == () and inv.external == () and inv.conflicts == ()
    assert isinstance(inv, Inventory)


# ---------------------------------------------------------------- 3.2 Run 引用细分（协调者 2026-12-28 补验）

def test_run_split_reference_three_way(tmp_path):
    """Run.split_uid 三态：None=合法历史无切分（不报）；存在于数据集 splits（正常）；
    数据集在但 split_uid 指不到（未关联项）。不得把无切分合法历史误报。"""
    root = _make_root(tmp_path)  # plate 有 split s1
    runs = [
        {"uid": "r-none", "dataset": "plate", "split_uid": None},      # 合法历史：无切分
        {"uid": "r-ok", "dataset": "plate", "split_uid": "s1"},         # 正常关联
        {"uid": "r-absent", "dataset": "plate", "split_uid": "absent"}, # 数据集在、切分不在
        {"uid": "r-ghost", "dataset": "ghost", "split_uid": "s1"},      # 数据集都不在
    ]
    inv = preview_migration(root, runs=runs)
    assert inv.unlinked_runs == ("r-absent", "r-ghost")
    # 细分：r-absent 是 split 缺失，r-ghost 是 dataset 缺失
    kinds = dict(inv.unlinked_reasons)
    assert kinds == {"r-absent": "split_not_found", "r-ghost": "dataset_not_found"}
    # 合法历史单独计数，供对账说明「无切分 N 条属正常」
    assert inv.summary["runs_without_split"] == 1
