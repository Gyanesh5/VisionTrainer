"""只读迁移预览：盘点数据集根（openspec redesign-vision-training-platform 3.1）。

design.md:56——「先以副本盘点托管数据集、类别表、标注、切分、运行和外部引用，生成可重复预览的
映射及冲突清单……遗留记录以原始身份可查，无法证明的关联保留待核对。」

本模块**只读**：不 mkdir、不写、不删；对生产根调用也只 stat + 读文本。运行引用由调用方从库里
只读查出传入（模块不碰库），指向不存在数据集的 Run 记为未关联项，不猜归属。

盘点口径（与 docs/spec.md §3.1 托管目录形状对齐）：

- 托管数据集 = `<root>/<name>/dataset.json` 存在的目录；`.external/` 下每个 `*.json` 是一条外部引用。
- 派生缓存 `derived/`、导出 `exports/`、回收区 `_delete_/` 是平台缓存/临时区，**不进盘点**。
- 冲突分类（kind）：missing_annotation（图无同名 JSON）/ empty_classes（类别表空）/
  class_whitespace（类别行两端有空白）/ class_blank_line（类别表含空白行）/
  unreadable_annotation（JSON 解析失败）/ duplicate_registration（同名托管目录与 .external 并存）。

结果 dataclass 可比较（==），保证「可重跑、结果一致」可被测试锁定。最终映射到哪些表待裁决。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

_SKIP_DIRS = {"derived", "exports", "_delete_"}


@dataclass(frozen=True)
class Conflict:
    dataset: str
    kind: str
    detail: str


@dataclass(frozen=True)
class SplitRef:
    uid: str
    path: Path


@dataclass(frozen=True)
class ManagedDataset:
    name: str
    path: Path
    task_type: str | None
    classes: tuple[str, ...]
    images: int
    annotations: int
    splits: tuple[SplitRef, ...]
    files: tuple[Path, ...]  # 参与盘点的文件（source/ + 元数据），不含缓存区


@dataclass(frozen=True)
class ExternalRef:
    name: str
    path: Path
    target: str | None


@dataclass(frozen=True)
class Inventory:
    root: Path
    managed: tuple[ManagedDataset, ...]
    external: tuple[ExternalRef, ...]
    runs: tuple[dict, ...]
    unlinked_runs: tuple[str, ...]
    unlinked_reasons: dict[str, str]  # uid → dataset_not_found / split_not_found
    conflicts: tuple[Conflict, ...]
    summary: dict = field(default_factory=dict)


def _read_json(p: Path) -> object | None:
    """读 JSON；不存在或解析失败返回 None（只读，不抛）。"""
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _scan_managed(ds_dir: Path, conflicts: list[Conflict]) -> ManagedDataset:
    name = ds_dir.name
    meta = _read_json(ds_dir / "dataset.json")
    task_type = meta.get("task_type") if isinstance(meta, dict) else None

    # 类别表
    classes: list[str] = []
    classes_path = ds_dir / "classes.txt"
    if classes_path.is_file():
        for line in classes_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                conflicts.append(Conflict(name, "class_blank_line", ""))
                continue
            if line != line.strip():
                conflicts.append(Conflict(name, "class_whitespace", line))
            classes.append(line.strip())
    if not classes:
        conflicts.append(Conflict(name, "empty_classes", ""))

    # 真源：图片 + 同名 JSON
    files: list[Path] = [p for p in (ds_dir / "dataset.json", classes_path) if p.is_file()]
    images = annotations = 0
    source = ds_dir / "source"
    if source.is_dir():
        for p in sorted(source.iterdir()):
            if not p.is_file():
                continue
            files.append(p)
            if p.suffix.lower() == ".json":
                annotations += 1
                if _read_json(p) is None:
                    conflicts.append(Conflict(name, "unreadable_annotation", p.name))
            else:
                images += 1
                if not p.with_suffix(".json").is_file():
                    conflicts.append(Conflict(name, "missing_annotation", p.name))

    # 切分
    splits: list[SplitRef] = []
    splits_dir = ds_dir / "splits"
    if splits_dir.is_dir():
        for sd in sorted(p for p in splits_dir.iterdir() if p.is_dir()):
            sj = sd / "split.json"
            if sj.is_file():
                files.append(sj)
                data = _read_json(sj)
                uid = data.get("uid") if isinstance(data, dict) and data.get("uid") else sd.name
                splits.append(SplitRef(str(uid), sj))

    return ManagedDataset(name=name, path=ds_dir, task_type=task_type, classes=tuple(classes),
                          images=images, annotations=annotations, splits=tuple(splits), files=tuple(files))


def _scan_external(root: Path) -> list[ExternalRef]:
    out: list[ExternalRef] = []
    ext_dir = root / ".external"
    if not ext_dir.is_dir():
        return out
    for p in sorted(ext_dir.glob("*.json")):
        data = _read_json(p)
        name = data.get("name") if isinstance(data, dict) and data.get("name") else p.stem
        target = data.get("path") if isinstance(data, dict) else None
        out.append(ExternalRef(name=str(name), path=p, target=str(target) if target else None))
    return out


def preview_migration(root: Path, *, runs: list[dict] | None = None) -> Inventory:
    """只读盘点。`runs` 为调用方从库里只读查出的 Run 列表（含 uid / dataset / split_uid）。"""
    root = Path(root)
    conflicts: list[Conflict] = []
    managed: list[ManagedDataset] = []
    external: list[ExternalRef] = []

    if root.is_dir():
        for d in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
            if (d / "dataset.json").is_file():
                managed.append(_scan_managed(d, conflicts))
        external = _scan_external(root)
        # 重复登记：同名托管目录与 .external 登记并存
        ext_names = {e.name for e in external}
        for m in managed:
            if m.name in ext_names:
                conflicts.append(Conflict(m.name, "duplicate_registration", ""))

    runs_in = [dict(r) for r in (runs or [])]
    managed_by_name = {m.name: m for m in managed}
    managed_names = set(managed_by_name) | {e.name for e in external}
    # Run 引用三态（3.2 记录未关联项，design.md:56「无法证明的关联保留待核对」）：
    #   dataset 在、split_uid 为 None → 合法历史（无切分训练），不报；
    #   dataset 在、split_uid 指不到该集的 splits → split_not_found；
    #   dataset 不在 → dataset_not_found。
    unlinked: list[str] = []
    reasons: dict[str, str] = {}
    without_split = 0
    for r in runs_in:
        ds = r.get("dataset")
        if ds not in managed_names:
            unlinked.append(r["uid"])
            reasons[r["uid"]] = "dataset_not_found"
            continue
        sid = r.get("split_uid")
        if sid is None:
            without_split += 1
            continue
        m = managed_by_name.get(ds)
        if m is None or sid not in {s.uid for s in m.splits}:
            unlinked.append(r["uid"])
            reasons[r["uid"]] = "split_not_found"

    summary = {
        "managed": len(managed),
        "external": len(external),
        "images": sum(m.images for m in managed),
        "annotations": sum(m.annotations for m in managed),
        "splits": sum(len(m.splits) for m in managed),
        "runs": len(runs_in),
        "runs_without_split": without_split,
        "unlinked_runs": len(unlinked),
        "conflicts": len(conflicts),
    }
    return Inventory(root=root, managed=tuple(managed), external=tuple(external),
                     runs=tuple(runs_in), unlinked_runs=tuple(unlinked),
                     unlinked_reasons=reasons, conflicts=tuple(conflicts), summary=summary)
