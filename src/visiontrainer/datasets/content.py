"""资产内容身份与来源分离（openspec redesign-vision-training-platform 2.1/2.2/3.1 布局无关规则）。

design.md:52——「仅用文件名去重会合并不同图片；仅按内容合并会丢来源。验证同名异图及异站同图。」
design.md:40——「资产持有经完整性核对的内容，保留每次来源关系……字节相同不合并不同工件的生产事实。」

本模块只定规则、不落盘、不建表：

- **内容身份** = 文件字节 sha256（跨进程稳定；与文件名、出处无关）。
- **来源（Origin）** = (批次, 路径)——同一身份可有多个来源，逐次保留、按 (batch, path) 幂等登记
  （3.1「中断后重试不重复登记」）。
- **规划 ≠ 入账**：`decide_imports` 只算身份与来源、不改账；复制完成并校验通过后 `commit` 才登记。
  `reused` 只认已提交身份——否则规划后复制中断，重试误判「已有」而永不复制。
- **引用** = (持有者类型, 持有者 id) → 身份；解除一个持有者的引用不影响其他持有者，
  引用归零才返回「可删」——且账面归零不动源文件，删除是调用方的显式动作（2.2 引用保护）。

资产表结构（SQLite 列、受管目录布局）待裁决；裁决后把 ContentLedger 的方法逐个映射到表操作即可，
规则本身不随之变化。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path


def content_digest(path: Path) -> str | None:
    """文件内容 sha256（hex）；读不到返回 None（调用方列入冲突清单，不进身份）。"""
    try:
        h = hashlib.sha256()
        with Path(path).open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


@dataclass(frozen=True)
class Origin:
    """一次来源：哪个批次、从哪个路径进来。同名异图靠路径区分，异站同图靠同 digest 归并。"""

    batch: str
    path: Path


@dataclass
class Identity:
    """导入决策里的一条身份：digest 定位内容；reused 表示账上**已提交**（本次不新写文件）。"""

    digest: str
    origins: list[Origin]
    reused: bool = False


@dataclass
class Conflict:
    """无法核实的文件：不进身份、不写盘，留给调用方列清单（3.1「无法核实的列入冲突清单」）。"""

    path: Path
    reason: str


@dataclass
class ImportPlan:
    identities: list[Identity] = field(default_factory=list)
    conflicts: list[Conflict] = field(default_factory=list)


class ContentLedger:
    """内容账（纯内存）：digest → 来源集合；digest → 引用集合。线程不安全，由调用方串行化。

    两段式：`decide_imports` 只**规划**（算身份、列来源），不改账；复制完成并校验通过后调用方
    `commit(plan)` 才登记。否则规划即入账会出现「账上有、盘上无」——复制中断后的重试看到
    `known()` 为真就误判 reused 不复制，文件永远不落盘（协调者 2026-12-28 复核）。
    """

    def __init__(self) -> None:
        self._origins: dict[str, dict[Origin, None]] = {}
        self._refs: dict[str, set[tuple[str, int]]] = {}

    # ---- 来源

    def commit(self, plan: "ImportPlan") -> None:
        """把一份规划里的身份与来源登记入账（复制已完成的提交点）。同 (digest, batch, path) 幂等。"""
        for ident in plan.identities:
            bucket = self._origins.setdefault(ident.digest, {})
            for origin in ident.origins:
                bucket[origin] = None

    def register(self, digest: str, origin: Origin) -> bool:
        """登记来源；同 (batch, path) 幂等。返回是否新增。"""
        bucket = self._origins.setdefault(digest, {})
        if origin in bucket:
            return False
        bucket[origin] = None
        return True

    def origins(self, digest: str) -> list[Origin]:
        return list(self._origins.get(digest, {}))

    def known(self, digest: str) -> bool:
        return digest in self._origins

    # ---- 引用

    def reference(self, digest: str, owner_type: str, owner_id: int) -> None:
        self._refs.setdefault(digest, set()).add((owner_type, owner_id))

    def unreference(self, digest: str, owner_type: str, owner_id: int) -> bool:
        """解除一个持有者的引用。返回 True 表示引用已归零（调用方可删）；不动任何文件。"""
        refs = self._refs.get(digest)
        if not refs:
            return False
        refs.discard((owner_type, owner_id))
        return not refs

    def ref_count(self, digest: str) -> int:
        return len(self._refs.get(digest, ()))

    def is_readable_by(self, digest: str, owner_type: str, owner_id: int) -> bool:
        return (owner_type, owner_id) in self._refs.get(digest, ())


def decide_imports(paths: list[Path], *, ledger: ContentLedger, source_batch: str) -> ImportPlan:
    """一批导入的决策：逐文件算内容身份——读得到进身份（账上已提交则 reused），读不到进冲突清单。

    只做决策不写盘、**不改账**：同批内同内容只产生一个身份（异站同图共用一份）；来源按
    (batch, path) 去重登记进身份（同批重复路径只记一次）。复制完成并校验通过后调用方
    `ledger.commit(plan)` 入账——reused 只认已提交身份。
    """
    plan = ImportPlan()
    by_digest: dict[str, Identity] = {}
    for raw in paths:
        p = Path(raw)
        digest = content_digest(p)
        if digest is None:
            plan.conflicts.append(Conflict(path=p, reason="无法读取文件内容"))
            continue
        origin = Origin(batch=source_batch, path=p)
        ident = by_digest.get(digest)
        if ident is None:
            reused = ledger.known(digest)
            ident = Identity(digest=digest, origins=[], reused=reused)
            by_digest[digest] = ident
            plan.identities.append(ident)
        if origin not in ident.origins:
            ident.origins.append(origin)
    return plan
