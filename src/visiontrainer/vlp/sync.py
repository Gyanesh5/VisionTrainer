"""同步消费端状态（spec §8 的训练端实现；契约 page / changes / cursor / feedback schema）。

与 vrtoolkit ``kit/sync.py`` 的 ``SyncState`` 逐条对照（那份是推理端替身 + 训练端参照的合体；本模块
只做训练端那一半，并直接吃**线上形状**——目录页、变化页、游标都是契约 JSON，不经替身类型）。

固定八条可机械断言的行为（``tests/test_vlp_sync.py`` 以契约 examples 与替身推理端逐条验证）：

- **基线衔接**（§8.1）：基线页只建索引不推检查点——基线分页期间写入的变化经随后的增量重读获得；
  重读幂等，基线里已有的条目在增量里再出现也只算一条。
- **先持久化后推进**（§8.2）：``apply_changes_page(page, persist=False)`` 应用但不推进检查点。
- **重放幂等且不倒退**（§8.2）：同页重放不产生重复；低 seq 的旧页不覆盖高 seq 的状态；``delete`` /
  ``moved_out`` 留墓碑，更早或同序的 upsert 后到 MUST NOT 复活已删观测。
- **目录进度与图片状态分离**（§8.2）：检查点与 ``pending_downloads`` 各自独立。
- **游标失效显式**（§8.4）：``cursor_invalid`` 带 ``recoverable_from`` → ``rebuild_baseline`` 重建并
  报告缺口（旧位置 → 可恢复边界）；服务方 MUST NOT 用空页冒充追平，消费方也不把空页当缺口。
- **扩大范围为新增任务建基线**（§8.4）：``widen_scope`` 先读完新增任务的全部页再一次性发布范围；
  翻页中断时旧索引、检查点与范围原样保留，可直接重试。
- **重建用快照起点接续**（§8.4）：检查点落在基线页自带的 ``change_start``；快照起点已被挤出保留期
  则退到 ``recoverable_from``。
- **三种中断结果不同**（§4.2 / §8.5）：撤权 / 到期 → 隔离缓存、停重试、保资产；断网 → 不隔离、
  离线可读、恢复即复核。旧页 MUST NOT 恢复已取消的反馈（按 feedback_id 只保留最大修订）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from .errors import VlpError

OP_UPSERT = "upsert"
OP_DELETE = "delete"
OP_RESOURCE_EXPIRED = "resource_expired"
OP_MOVED_OUT = "moved_out"
OP_FEEDBACK = "feedback"


class SyncError(Exception):
    """同步前提不满足；``code`` 为公共错误码。"""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class AccessRevoked(SyncError):
    def __init__(self) -> None:
        super().__init__("forbidden", "授权已失效：停止该范围的远程读取")


class CursorMismatch(SyncError):
    """游标与本连接的来源 / 查询不匹配（§8.4）：更换查询须换新游标。"""

    def __init__(self, message: str) -> None:
        super().__init__("cursor_invalid", message)


class Reader(Protocol):
    """读取接口（``VlpClient`` 满足；测试用替身推理端）。只读，无写入口。"""

    def list_tasks(self) -> list[dict[str, Any]]: ...

    def sync_baseline(self, *, task_ids: list[str] | None = None, position: str | None = None,
                      page_size: int | None = None) -> dict[str, Any]: ...

    def sync_changes(self, cursor: dict[str, Any], *, page_size: int | None = None) -> dict[str, Any]: ...


@dataclass
class GapReport:
    needs_baseline: bool = True
    gap: tuple[str, str] | None = None  # (旧位置, 可恢复边界)：之间可能有缺口，须向使用者提示


@dataclass
class SyncState:
    """单一来源、单一调用方、单一任务集合的同步状态。

    ``instance_id`` 是来源实例标识（游标与索引都按它限定命名空间，§2.2）；``task_ids`` 是本连接
    的同步范围；``cursor`` 是服务方签发、消费方原样回传的游标（``position`` 编码为讨论稿，消费方
    MUST 当不透明串，MUST NOT 自行构造或改写）。
    """

    instance_id: str
    caller: str
    task_ids: set[str] = field(default_factory=set)
    index: dict[str, dict[str, Any]] = field(default_factory=dict)  # observation_id → 观测（来源内唯一）
    cursor: dict[str, Any] | None = None
    pending_downloads: set[str] = field(default_factory=set)
    assets: dict[str, bytes] = field(default_factory=dict)  # 已独立持有的字节（完整性核对后才入）
    feedback: dict[str, dict[str, Any]] = field(default_factory=dict)  # feedback_id → 当前结果（最大修订）
    rejected_feedback: list[tuple[str, str]] = field(default_factory=list)  # (feedback_id, 原因)
    remote_enabled: bool = True
    cache_isolated: bool = False
    _seq_of: dict[str, int] = field(default_factory=dict)  # observation_id → 已应用的最新到达序号
    _tombstones: dict[str, int] = field(default_factory=dict)  # observation_id → 删除 / 移出的到达序号
    last_gap: tuple[str | None, str] | None = None  # 最近一次重建的缺口（旧位置, 可恢复边界），供界面提示
    narrowed_out: set[str] = field(default_factory=set)  # 授权收窄后不再可读的任务（本地配置未改，索引已移除其记录）

    # ---- 游标与范围

    @property
    def checkpoint(self) -> str | None:
        return (self.cursor or {}).get("position")

    def cursor_for(self) -> dict[str, Any]:
        if self.cursor is None:
            raise SyncError("bad_request", "尚无游标：须先建立基线")
        return self.cursor

    def _check_cursor_binding(self, cursor: dict[str, Any], tasks: set[str] | None = None) -> None:
        """消费方侧的绑定核对：游标签发的来源与查询须与本连接一致（服务方仍会再核一遍，§4.2）。"""
        if cursor.get("instance_id") != self.instance_id:
            raise CursorMismatch("游标签发的来源实例与本连接不一致，MUST NOT 跨来源沿用")
        if cursor.get("caller") != self.caller:
            raise CursorMismatch("游标签发对象与本连接不一致")
        tasks = self.task_ids - self.narrowed_out if tasks is None else tasks
        scope, query = cursor.get("scope"), cursor.get("query")
        if not isinstance(scope, dict) or scope.get("site_id") != self.instance_id:
            raise CursorMismatch("游标授权来源不匹配")
        if scope.get("kind") != "site_all_tasks" and not (
            scope.get("kind") == "task_list" and isinstance(scope.get("task_ids"), list)
            and tasks.issubset(scope["task_ids"])
        ):
            raise CursorMismatch("游标授权未覆盖同步范围")
        if not isinstance(query, dict) or set(query.get("task_ids") or ()) != tasks:
            raise CursorMismatch("游标查询条件与当前同步范围不一致，须为新增范围建立基线")
        if not isinstance(cursor.get("position"), str) or not cursor["position"]:
            raise CursorMismatch("游标位置不可用")

    # ---- 基线

    def apply_baseline_page(self, page: dict[str, Any]) -> None:
        """应用一页基线：只建索引，**不**推进检查点（§8.1：基线期间的变化经随后的增量重读获得）。"""
        change_start = page.get("change_start")
        if isinstance(change_start, dict) and change_start.get("position"):
            # 首页携带本轮快照对应的增量起点；逐页同值，取其一即可
            self.cursor = dict(change_start)
        for o in page.get("items") or ():
            if o.get("task_id") not in (self.task_ids - self.narrowed_out):
                continue
            self._put(o, seq=-1)  # 基线条目视作最早：任何增量变化都能覆盖它

    # ---- 变化页

    def apply_changes_page(self, page: dict[str, Any], *, persist: bool = True) -> None:
        """应用一页变化。``persist=False`` 表示调用方尚未持久化——不推进检查点（§8.2）。"""
        if not isinstance(page, dict) or not isinstance(page.get("changes"), list):
            raise SyncError("bad_request", "变化页缺 changes 数组")
        nxt = page.get("next")
        if isinstance(nxt, dict):
            self._check_cursor_binding(nxt)
            if self.cursor and nxt["scope"] != self.cursor["scope"]:
                raise CursorMismatch("翻页期间游标授权发生变化")
        elif nxt is not None and (not isinstance(nxt, str) or not nxt):
            raise SyncError("bad_request", "变化页 next 非法")
        if page.get("has_more") is not (nxt is not None):
            raise SyncError("bad_request", "变化页 next 与 has_more 不一致")
        for c in page["changes"]:
            seq = c.get("seq")
            if not isinstance(seq, int) or seq < 0:
                raise SyncError("bad_request", "变化项缺合法 seq")
            op = c.get("op")
            if op in (OP_DELETE, OP_MOVED_OUT):
                target = c.get("target") or {}
                oid = target.get("observation_id")
                if not oid:
                    raise SyncError("bad_request", "delete / moved_out 缺 target.observation_id")
                # 记录曾在本范围内：不按它「现在」的 task_id 过滤——移出范围后的新 task_id 必然在
                # 范围外，按它过滤会把移出信号当成无关变化吞掉（§8.3）
                if self._seq_of.get(oid, -1) <= seq:
                    self.index.pop(oid, None)
                    self._seq_of.pop(oid, None)
                self._tombstones[oid] = max(self._tombstones.get(oid, -1), seq)
            elif op in (OP_UPSERT, OP_RESOURCE_EXPIRED):
                obs = c.get("observation")
                if not isinstance(obs, dict):
                    raise SyncError("bad_request", "upsert / resource_expired 缺 observation")
                if obs.get("task_id") not in (self.task_ids - self.narrowed_out):
                    continue
                self._put(obs, seq=seq)
            elif op == OP_FEEDBACK:
                fb = c.get("feedback")
                if not isinstance(fb, dict):
                    raise SyncError("bad_request", "feedback 变化缺 feedback")
                self._put_feedback(fb)
            else:
                raise SyncError("bad_request", f"未知变化操作：{op!r}")
        if persist and self.cursor is not None:
            if isinstance(nxt, dict) and nxt.get("position"):
                # 服务方在 next 里直接给整只新游标（推理端实现口径）：原样接管，不重组
                self.cursor = dict(nxt)
            elif isinstance(nxt, str) and nxt:
                self.cursor = {**self.cursor, "position": nxt}
        # next=null 即已追平（契约 changes.schema.json）。终页不携带位置，而 position 编码为讨论稿、
        # 消费方 MUST 当不透明串，故检查点停在本页起点、下次重读（幂等，§8.2）。登记于
        # docs/vlp-deviations.md：建议契约在追平页携带当前位置。

    def _put(self, obs: dict[str, Any], *, seq: int) -> None:
        """幂等且不倒退：只有 seq 更高（或相等）才覆盖（§8.2）。"""
        oid = obs.get("observation_id")
        if not oid:
            raise SyncError("bad_request", "观测缺 observation_id")
        tomb = self._tombstones.get(oid)
        if tomb is not None and seq <= tomb:
            return  # 已删除 / 移出：更早的变化后到不得复活（更新的 upsert 才是重录）
        if self._seq_of.get(oid, -1) > seq:
            return  # 旧页后到：不覆盖更新状态
        self.index[oid] = obs
        self._seq_of[oid] = seq

    def _put_feedback(self, fb: dict[str, Any]) -> None:
        """按（来源, feedback_id）只保留最大修订（§8.5），并做归属校验；不触碰预测。"""
        fid = fb.get("feedback_id")
        if not fid or not isinstance(fb.get("revision"), int):
            raise SyncError("bad_request", "反馈缺 feedback_id 或 revision")
        if fb.get("task_id") not in (self.task_ids - self.narrowed_out):
            self.rejected_feedback.append((fid, "task_mismatch"))
            return
        oid = fb.get("observation_id")
        target = self.index.get(oid) if oid else None
        if target is not None and target.get("task_id") != fb.get("task_id"):
            self.rejected_feedback.append((fid, "observation_mismatch"))
            return
        tagged = {**fb, "_instance_id": self.instance_id}
        if fid not in self.feedback or fb["revision"] >= self.feedback[fid]["revision"]:
            self.feedback[fid] = tagged

    # ---- 驱动（与 Reader 协作）

    def build_baseline(self, reader: Reader, *, task_ids: set[str], page_size: int | None = None,
                       persist: bool = True) -> None:
        """首次建立基线：按任务逐页读完再应用；任一页失败时尚未改动任何状态（§8.4 事务化前提）。"""
        if not self.remote_enabled:
            raise AccessRevoked()
        pages = self._read_baseline_pages(reader, sorted(task_ids), page_size=page_size)
        self.task_ids = set(task_ids)
        self.narrowed_out.clear()
        self.index.clear()
        self._seq_of.clear()
        self._tombstones.clear()
        self.cursor = None
        for page in pages:
            self.apply_baseline_page(page)
        if self.cursor is None:
            raise SyncError("bad_request", "基线页未携带 change_start（契约 baseline_page 必带）")
        if persist:
            self._persist_hook()

    def _read_baseline_pages(self, reader: Reader, tasks: list[str], *, page_size: int | None) -> list[dict[str, Any]]:
        """先收集不应用：全部页到手才让调用方改状态；翻页中断可直接重试。

        整个任务范围一次请求（契约 ``task_ids`` 为清单）：服务方据此签发的 ``change_start`` 查询范围
        覆盖全部任务，后续增量读取才不会因「游标查询与当前范围不一致」被拒。
        """
        pages: list[dict[str, Any]] = []
        seen = set()
        position: str | None = None
        while True:
            page = reader.sync_baseline(task_ids=list(tasks), position=position, page_size=page_size)
            if not isinstance(page.get("change_start"), dict):
                raise SyncError("bad_request", "基线页缺 change_start（§8.1）")
            self._check_cursor_binding(page["change_start"], set(tasks))
            pages.append(page)
            position = page.get("next")
            if position is None:
                return pages
            if not isinstance(position, str) or not position or position in seen:
                raise SyncError("bad_request", "基线分页位置未前进")
            seen.add(position)

    def catch_up(self, reader: Reader, *, page_size: int | None = None, persist: bool = True,
                 on_invalid: Callable[[], None] | None = None) -> bool:
        """从检查点追到最新。返回是否出现缺口（出现即已重建）。

        游标失效 → 重建基线并返回 True（调用方据此向使用者提示缺口）；范围不匹配 → CursorMismatch。
        """
        if not self.remote_enabled:
            raise AccessRevoked()
        if self.cursor is None:
            self.build_baseline(reader, task_ids=self.task_ids, page_size=page_size, persist=persist)
            return True
        self._check_cursor_binding(self.cursor)
        try:
            return self._drain(reader, page_size=page_size, persist=persist)
        except VlpError as exc:
            if exc.code == "cursor_invalid" and exc.recoverable_from:
                if on_invalid:
                    on_invalid()  # 在重建发出任何请求之前隔离旧授权快照
                old_position = (self.cursor or {}).get("position")
                self.rebuild_baseline(reader, recoverable_from=exc.recoverable_from, old_position=old_position,
                                      page_size=page_size, persist=persist)
                # 重建后以基线起点接续；若起点已被挤出保留期，服务方会再次 cursor_invalid——
                # 此时退到可恢复边界并把缺口如实报告（§8.4）
                try:
                    self._drain(reader, page_size=page_size, persist=persist)
                    return True
                except VlpError as again:
                    if again.code == "cursor_invalid" and again.recoverable_from:
                        self.cursor = {**self.cursor, "position": again.recoverable_from}
                        if persist:
                            self._persist_hook()
                        return True
                    raise
            raise

    def _drain(self, reader: Reader, *, page_size: int | None, persist: bool) -> bool:
        """从检查点逐页读到追平。返回 False（无缺口）；游标失效原样上抛由调用方处置。

        终页 ``next=null`` 即追平；非终页 ``next`` 可能是位置串（只换 position）或整只游标（原样接管）。
        """
        seen = {self.checkpoint}
        while True:
            page = reader.sync_changes(self.cursor, page_size=page_size)
            self.apply_changes_page(page, persist=persist)
            if not page.get("has_more") or page.get("next") is None:
                return False
            if not persist:
                raise SyncError("bad_request", "未持久化时无法继续翻页")
            if self.checkpoint in seen:
                raise SyncError("bad_request", "变化页 next 未前进")
            seen.add(self.checkpoint)

    def visible_tasks(self, reader: Reader) -> set[str]:
        """调用方当前可读的任务 ∩ 本地同步范围。授权收窄后范围外任务不得再读（§4.2「撤权语义」），
        其记录从索引移除、本地配置不动（再授权后可重建回来）。"""
        visible = {t.get("task_id") for t in reader.list_tasks()}
        dropped = self.task_ids - visible
        if dropped:
            for oid in [o for o, rec in self.index.items() if rec.get("task_id") in dropped]:
                self.index.pop(oid, None)
                self._seq_of.pop(oid, None)
            self.pending_downloads.clear()
            self.feedback = {k: v for k, v in self.feedback.items() if v["task_id"] not in dropped}
        self.narrowed_out = dropped
        if not self.task_ids & visible:
            self.on_revoked()
            raise AccessRevoked()
        return self.task_ids & visible

    def rebuild_baseline(self, reader: Reader, *, recoverable_from: str, old_position: str | None,
                         page_size: int | None = None, persist: bool = True) -> GapReport:
        """游标失效后重建当前可见目录，并报告缺口（§8.4）。

        重建是**替换**而非叠加：以服务端当前可见目录全量重建索引、序号表与墓碑表；全部页读完才替换。
        范围取「调用方当前可读 ∩ 本地范围」——授权收窄正是游标失效的常见原因，仍按旧范围重建会被拒。
        检查点落在基线页自带的 ``change_start``（其后到达的变化经增量重读获得）；若该起点早于可恢复
        边界（快照起点已被挤出保留期），退到 ``recoverable_from``。缺口始终如实报告。
        """
        pages = self._read_baseline_pages(reader, sorted(self.visible_tasks(reader)), page_size=page_size)
        old_index, old_seq, old_tomb = self.index, self._seq_of, self._tombstones
        self.index, self._seq_of, self._tombstones = {}, {}, {}
        self.cursor = None
        for page in pages:
            self.apply_baseline_page(page)
        if self.cursor is None:
            self.index, self._seq_of, self._tombstones = old_index, old_seq, old_tomb
            raise SyncError("bad_request", "基线页未携带 change_start")
        # 检查点落在基线页自带的 change_start（其后到达的变化经增量重读获得，索引恰与服务端一致）。
        # 位置编码为讨论稿，消费方不比较、不改写；起点若已被挤出保留期，由随后的 catch_up 以
        # recoverable_from 退让并报告缺口。
        self.last_gap = (old_position, recoverable_from)
        if persist:
            self._persist_hook()
        return GapReport(gap=self.last_gap)

    def widen_scope(self, reader: Reader, *, new_tasks: set[str], page_size: int | None = None,
                    persist: bool = True) -> None:
        """扩大同步范围：为新增任务建立基线，不沿用旧进度跳过其历史（§8.4）。

        旧游标的查询范围不含新增任务，扩大后服务方会以 ``cursor_invalid`` 拒收，而契约没有「在旧位置
        为新范围换发游标」的入口（位置编码不透明，消费方不得自造）。本实现的顺序：先把旧范围追平
        （中途失效则重建），再以**全范围**建基线——快照覆盖旧任务在追平后到达的变化，新任务的历史
        跨页取全。全部页到手后才发布范围并替换游标；翻页中断时旧索引、检查点与范围原样保留。
        多付一次旧任务基线重读，换不漏旧任务的变化（登记于 docs/vlp-deviations.md）。
        """
        if not self.remote_enabled:
            raise AccessRevoked()
        added = set(new_tasks) - self.task_ids
        if not added:
            return
        if self.cursor is not None:
            self.catch_up(reader, page_size=page_size, persist=persist)
        target = self.task_ids | added
        pages = self._read_baseline_pages(reader, sorted(target - self.narrowed_out), page_size=page_size)
        self.task_ids = set(target)  # 全部页到手后才发布范围
        for page in pages:
            self.apply_baseline_page(page)  # 幂等：旧任务条目已是更新状态则不倒退（seq=-1 最低）
        if persist:
            self._persist_hook()

    def _persist_hook(self) -> None:
        """持久化钩子：本批为纯内存状态，持久化落点随数据源域（connect-vlp-sources 2.x）接入。"""

    # ---- 下载与资产（目录进度与图片状态分离，§8.2）

    def enqueue_download(self, resource_id: str) -> None:
        self.pending_downloads.add(resource_id)

    def mark_saved(self, resource_id: str, blob: bytes) -> None:
        """只有完整接收并核对（长度、校验值）通过的字节才可登记——调用方先 ``assets.verify``。"""
        self.pending_downloads.discard(resource_id)
        self.assets[resource_id] = blob

    def has_asset(self, resource_id: str) -> bool:
        return resource_id in self.assets

    def read_local(self, resource_id: str) -> bytes | None:
        return self.assets.get(resource_id)

    # ---- 授权与连通（三种中断结果不同，§4.2 / §8.5）

    def on_revoked(self) -> None:
        """撤权或到期：停远程读取与在途重试，隔离失权缓存；已独立取得的资产保留（本地治理）。"""
        self.remote_enabled = False
        self.cache_isolated = True
        self.pending_downloads.clear()

    on_grant_expired = on_revoked

    def on_unreachable(self) -> None:
        """断网 ≠ 撤权：不隔离缓存，离线仍可读本地副本（§4.2）。"""

    def on_reachable(self) -> None:
        """恢复连接：复核；断网期间未隔离，故不缓存任何「离线期间的撤回」。"""


