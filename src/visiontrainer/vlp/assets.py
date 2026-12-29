"""资源消费端纯函数（spec §7；契约 resource schema + assets.yaml 的错误码映射）。

与 vrtoolkit ``kit/assets.py`` 对照。训练端按目录里的资源标识读取预览、原图或原生裁剪图时，要能
准确区分「拿到了什么」与「没拿到、为什么」。

- **状态如实**（§7.1）：available / pending / write_failed / expired 四态原样透出；写入失败与过期
  可区分；缩略图可读而原图过期时，预览仍是预览——``satisfies()`` 不让它冒充原图。
- **逐项归因**（§7.2）：批量结果对每个请求标识各给一项；``retry_ids()`` 只挑待就绪项；
  ``BatchResult.all_ok`` 让「部分不可用」显式可见，批次 MUST NOT 记为全部取得。
- **完整性先于保存**（§7.3）：长度与摘要都核对通过才 ``is_saved()``；单有索引或缩略图不算。
- **续传绑定版本**（§7.3）：``assemble()`` 只拼接与已接收部分同版本的分段；版本变了就不拼，
  报原版本不可用，让调用方整文件重取。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

from .client import ResourceBytes

# 资源状态 → 公共错误码（error.schema.json）。available 不是错误。
STATUS_CODE: dict[str, str] = {"pending": "not_ready", "write_failed": "write_failed", "expired": "expired"}
# 哪些状态值得原样重试：待就绪会变好；写入失败与过期不会
RETRYABLE = frozenset({"pending"})


class AssetError(Exception):
    """续传 / 读取前提不满足；``code`` 为公共错误码。"""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class FetchResult:
    """一次读取的结果：``status`` 是服务方声明的状态，``verified`` 是消费方核对后的结论。"""

    resource_id: str
    status: str  # available / pending / write_failed / expired（远端四态）或 unavailable（本地：禁读 / 未知 / 传输失败）
    data: bytes | None = None
    descriptor: dict[str, Any] | None = None  # 目录里的 resource 描述（size_bytes / sha256 / version / kind）
    code: str | None = None  # 不可用原因（公共错误码）；可用项为 None

    @property
    def retryable(self) -> bool:
        return self.status in RETRYABLE

    @property
    def verified(self) -> bool:
        """完整性核对：长度与 sha256 都与目录描述一致（§7.3）。无描述或无字节都不算。"""
        d, data = self.descriptor, self.data
        if not d or data is None or self.status != "available":
            return False
        size, sha = d.get("size_bytes"), d.get("sha256")
        if not isinstance(size, int) or not isinstance(sha, str) or len(sha) != 64:
            return False  # available 缺尺寸 / 校验值 → metadata_missing，不通过
        return len(data) == size and hashlib.sha256(data).hexdigest() == sha


@dataclass
class BatchResult:
    items: dict[str, FetchResult] = field(default_factory=dict)  # resource_id → 结果（重复标识各计一项时保留首项）
    n_requested: int = 0

    @property
    def all_ok(self) -> bool:
        """全部请求项都 available 且完整性通过；部分不可用时恒 False（MUST NOT 记为全部取得）。"""
        return self.n_requested == len(self.items) and all(r.verified for r in self.items.values())


def code_for(status: str) -> str:
    return STATUS_CODE.get(status, "bad_request")


def fetch(reader, descriptor: dict[str, Any] | None) -> FetchResult:
    """按目录描述读一项：描述为非可用状态时不读字节（状态如实，省一次注定失败的请求）。

    读取失败按服务方公共错误码归因：``not_ready`` → pending（可重试）、``expired`` → expired、
    ``write_failed`` → write_failed；其余（forbidden / not_found / 传输失败）记本地 ``unavailable``
    并保留 ``code``，不冒充四种远端状态之一。
    """
    rid = (descriptor or {}).get("resource_id", "")
    declared = (descriptor or {}).get("status", "available")
    if descriptor is not None and declared != "available":
        return FetchResult(resource_id=rid, status=declared, descriptor=descriptor, code=code_for(declared))
    try:
        got: ResourceBytes = reader.fetch_resource(rid)
    except Exception as exc:  # VlpError / VlpTransportError：此处只归一为结果项，分类由调用方按 code 做
        code = getattr(exc, "code", None) or "unavailable"
        status = {"not_ready": "pending", "expired": "expired", "write_failed": "write_failed"}.get(code, "unavailable")
        return FetchResult(resource_id=rid, status=status, descriptor=descriptor, code=code)
    if got.resource_id != rid:
        # 核对返回身份 == 请求身份（kit/assets 修法）：不匹配不得当作该资源
        return FetchResult(resource_id=rid, status="unavailable", descriptor=descriptor, code="bad_request")
    return FetchResult(resource_id=rid, status="available", data=got.data, descriptor=descriptor, code=None)


def is_saved(result: FetchResult, *, wanted: str | None = None) -> bool:
    """是否可作为「已保存」：完整性通过，且（指定 wanted 时）资源种类相符——缩略图 ≠ 原图（§7.1）。"""
    if not result.verified:
        return False
    if wanted is not None and (result.descriptor or {}).get("kind") != wanted:
        return False
    return True


def satisfies(result: FetchResult, wanted: str) -> bool:
    """结果是否满足所需输入（原图 full 或原生裁剪 crop）；只看 resource_id 对应的种类，不看尺寸像不像。"""
    return is_saved(result, wanted=wanted)


def fetch_batch(reader, descriptors: dict[str, dict[str, Any]]) -> BatchResult:
    """逐项读取并归因（§7.2）。``descriptors``：resource_id → 目录里的 resource 描述。"""
    out = BatchResult(n_requested=len(descriptors))
    for rid, desc in descriptors.items():
        out.items[rid] = fetch(reader, desc)
    return out


def retry_ids(batch: BatchResult) -> list[str]:
    """只重试待就绪项；写入失败与过期不在重试之列（§7.2）。"""
    return [rid for rid, r in batch.items.items() if r.retryable]


def assemble(partial: bytes, partial_version: str | None, segment: ResourceBytes) -> tuple[bytes, str | None]:
    """续传拼接（§7.3）：各段须与已接收部分同版本；版本变了就不拼。

    Returns:
        (拼接后的字节, 版本)；不可拼接时抛 ``AssetError(version_mismatch)``——调用方整文件重取或报告
        原版本不可用。
    """
    if partial_version is None:
        return segment.data, segment.version
    if segment.version != partial_version:
        raise AssetError("version_mismatch", "分段与已接收部分版本不同：MUST NOT 拼接")
    return partial + segment.data, segment.version
