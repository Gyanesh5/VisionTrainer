"""消费端 HTTP 客户端：训练端读推理端的发现、目录、资源与同步（契约 catalog / assets / sync / discovery）。

传输保护（spec §4.3 已裁决，§4.4）：

- 基址 **仅 HTTPS**：``http://`` 直接 ``VlpConfigError``，不降级为明文、不发请求；
- 服务端证书**恒校验**：``verify`` 没有关闭开关；信任根由部署工具下发，经 ``ca_file`` 注入；
- 凭据经 ``auth`` 注入（httpx 的 request 鉴权钩子）——凭据的**形式**属 spec §4.3 未决项，本客户端
  不规定头部或交换方式；日志只记方法、路径（不含查询串）与状态码，永不记请求头。

三种失败在调用方语义上不同，客户端以不同异常区分，调用方 MUST NOT 混用：

- ``VlpError``：服务方按契约回了公共错误体（401 / 403 / 404 / 409 cursor_invalid / 410 / 429 …）；
  ``cursor_invalid`` 带 ``recoverable_from``；
- ``VlpTransportError``：连接 / 超时 / TLS 校验失败——断网本身 MUST NOT 解释为撤权（spec §4.2）；
- ``VlpProtocolError``：对端 2xx 但响应体不合约（或错误体不合约）——报告协议不兼容，不猜内容。
"""

from __future__ import annotations

import hashlib
import json
import logging
import ssl
from dataclasses import dataclass
from urllib.parse import urlparse
from typing import Any, Callable, Iterable

import httpx

from . import PREFIX
from .errors import parse_error_body

_logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 10.0
_MAX_PAGE_SIZE = 1000  # 契约 PageSize 上限（catalog.yaml / sync.yaml）


class VlpConfigError(ValueError):
    """连接配置不合规（非 HTTPS 基址等）——在任何网络请求之前抛出。"""


class VlpTransportError(Exception):
    """连接层失败（断网、超时、TLS 校验失败）。不构成身份变化或撤权判定。"""

    def __init__(self, reason: str, *, kind: str) -> None:
        super().__init__(reason)
        self.reason = reason
        self.kind = kind  # 异常类名，便于调用方分类（ConnectError / ReadTimeout / ...）


class VlpProtocolError(Exception):
    """对端响应不合约：2xx 形状错误，或错误体不是 VLP 公共错误。"""

    def __init__(self, reason: str, *, http_status: int | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.http_status = http_status


@dataclass(frozen=True)
class ResourceBytes:
    """单项资源读取结果（``GET /v1/resources/{resource_id}``）：字节 + 描述头。

    ``verified`` 是消费方自己的核对结论：长度与 sha256 都与描述头一致才算；只有 verified 的字节
    才可被标为已保存（spec §7.3「完整性先于保存」）。
    """

    resource_id: str
    data: bytes
    version: str | None
    sha256: str | None
    kind: str | None  # full / crop / thumbnail
    status: int = 200

    @property
    def verified(self) -> bool:
        if not self.sha256 or len(self.sha256) != 64:
            return False
        return hashlib.sha256(self.data).hexdigest() == self.sha256


def normalize_base_url(base_url: str) -> str:
    """校验并规范化对端基址：非空、仅 ``https://``、去尾部斜杠。"""
    if isinstance(base_url, bool) or not isinstance(base_url, str) or not base_url.strip():
        raise VlpConfigError("推理端基址不能为空")
    text = base_url.strip()
    if not text.lower().startswith("https://"):
        raise VlpConfigError("推理端基址必须以 https:// 开头：VLP 禁止明文传输，不降级")
    parsed = urlparse(text)
    if not parsed.netloc:
        raise VlpConfigError("推理端基址缺少主机名或 IP")
    return text.rstrip("/")


def _deep_object(prefix: str, obj: Any, out: list[tuple[str, str]]) -> None:
    """OpenAPI deepObject/explode 序列化（captured_between、cursor）。"""
    if isinstance(obj, dict):
        for k, v in obj.items():
            _deep_object(f"{prefix}[{k}]", v, out)
    elif isinstance(obj, list):
        for v in obj:
            out.append((prefix, str(v)))
    else:
        out.append((prefix, str(obj)))


class VlpClient:
    """推理端读取客户端。用法：``with VlpClient("https://site-a", auth=...) as c: c.discover()``。"""

    def __init__(self, base_url: str, *, auth: Callable[[httpx.Request], httpx.Request] | None = None,
                 timeout: float = DEFAULT_TIMEOUT, ca_file: str | None = None,
                 transport: httpx.BaseTransport | None = None) -> None:
        self.base_url = normalize_base_url(base_url)
        # verify 只有两种合法值：True（系统信任根）或信任根文件路径（部署工具下发，§4.4）；没有 False
        self.verify: bool | str = ca_file if ca_file else True
        self._client = httpx.Client(
            base_url=self.base_url, timeout=timeout, auth=auth, follow_redirects=False,
            verify=ssl.create_default_context(cafile=ca_file) if ca_file and transport is None else True,
            transport=transport,
        )

    # ---------------------------------------------------------------- 生命周期

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "VlpClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ---------------------------------------------------------------- 基础请求

    def _request(self, method: str, path: str, *, params: Iterable[tuple[str, str]] | None = None,
                 headers: dict[str, str] | None = None) -> httpx.Response:
        try:
            resp = self._client.request(method, path, params=params, headers=headers)
        except httpx.HTTPError as exc:
            _logger.info("VLP %s %s 传输失败 %s", method, path, type(exc).__name__)
            raise VlpTransportError(str(exc) or type(exc).__name__, kind=type(exc).__name__) from exc
        _logger.info("VLP %s %s -> %d", method, path, resp.status_code)
        return resp

    def _json(self, method: str, path: str, *, params=None, headers=None, json_body: Any = None) -> Any:
        try:
            resp = self._client.request(method, path, params=params, headers=headers, json=json_body)
        except httpx.HTTPError as exc:
            _logger.info("VLP %s %s 传输失败 %s", method, path, type(exc).__name__)
            raise VlpTransportError(str(exc) or type(exc).__name__, kind=type(exc).__name__) from exc
        _logger.info("VLP %s %s -> %d", method, path, resp.status_code)
        if 200 <= resp.status_code < 300:
            try:
                return resp.json()
            except ValueError as exc:
                raise VlpProtocolError(f"{path} 响应不是 JSON", http_status=resp.status_code) from exc
        self._raise_for(resp, path)

    def _raise_for(self, resp: httpx.Response, path: str) -> None:
        try:
            body = resp.json()
        except ValueError:
            body = None
        err = parse_error_body(body, http_status=resp.status_code)
        if err is None:
            raise VlpProtocolError(f"{path} 返回 {resp.status_code} 且响应体不是 VLP 公共错误",
                                   http_status=resp.status_code)
        raise err

    @staticmethod
    def _task_ids(task_ids: Iterable[str] | None) -> list[tuple[str, str]]:
        return [("task_ids", t) for t in (task_ids or [])]

    @staticmethod
    def _page_size(page_size: int | None) -> list[tuple[str, str]]:
        if page_size is None:
            return []
        if not 1 <= page_size <= _MAX_PAGE_SIZE:
            raise VlpConfigError(f"page_size 须在 1..{_MAX_PAGE_SIZE}")
        return [("page_size", str(page_size))]

    # ---------------------------------------------------------------- 发现

    def discover(self) -> dict[str, Any]:
        """``GET /v1/discovery``：发现对端身份、角色、协议版本与能力（连接配置的探针）。"""
        return self._json("GET", f"{PREFIX}/discovery")

    # ---------------------------------------------------------------- 目录

    def list_tasks(self) -> list[dict[str, Any]]:
        """``GET /v1/tasks``：授权范围内的任务清单。"""
        body = self._json("GET", f"{PREFIX}/tasks")
        if not isinstance(body, dict) or not isinstance(body.get("tasks"), list):
            raise VlpProtocolError("/v1/tasks 响应缺 tasks 数组")
        return body["tasks"]

    def stats(self, *, task_ids: Iterable[str] | None = None,
              captured_between: tuple[str, str] | None = None,
              model_version_id: str | None = None) -> dict[str, Any]:
        """``GET /v1/observations/stats``：与分页查询同条件的统计。"""
        return self._json("GET", f"{PREFIX}/observations/stats",
                          params=self._filters(task_ids, captured_between, model_version_id))

    def list_observations(self, *, task_ids: Iterable[str] | None = None,
                          captured_between: tuple[str, str] | None = None,
                          model_version_id: str | None = None, position: str | None = None,
                          page_size: int | None = None) -> dict[str, Any]:
        """``GET /v1/observations``：分页查询（page.schema.json 的目录支，不带 change_start）。"""
        params = self._filters(task_ids, captured_between, model_version_id)
        if position is not None:
            params.append(("position", position))
        params += self._page_size(page_size)
        return self._json("GET", f"{PREFIX}/observations", params=params)

    def get_observation(self, observation_id: str, *, task_ids: Iterable[str] | None = None) -> dict[str, Any]:
        """``GET /v1/observations/{observation_id}``：观测详情（逐拍留痕、四态预测、可选反馈）。"""
        return self._json("GET", f"{PREFIX}/observations/{observation_id}", params=self._task_ids(task_ids))

    def _filters(self, task_ids, captured_between, model_version_id) -> list[tuple[str, str]]:
        params = self._task_ids(task_ids)
        if captured_between is not None:
            _deep_object("captured_between", {"start": captured_between[0], "end": captured_between[1]}, params)
        if model_version_id is not None:
            params.append(("model_version_id", model_version_id))
        return params

    # ---------------------------------------------------------------- 资源

    def fetch_resource(self, resource_id: str, *, if_match: str | None = None) -> ResourceBytes:
        """``GET /v1/resources/{resource_id}``：单项读取；非可用状态由服务方以公共错误码逐项表达。

        ``if_match`` 为续传时携带的已接收部分版本（§7.3）；服务方无法提供相同版本时 409/412
        ``version_mismatch``，调用方 MUST NOT 拼接。
        """
        headers = {"If-Match": if_match} if if_match else None
        resp = self._request("GET", f"{PREFIX}/resources/{resource_id}", headers=headers)
        if resp.status_code not in (200, 206):
            self._raise_for(resp, f"/v1/resources/{resource_id}")
        return ResourceBytes(resource_id=resource_id, data=resp.content,
                             version=resp.headers.get("X-VLP-Resource-Version"),
                             sha256=resp.headers.get("X-VLP-Resource-Sha256"),
                             kind=resp.headers.get("X-VLP-Resource-Kind"), status=resp.status_code)

    def fetch_resources_batch(self, resource_ids: Iterable[str]) -> list[dict[str, Any]]:
        """``POST /v1/resources:batch``：批量读取（唯一 POST，无写副作用）。

        返回逐项结果（每项 ``resource_id`` + ``status`` + 不可用项 ``code`` / ``retryable``）。
        消费方 MUST 能对照请求标识逐项判定，MUST NOT 把批次记为全部取得。
        """
        ids = list(resource_ids)
        if not ids:
            return []
        if len(ids) > _MAX_PAGE_SIZE:
            raise VlpConfigError(f"批量读取每批至多 {_MAX_PAGE_SIZE} 个标识")
        body = self._json("POST", f"{PREFIX}/resources:batch", json_body={"resource_ids": ids})
        if not isinstance(body, dict) or not isinstance(body.get("items"), list):
            raise VlpProtocolError("/v1/resources:batch 响应缺 items 数组")
        return body["items"]

    # ---------------------------------------------------------------- 同步

    def sync_baseline(self, *, task_ids: Iterable[str] | None = None, position: str | None = None,
                      page_size: int | None = None) -> dict[str, Any]:
        """``GET /v1/sync/baseline``：稳定分页视图 + 增量起点 ``change_start``（page.schema.json 基线支）。"""
        params = self._task_ids(task_ids)
        if position is not None:
            params.append(("position", position))
        params += self._page_size(page_size)
        return self._json("GET", f"{PREFIX}/sync/baseline", params=params)

    def sync_changes(self, cursor: dict[str, Any], *, page_size: int | None = None) -> dict[str, Any]:
        """``GET /v1/sync/changes``：从游标位置读变化页；游标失效 → ``VlpError(cursor_invalid)``。

        游标按 ``cursor=<URL 编码 JSON>`` **原样**回传（服务方签发的对象不改写、不重组）。契约把该参数
        标为 deepObject，但对嵌套对象（scope / query）的展开方式未定义；推理端实现（VisionMonitor 89e11a8）
        推荐扁平 JSON 并兼容一层展开——跨应用实测以此为准，登记于 docs/vlp-deviations.md C7。
        """
        if not isinstance(cursor, dict) or not cursor.get("position"):
            raise VlpConfigError("游标须为服务方签发的对象且含 position")
        params: list[tuple[str, str]] = [("cursor", json.dumps(cursor, ensure_ascii=False, separators=(",", ":")))]
        params += self._page_size(page_size)
        return self._json("GET", f"{PREFIX}/sync/changes", params=params)
