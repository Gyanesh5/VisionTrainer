"""VLP（Vision Lifecycle Protocol，视觉生命周期协议）训练端接入。

协议真相源是 vrtoolkit 仓 ``vlp/`` 子树（VLP v1.0 评审草案，**未冻结**，spec §11.2）。本仓锁定的
契约提交记在 ``tests/vlp_contract/PIN.json``（与下方 ``CONTRACT_PIN`` 同值，测试对账）；本包不复制
协议正文，字段名与语义一律以契约为准（ADR 0021）。冻结前实现仓 MUST NOT 据此宣称支持 VLP。

训练端在 VLP 中的角色（spec §1.4）：

- **服务面**（推理端 → 训练端）：发现 + 分发，只读 GET，挂 ``/vlp`` 子应用，与本机管理面 ``/api`` 隔离
  （``api/vlp.py``、``distribution.py``、``manifest.py``）；
- **消费端**（训练端 → 推理端）：发现协商 + 目录 / 资源 / 同步读取（``client.py``、``discovery.py``、
  ``sync.py``、``catalog.py``、``assets.py``）。

未决项（spec §4.3，本仓不可擅定）：**通道层凭据形式**与**反向分发身份**。本包的处置：

- 认证以 ``auth.Authenticator`` 为接入点，缺省 ``auth.FailClosed``——未配置认证器时全部数据读取
  一律 401 ``unauthorized``；只有发现可响应（发现不授予数据访问权，§4.2）；
- 分发面按调用方的范围判定待「反向分发身份」裁决；缺省 ``distribution.DenyByDefault``——策略缺失、
  不可用或未明确允许时三个分发端点一律 403，仅已认证不足以开放分发；裁决后注入策略即可，不改端点形状。
"""

from __future__ import annotations

# 本端支持的 VLP 版本（discovery.schema.json：`^1\.[0-9]+$`，MUST NOT 含 ALP 版本号）
PROTOCOL_VERSIONS: tuple[str, ...] = ("1.0",)
ROLE_TRAINER = "trainer"
ROLE_PRODUCER = "producer"
PREFIX = "/v1"  # 契约路径前缀：/v1/discovery、/v1/releases（与 /api/v1 管理面不同前缀，天然隔离）

# 契约锁定（与 tests/vlp_contract/PIN.json 同值；tests/test_vlp_contract_pin.py 对账）
CONTRACT_PIN: dict[str, str] = {
    "repo": "https://github.com/Albert-Robotics/vrtoolkit",
    "branch": "feature/vlp-integration",
    "commit": "f104c1fae5987ab9dff0c40b89d7a4f311a57c60",
    "path": "vlp/",
    "pr": "Albert-Robotics/vrtoolkit#73",
}

__all__ = [
    "CONTRACT_PIN", "PREFIX", "PROTOCOL_VERSIONS", "ROLE_PRODUCER", "ROLE_TRAINER",
]
