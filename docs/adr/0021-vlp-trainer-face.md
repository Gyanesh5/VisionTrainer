# 0021 - VLP 训练端接入：契约锁定、分发服务面隔离与未决项缺省关闭

Status: accepted（2026-12-30，随 VLP 批次 1 落地记账；契约=vrtoolkit feature/vlp-integration @ f104c1fa）

## Context

VLP（Vision Lifecycle Protocol，视觉生命周期协议）v1.0 评审草案在 vrtoolkit 仓 `vlp/` 子树交付机读契约
（introduce-vlp 1.2–6.1，PR #73）。VLP 不兼容 ALP v1.0.2 且 MUST NOT 提供兼容桥（spec §1.5）；按 §11.1，
破坏性变更须双实现仓各记一条 ADR。本仓 openspec 已规划 `connect-vlp-sources`（训练端读推理端）与
`evaluate-and-publish-models`（训练端分发模型包）两项变更，但契约此前只在 vrtoolkit `develop` 之后被回退
（#75），集成分支 `feature/vlp-integration` 保留 f104c1fa。VisionMonitor 侧的 VLP 面（其 openspec
`redesign-inference-data-platform` 3.x / 4.x）尚未开工，暂无可联调对端。

契约本身仍有两项待用户裁决（spec §4.3）：**通道层凭据形式**与**反向分发身份**。契约要求实现「不得因
契约省略 `security` 而放行匿名请求」，并允许「以替身验证 §4.2 义务，但 MUST NOT 宣称接口冻结」。

## Decision

1. **契约锁定而非复制**：协议真相源仍在 vrtoolkit。本仓在 `tests/vlp_contract/` 持有 f104c1fa 的逐字副本
   （十二份 Schema、六份 OpenAPI、正反例），`PIN.json` 记上游仓 / 分支 / 提交 / 逐文件 sha256；
   `visiontrainer.vlp.CONTRACT_PIN` 与之同值，测试对账（副本漂移即红）。换版只能整版换 pin。运行时不依赖
   jsonschema，不做包分发；契约校验用的 jsonschema 是既有锁定传递依赖（fastmcp）。ADR 0020「不做子模块」
   的指针纪律沿用。
2. **服务面是独立子应用**：`/v1`（契约路径前缀）挂独立 FastAPI 实例（`api/vlp.py`），只有发现 + 分发
   四个 GET、无写入口、独立异常处理；与本机管理面 `/api` 隔离，在 SPA 兜底路由之前挂载。草稿不对外可见
   （404）、已撤回 / 已归档不再返回权重（410，身份与撤回事实仍可查）、仅 published / deprecated 带地址。
3. **未决项缺省关闭，接点显式**：
   - 认证以 `vlp.auth.Authenticator` 为接点，缺省 `FailClosed`——未配置认证器时三个分发端点一律 401；
     发现可匿名响应（不授予数据访问权）。本仓不含任何具体凭据实现。
   - 分发可见范围以 `vlp.distribution.DistributionPolicy` 为接点，缺省 `DenyByDefault`——仅已认证不足以
     开放分发，策略缺失 / 不可用（抛异常）/ 未明确允许一律 403（协调者 2026-12-30 裁决）。
   - 裁决后只配接点（`create_app(..., vlp_authenticator=, vlp_policy=)`），端点形状与契约实现不变。
4. **发布账本与 ALP 拉包账目分立**：新表 `vlp_releases` / `vlp_release_events`（迁移 `b0008_vlp_releases`，
   down_revision `b0007`）承载五态状态机、修订号、产物摘要、血缘三值、目标准入与撤回事实；
   `model_releases`（票 123，只增不改）原样保留，旧包与历史发布只读，不替旧模型推测缺失契约。
5. **模型包按真实导出生成**：张量 / 预后处理 / 运行要求由导出子进程（训练 venv）读 ONNX 图后写入
   `export/result.json` 的 `manifest` 段，平台零 cv2 / onnx 依赖只转抄为 `manifest.yaml`；类别映射取运行
   快照 `format.class_map` 的模型 id 序（ADR 0017）；发布前自检（身份、声明式边界、字节摘要、类别映射）
   任一失败即不产生可下载发布、不覆盖既有发布。
6. **消费端与持久化解耦**：`vlp.client`（仅 HTTPS、恒校验服务端、凭据形式未决只留注入点）、`vlp.discovery`
   协商、`vlp.sync` 状态机（基线 → 增量、幂等重放、墓碑、缺口报告）、`vlp.catalog` / `vlp.assets` 纯函数
   先行；来源登记、本地索引落库与资产持有随 `connect-vlp-sources` 2.x 接入资产域（另一变更）。

## Consequences

- 旧 ALP 链路（producer_pull / producer_writeback / 签名 URL 拉包）**本批不退役**：`connect-vlp-sources`
  迁移计划要求「核实新端可用后停用」，对端就绪前退役会断现有用户。旧清理入口 `clear_release_dir` 拒绝
  作用于 `release_dir/vlp/`，`release_library` 不列该目录。
- 两条迁移链将汇合：本仓 `b0008_vlp_releases` 与 PR #167 的 `b0008_projects` 同挂 `b0007`；汇合时须先加
  前向合并迁移（如 `b0009_merge_projects_vlp`），不改写任一已应用 revision，并分别从三个起点验证 upgrade。
- 契约缺口与实然 / 应然差异登记在 `docs/vlp-deviations.md`（spec §11.1：偏差清单属实现仓）。
- 冻结前（spec §11.2 条件 1 / 4 未关闭）本仓不得宣称支持 VLP；发现响应与端点随契约换版而变。
- 待用户裁决：凭据形式、反向分发身份；待对端就绪：与 VisionMonitor 同版契约的双方交叉验证（条件 4）。
