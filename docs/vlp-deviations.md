# VLP 实现偏差登记（实然 vs 应然）与待办

> VLP（Vision Lifecycle Protocol，视觉生命周期协议）唯一权威正文=vrtoolkit 仓 [vlp/spec.md](https://github.com/Albert-Robotics/vrtoolkit/blob/feature/vlp-integration/vlp/spec.md)（**v1.0 评审草案，未冻结**）。本仓锁定契约提交 **f104c1fa**（`feature/vlp-integration`，PR #73）：逐字副本在 `tests/vlp_contract/`，`PIN.json` 记逐文件 sha256，`visiontrainer.vlp.CONTRACT_PIN` 同值。治理决策见 [ADR 0021](adr/0021-vlp-trainer-face.md)。spec §11.1：实现仓自行登记并维护「实然 vs 应然」偏差清单——即本文。本仓描述与契约冲突时以契约为准；冻结前（§11.2 条件 1 / 4 未关闭）本仓不宣称支持 VLP。

## 角色与范围

训练端在 VLP 中的两条路径（spec §1.4）：**服务面**（推理端 → 训练端：发现 + 分发，`/v1`）与**消费端**（训练端 → 推理端：发现协商 + 目录 / 资源 / 同步，`visiontrainer.vlp.client` / `sync`）。本批（VLP 批次 1）交付服务面全量与消费端的协议层；第二批已支持宿主显式登记、手动同步及内存索引；本地索引落库、资产持有与连接页属 `connect-vlp-sources` 2.x（依赖资产域），另批。

## 待用户裁决（spec §4.3，本仓缺省关闭）

| 项 | 契约状态 | 本仓现状 | 裁决后要做的 |
| :--- | :--- | :--- | :--- |
| 通道层凭据形式 | 未决（候选：预共享令牌 / 密码换会话令牌 / 双向 TLS / HMAC 签名） | `vlp.auth.FailClosed` 缺省：未配置认证器时三个分发端点一律 401；发现可匿名响应。仓内无任何具体凭据实现；测试夹具 `X-Test-Caller` 头认证器仅走通已认证路径 | 实现 `vlp.auth.Authenticator` 并经 `create_app(vlp_authenticator=...)` 注入；消费端 `VlpClient(auth=...)` 同步；凭据不入日志、不进发布包 |
| 反向分发身份（推理端读训练端清单的身份与范围） | 未决（候选：首版不分范围 / 按工位过滤） | `vlp.distribution.DenyByDefault` 缺省：仅已认证不足以开放分发，策略缺失 / 不可用 / 未明确允许一律 403 | 实现 `DistributionPolicy.allows(caller, release)` 并注入；工位实例标识的登记位置随之确定 |

## 契约缺口（登记供 vrtoolkit 修订；本仓按「最不越权」处置）

| # | 位置 | 缺口 | 本仓处置 |
| :--- | :--- | :--- | :--- |
| C1 | `error.schema.json` × OpenAPI 503 | 503「服务暂不可用」被列为响应，但 `code` 枚举无「unavailable」 | 503 以 `not_ready` + `retryable=false` + 说明文字承载（实例标识未配置时） |
| C2 | `changes.schema.json` 终页 | `next: null` 表示追平，终页不携带位置；`position` 编码为讨论稿、消费方须当不透明串——消费方无法把检查点推进到日志末尾 | 检查点停在终页起点、下次重读（幂等）；长期运行可能因保留期届满触发非必要重建。建议追平页携带当前位置 |
| C3 | `sync.yaml` 扩大范围 | 「为新增任务单独建基线」但未定义如何取得旧位置上的新范围游标（消费方不得自造） | 先追平旧范围，再以全范围建基线（多一次旧任务基线重读，换不漏旧任务在追平后的变化） |
| C4 | `manifest.schema.json` task.kind | 枚举无 obb（旋转框检测） | obb 导出归入 `detection`（`export_entry._VLP_TASK_KIND`） |
| C5 | `distribution.yaml` 410 | 「已撤回 / 已归档不再分发」用 410，但 `code` 枚举无「withdrawn」 | 410 以 `expired` 承载（与「不再分发」最接近的公共码） |
| C6 | 示例元数据 | `examples/catalog/feedback_payload_*.negative.json` 的 `$polarity` 为 positive、`$case` 沿用正例名；文件名与 vrtoolkit 测试表才是权威 | 本仓测试按 vrtoolkit `EXAMPLE_CASES` 表逐条对账（`tests/test_vlp_contract_pin.py`），不读 `$polarity` |
| C7 | 增量游标传参 | OpenAPI deepObject 未定义嵌套对象的展开；VisionMonitor 89e11a8、a3684a9 接受 URL 编码 JSON | 按这两个版本支持的 `cursor=<JSON>` 原样回传，不改写嵌套字段。待上游统一编码 |
| C8 | changes.next | f104c1fa 只允许位置串或 null；上述两版 VisionMonitor 的非终页给完整游标 | 接收前校验实例、调用方、授权与任务查询，检查分页是否前进；保留位置串兼容。对象形状未通过该 Schema，需上游裁决 |

## 实现偏差与保留项

| # | 主体 | 偏差 / 保留 | 处置 |
| :--- | :--- | :--- | :--- |
| 1 | 训练平台 | 旧 ALP 链路（`producer_pull` 拉包、`producer_writeback` 回写、签名 URL 拉包 `api/releases.py`）与 VLP 面并存 | **有意保留**：`connect-vlp-sources` 迁移计划要求「核实新端可用后停用」；对端 VLP 面未就绪前退役会断现有用户。退役随 3.1 另批，禁止对新资产补发 ALP 状态 |
| 2 | 训练平台 | `base_model_version_id` 取值：本地文件起训 → `sha256-<hex>`（权重内容标识，可与另一发布的产物摘要对上）；官方预训练名 → 快照记录的官方名（如 `yolo11n.pt`）；无快照 → `unknown`。`none`（从零训练）本平台链路不会自动产生 | 不伪造：identity 只来自运行快照 weight 段（ADR 0018 冻结口径）；推理端按 id 前缀区分两类来源 |
| 3 | 训练平台 | `teacher_model_version_ids` 恒为空：本平台尚无蒸馏（`train-with-replay-and-distillation` 另批）；ALP 时代的 `sample_models`（样本溯源模型）不等于蒸馏教师，不混入 | 字段保留，蒸馏落地后再填；`sample_models` 留在本机账目（管理视图），不进 VLP 面 |
| 4 | 训练平台 | 每个发布持有独立的包副本（`release_dir/vlp/<release_id>/`），无跨发布共享权重_blob_ | 「多个发布共用权重」的清理治理（解除最后有效引用后才可清理）待共享存储落地；本批不提供 VLP 包清理入口（仅归档后才允许，且须核对引用——openspec 2.5 余项） |
| 5 | 训练平台 | 发布产物 `url` 只在配置 `vlp.public_base_url`（仅 HTTPS）时带出；未配置时产物不带 url | 消费方仍可按 `artifact_id` 经端点下载（契约 url 为可选字段） |
| 6 | 训练平台 | 模型族 / 模型 / 版本身份由工程师**显式声明**（`POST /api/v1/vlp/releases`），不从文件名或部署目录推断（spec §2.2「族归属由显式声明确定」） | 血缘「只提供建议」的 UI 随发布页另批 |
| 7 | 训练平台 | `runtime.shapes` 只在导出图出现符号维时声明；本导出链 `dynamic=False`，通常无动态维 | 动态导出须显式声明合法范围，否则推理端拒绝（契约 runtime.shapes 说明） |
| 8 | 训练平台 | 消费端 `SyncState` 为纯内存状态（持久化钩子空实现）；持久登记、检查点落库、跨进程离线浏览随 `connect-vlp-sources` 2.2 / 2.4 另批 | 接入资产域时落 `vlp_sources` / 索引 / 检查点表 |

## 交叉验证证据（spec §11.2 条件 4，训练端半边）

| 项 | 证据 |
| :--- | :--- |
| 同版契约 | `tests/test_vlp_contract_pin.py`：副本逐文件 sha256 == PIN（f104c1fa）；十二份 Schema 合法 draft 2020-12；与 vrtoolkit `EXAMPLE_CASES` 同表 64 例按极性通过 / 被拒；六份 OpenAPI 无 `securitySchemes` / `security` |
| 服务面合约 | `tests/test_vlp_distribution.py`：每个 `/v1` 响应按 release / manifest / error Schema 校验；五态全链路；草稿 404、撤回 / 归档 410、非法迁移 409、匿名 401、策略缺省 403 |
| 消费端合约 | `tests/test_vlp_client.py` / `test_vlp_sync.py`：替身推理端回 wire 形状，2xx 响应按 page / changes / discovery Schema 校验，错误体按 error Schema 校验 |
| 跨仓 HTTP 实测 | `tests/test_vlp_cross_repo_http.py`（可选，本机有 vrtoolkit 检出时运行）：uvicorn 真实起 `/v1` 面，httpx 取发现 / 清单 / 详情 / 产物，喂给 f104c1fa 的 `kit.negotiate` / `kit.distribution`（ReleaseCatalog、detail、admit、check_package）——推理端参照模型接受训练端发出的形状 |
| 来源管理 | `tests/test_vlp_sources.py` 验证重复登记拒绝、换站停止、无共同版本、过期与离线、同源跨项目以及单站忙碌隔离 |
| 对端交叉 | `tests/test_vlp_cross_app_e2e.py` 以两个 VisionMonitor 进程实测 HTTPS，记录见下 |

### 正向 HTTPS 联调

训练端 `ab93aeb3dee6933f2a3eb68a6c204690cba7b1ac`，推理端 `334a28c3f8ffa242d244021bbbd1e1735d76dc3a`（#275，与 a3684a9 同树），契约 f104c1fa。两个独立工位使用 127.0.0.1 随机端口和临时目录 site、other/site，分别签发本地 CA，测试认证仅用 x-test-caller。系统根、无关 CA 与 HTTP 均被拒绝。

- 两站同一任务各 7 条，7 个重复标识按来源得到 14 条；一站停机，另一站继续同步。同一站映射到两个项目后读到同一组观测。
- 全目录 3 页共 9 条，迟到图片和新增记录后 12 条，清理原图保留过期描述。资源长度与摘要核对通过，版本不匹配 412。
- 未认证 401，范围外 403，他人游标被拒。授权缩小后旧游标失效，重建剩 10 条并提示缺口。同根重启后原游标续接。完整游标分页兼容偏差见 C7、C8。

复跑时指定 `VLP_VISIONMONITOR_PATH` 为含上述提交与 Python 3.10 .venv 的本地检出，安装 openssl，执行 `.venv/bin/python -m pytest -n0 -q -rs tests/test_vlp_cross_app_e2e.py`。可设 `VLP_EVIDENCE_DIR` 保存 JSON。CI 缺跨仓环境时跳过，常规同步与宿主测试由 backend job 执行。运行时未引入未发布的 vrtoolkit 包。真实凭据、反向分发、生产负载和未声明的分段续传、反馈不在此次实测范围内。

## 后续适配项

1. 凭据形式与反向分发身份裁决后：实现 Authenticator / DistributionPolicy 并注入；补生产身份下的同址换站和反向分发联调。
2. `connect-vlp-sources` 2.x：持久登记、本地索引落库、按来源 / 授权 / 查询范围独立保存进度、失权隔离、手选与批量持有（依赖资产域）。
3. `evaluate-and-publish-models` 2.2 余项：多权重发布（fp16 / int8）与推理端按本机能力选择；2.5 余项：归档后按引用核对清理。
4. 发布页与来源页 UI（React SPA）：发布状态迁移、目标准入编辑、缺口提示；`frontend/src/api/` 适配层加 `vlpApi`。
5. 旧链路退役（3.1）：VisionMonitor VLP 面就绪并交叉验证通过后，停用 producer_pull / producer_writeback / 签名 URL 拉包及其设置与自检项，更新迁移说明。
6. 两条迁移链汇合：加前向合并迁移，不改写已应用 revision；从 b0007 / b0008_projects / b0008_vlp_releases 三个起点验证 upgrade。

## 双方端到端验证条件

- 契约：同一提交（当前 f104c1fa；若上游换版则整版换 pin 并复跑上表）；§4.3 两项裁决关闭。
- 推理端：VisionMonitor 实现 `/v1/discovery`（producer）、目录 / 资源 / 同步（含基线快照、保留期与 `cursor_invalid` + `recoverable_from`）与分发消费（发现训练端、拉清单 / 详情、下载并 `check_package`、首次切入前复核 `target`）。
- 训练端：本仓 `/v1` 面配接认证器与策略、`vlp.instance_id` 与 `public_base_url`（HTTPS）；消费端对接两套隔离工位。
- 用例：重复浏览不触发下载；断线补同步且索引唯一；独立保存后远端清理不删本地副本；发布下载与摘要核对；不兼容（无共同版本、类别错序、身份变化）拒绝；撤回后旧入口 410。
- 记录：双方版本与提交号、对账记录、隔离实例地址与数据根。
