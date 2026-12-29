# VisionTrainer（训练平台）

面向单机的 YOLO 训练平台：管理数据集、调度训练任务、实时监控并归档结果；标注由 X-AnyLabeling 桌面端承担，两端经数据集目录打通。

> 词汇表只收领域词，不收实现细节。

## Language

### 执行域

**任务（Task）**:
一次训练请求：预训练权重、数据集、切分、数据格式、超参与来源的集合，拥有唯一 id。
_Avoid_: 作业（job）、训练请求

**预训练权重（Pretrained weights）**:
训练的起始权重：官方模型名（ultralytics 首次自动下载）或本地 .pt 路径（如历史 Run 的 best.pt）；持久化字段名 base_model。
_Avoid_: 基模型、基础权重、初始权重

**运行（Run）**:
任务的一次实际执行。首轮训练、每次续训、Agent 调参的每一轮各产生一个新 Run；曲线与产物按 Run 归档、按 Task 聚合。训练页列表按数据集分组、每 Run 一条记录（训练记录）展示全部历史，取消的 Run 保留不回收。单条训练记录可独立删除（终态才可删，其余轮次不受影响；任务被删空连任务移除）。
_Avoid_: 轮次；勿与 ultralytics 的 epoch 混用

**运行快照（Run snapshot）**:
Run 启动时冻结的全量训练输入：切分标识与参数、实效集、实际类别映射；另含格式与转换版本、增强参数、预训练权重标识、任务类型。val 标签另落冻结副本供错误分析对账（classify 落「图 → 类」映射）。保证历史 Run 可复现。
_Avoid_: 版本、快照清单

**派生新鲜度门（Derivation freshness gate）**:
开训出队时的两段强制核对：成员段按当前缺失与排除状态计算实效集，内容段逐图比对格式池与真源当前投影、不一致即重写；空实效集、标注损坏或投影丢弃均拒训。改完标注直接开训即正确用法，不依赖手动导出。
_Avoid_: 改标同步、自动重建、旧账检测

**执行器（Runner）**:
平台内拉起并监督训练子进程的组件，同一时刻至多监督一个 Run（单飞）。
_Avoid_: worker、trainer

**训练子进程（Trainer process）**:
实际运行 ultralytics 训练循环的操作系统进程，以脱离方式启动，生命周期独立于平台进程。
_Avoid_: 后台任务

**单飞（Single-flight）**:
同一时刻至多一个 Run 处于 running 的调度约束；其余任务按 FIFO 排队。

**外部占用（External occupancy）**:
GPU 被非平台进程占用的状态；此时队首任务保持 queued 并向用户说明原因。

**优雅停止（Graceful stop）**:
SIGTERM → `trainer.stop` 标志（batch 边界生效）→ 超时 killpg SIGKILL 的三级升级序列。

**强制终止（Force stop）**:
跳过前两级直接 killpg SIGKILL 的兜底出口（`POST /runs/{uid}/force-stop`）；
watchdog 不在场的 stopping 孤儿就地落 cancelled，不依赖重启自愈（2026-09-21）。

**孤儿收养（Adoption）**:
平台重启后，依据持久化的 pid 与 results.csv 重新纳管仍在运行的训练子进程
（running/stopping 都收养，后者续走停止链）。

**来源（Source）**:
任务的提交者类别：manual（用户手动）或 agent（自动调参循环）。

**状态集（States）**:
queued / running / stopping / done / failed / cancelled 六态；stopping 为优雅停止瞬态。

### 数据集域

**数据集（Dataset）**:
一个带 task_type 的标注数据集合，是训练的数据来源；分托管与外部两种形态。
_Avoid_: 项目（project）、数据源

**托管数据集（Managed dataset）**:
由平台创建并管理的数据集；平台拥有真源目录与类别表，标注 JSON 为唯一标注真源。
_Avoid_: 内部数据集、外部目录注册

**外部数据集（External dataset）**:
注册进平台的已有标准 YOLO 目录；平台对其只读、永不改写，不创建平台切分。
_Avoid_: 导入数据集

**新建数据集（Create dataset）**:
在平台内建立托管数据集的动作：名称、任务类型、类别表与图片来源（空 / 图片目录 / 已标 X-AnyLabeling 目录）一次确定。
_Avoid_: 导入（作为独立动作）、出生向导、上传

**导入（Import）**:
新建数据集时选择「已标 X-AnyLabeling 目录」作为来源的第三态；类别探测预填后仍须确认，不包含首次切分。
_Avoid_: 上传、同步、独立导入入口

**真源目录（Source）**:
托管数据集内平台拥有的图片与标注 JSON 平铺目录，是唯一标注真源的物理落点。
_Avoid_: 源目录、原始目录、source_dir

**加图（Add images）**:
向真源目录增补图片及其标注的动作，平台入口或直接投放皆可；同名冲突与未登记类别须显式处置。
_Avoid_: 同步新增、增量导入、刷新数据集、漂移报告

**回收区（Recycle）**:
平台不自动清理的已删数据暂存，分数据集级与图片级两粒度；图片级恢复只回图片，不回已删标注。
_Avoid_: 回收站、垃圾箱、_delete_ 目录

**类别表（classes.txt）**:
平台拥有的托管数据集类别唯一真源，行序即类别 id；追加、改名、重排、删除均经平台显式操作。
_Avoid_: 标签列表、names

**疑似改名（Rename suspect）**:
标注端绕开平台改掉标注里的类别名后，「表外新名带实例」与「零实例旧类」配成的候选对；多解时须人工确认，处置只改类别表、不代改标注。
_Avoid_: 标签漂移、自动改名、类别归并

**软守卫（Soft guard）**:
每次调起标注端都带上本集类别表的性质：拦得住新建与编辑标注时的表外类别，拦不住存量标注里的旧类与标注端改名工具；真拦在平台侧的新建/加图阻断与疑似改名识别。
_Avoid_: 强校验、硬拦截、精确校验承诺

**切分（Split）**:
train/val 划分的持久化实体，包含成员名单、创建参数、血缘与备注；uid 是划分内容哈希，同 uid 即同 val 集、指标可比，在训练表单内创建并跨任务复用。
_Avoid_: 切分清单、清单版本、活跃清单、切回、切分实体（作为另一术语）

**沿用最近切分（Reuse latest split）**:
训练表单默认选用该数据集最新创建切分的行为；续训与 Agent 复训不适用，必须钉原切分。
_Avoid_: 活跃切分

**新建切分（New split）**:
在训练表单内创建切分：继承归属保持参照成员归属并只放置新进文件；全部重洗按参数重算全部成员。
_Avoid_: 重切分、重划、同步新增

**实效集（Effective set）**:
出队时由切分成员剔除盘上缺失与排除在册后实际入训的 train/val 名单，冻结进运行快照。
_Avoid_: 实际清单、入训名单

**排除日志（Exclusion log）**:
数据集级文件状态，记录被排除出训练的文件；排除者不进新建切分且出队时剔除，恢复即移出日志。
_Avoid_: 排除版本、从切分清单排除、漂移报告

**格式池（Format pool）**:
数据集每种格式一份、与切分无关的派生缓存，出队时懒建懒刷，可删重建。
_Avoid_: 派生结构、派生目录、derived/<uid>

**训练入口（Training entry）**:
每个 Run 出队时生成并随 Run 归档的训练配置与实效集清单，指向格式池而非复制数据集。
_Avoid_: 派生结构、固定 data.yaml 路径

**投影（Projection）**:
真源标注到任务规范几何的格式无关转换，统一承担等价展开、几何正规化与守恒账目。
_Avoid_: 转换、重转换、重转派生

**格式适配器（Format adapter）**:
把投影记录编码为训练后端或外部格式的组件，声明支持矩阵、实际类别映射、负样本策略与入口形态；对声明支持的任务无损。
_Avoid_: 转换器、exporter

**跨任务形状（Cross-task shape）**:
与数据集任务类型不同族、但可按等价规则投影的标注形状；校验仅作信息提示，不算问题。
_Avoid_: 形状不匹配（对可投影者）

**导出标注（Export）**:
面向外部用途、与格式池无关的自包含标注导出，可选择格式、范围与图片处置方式。
_Avoid_: 重建派生标注、重转换、训练同步

**切片（Tiling）**:
把托管数据集的图与标注按网格切成小图并生成新托管数据集的操作；产物称图块（image patch），文件名 `{源图stem}_r{行}c{列}`；`dataset.json` 的 `tiling.groups` 持久化源图到图块的分组关系，切分时恒按源图分组。
_Avoid_: 切图、切块、裁剪、子图、瓦片、派生数据集

**校验（Validation）**:
对图片、标注 JSON、任务形状、类别、文件命名与负样本等规则的平台检查，报告持久化；勿与训练中的 val 集混用。
_Avoid_: 检查、体检报告

**真源指纹（Source fingerprint）**:
真源目录全部文件身份与修改状态的摘要，是数据集级账本与自动对账的唯一新旧判据。
_Avoid_: 清单指纹、manifest fingerprint

**健康报告（Health report）**:
数据集文件集的统计画像，保存逐图原料与全集聚合；逐切分分布是按所选切分即时计算的视图。回答「数据长什么样」。
_Avoid_: 数据统计、体检报告

**质量审计（Quality audit）**:
按需触发的数据集内容质量检查：缓存切分无关的重复、重叠与失衡结果，按所选切分即时计算泄漏视图；只报告，不改写标注真源。
_Avoid_: 深度校验、数据清洗

**标注审查（Annotation review）**:
标注完成后的人工逐图质量判定工作流：每图处于 待审/通过/驳回/跳过 之一，内容变更自动回待审，确定性平台改写可继承判定。语义修改回到 X-AnyLabeling；平台写路径仅审查两键、自动修复几何正规化与类别表改名三条。
_Avoid_: 人工质检、review、复审（作为独立状态）

**丢弃清单（Drop list）**:
投影时未进入规范几何的标注逐条明细；出现未确认丢弃必须显式确认后才能继续，禁止静默吞标注。
_Avoid_: 丢弃报告、转换日志

**自动修复（Auto-fix）**:
对平台可确定性修复的校验问题执行几何正规化并写回真源的动作，带备份、审查判定继承与即时重校验；不触碰标注意图，格式池由出队门懒刷新。
_Avoid_: 数据清洗、自动修正、批处理修复

**数据集根目录（Datasets root）**:
托管数据集的统一存放根，默认跟随 Ultralytics 的 datasets_dir 设置；外部数据集可注册在根之外。
_Avoid_: 数据目录、工作目录

### Agent 调参域

**调参任务（Agent task）**:
source=agent 的任务：一个自动调参循环，包含多个串行运行。
_Avoid_: 自动训练

**轮（Round）**:
调参循环中的一次「训练执行 + 评估 + LLM 决策」单元，落地为一个运行。
_Avoid_: 迭代、episode

**主指标（Primary metric）**:
判定提升与终止的唯一数字，按任务类型映射；不采信 LLM 的主观评估。
_Avoid_: 目标分数、得分

**超参白名单（Allowlist）**:
Agent 可修改的超参集合及其数值边界；边界外的值被 clamp 并记录。
_Avoid_: 可调参数

**审批门（Approval gate）**:
轮与轮之间及关键工具执行前的放行检查点；按自主档位（autonomous/supervised）决定是否等人，裁决取审批四态之一；等待审批不占训练队列。
_Avoid_: 确认弹窗、人工卡点

**参数重要性（Parameter importance）**:
从历史运行统计出的「超参→主指标」关联强度；用于对比页展示与 LLM 调参上下文注入。
_Avoid_: 特征重要性、敏感性分析

**烂轮早停（Bad-round pruning）**:
调参循环的串行早停机制：新轮行至检查点时主指标显著低于同任务历史同期水位，即优雅终止该轮并标记 pruned；被剪事实作为证据进入下一轮 LLM 决策。
_Avoid_: 剪枝（易与 ASHA/HP 并发机制混淆）、提前停止

**工具面（Tool surface）**:
Agent 可调用的平台操作集合，按审批策略分三级：只读（直通）、动作（护栏内直通）、关键（恒人工确认）；进程内调参与外部 Agent 接入共用同一份。
_Avoid_: API 列表、插件、技能集

**决策提供方（Decision provider）**:
承担轮边界「下一轮怎么改」决策的可插拔组件：默认为进程内调参循环（决策 LLM 驱动），亦可配置为外部 Agent 接入。
_Avoid_: 大脑、决策引擎

**决策 LLM（Decision LLM）**:
进程内调参循环执行每轮决策所用的模型，OpenAI 兼容端点可配（默认智谱 glm-5.3-flash 多模态）。
_Avoid_: Agent 模型、大模型

**外部 Agent 接入（External agent access）**:
平台作为 MCP 服务端向外部 agent（MCP 客户端，如 Claude Code / pi）开放策展工具面的通道；外部 agent 与进程内调参循环共用工具面、审批门与决策归档。
_Avoid_: 外部脑、第三方集成

**自主档位（Autonomy level）**:
调参循环的审批粒度：autonomous（默认——动作工具护栏内直通，通知+审计+随时可停）/ supervised（每轮人工放行）。
_Avoid_: auto/manual 模式（旧称，语义已被档位取代）

**审批四态（Approval verdicts）**:
对一轮方案或关键工具调用的裁决：放行 / 改后放行（修改后放行）/ 拒绝本轮 / 终止循环。
_Avoid_: 确认/取消双态

**经验库（Experience library）**:
跨调参任务沉淀的「数据集画像 → 超参动作 → 结果」案例库；新调参任务启动时检索注入决策上下文。
_Avoid_: 知识库、记忆库

**预算熔断（Budget circuit breaker）**:
调参循环的三层开销上限：轮数、单轮运行时长、累计 token/成本；任一触顶即优雅停止并通知。
_Avoid_: 限额、止损线

**确定性回退栈（Deterministic fallback stack）**:
决策提供方失败穷尽后的降级提议序列：上轮最优微扰 → 参数重要性 top 步进 → 随机采样；全部数字可验，穷尽才 paused 等人。
_Avoid_: 兜底重试

### 监控与结果域

**产物（Artifacts）**:
运行结束后归档的训练产物集合：权重、逐 epoch 指标、日志、ultralytics 输出图。
_Avoid_: 输出文件、结果文件

**复盘报告（Report）**:
运行或调参循环结束后由 LLM 生成的 markdown 分析，存于运行目录。
_Avoid_: AI 报告、总结

**错误分析（Error analysis）**:
运行完成后逐样本级的对错归因：以 best 权重对验证集逐图推理，逐框任务按 IoU 匹配把每个框记为 TP/FP/FN；classify 没有框，逐图对账（top-1 预测类对真值类：同类 TP、异类混淆；置信度低于口径视同未检出）。产出样本错误明细（全部 val 图逐图统计，点混淆矩阵格切该格记录）、叠加图（逐框画框，classify 文字标注）与改标清单（classify 为改类清单）；classify 口径定案见 [ADR 0019](docs/adr/0019-classify-error-analysis-per-image-accounting.md)。勿与训前的校验、质量审计混用。
_Avoid_: 逐样本评估、模型测试

**进行中操作（In-flight operation）**:
点击触发、在平台线程或子进程中执行、结果非即时返回的界面操作（新建数据集、加图、重新校验、一键修复、新建切分、导出标注、体检、错误分析、部署导出、复盘报告等）。进程内进度登记表（progress.py）是唯一事实源：操作锚点的区域进度行与页头「N 项进行中」全局指示都从它读；生命周期（登记/换阶段/终态）经 `operation.updated` 事件广播，细粒度进度不进事件。同 key 重复登记幂等返回既有实例（防重复提交）。
_Avoid_: 作业（job，已被「任务」占用）、后台任务（指训练子进程）

### 回注域

**部署（Deploy）**:
把某个运行产出的权重导出 ONNX 并组装进标注端模型库目录的一次动作；部署对象由用户任选（Agent 循环默认推荐主指标最高轮），只增不改，旧版本保留。
_Avoid_: 上传、推送；「发布」为独立词条（模型发布，面向推理端），勿混用

**导出验证（Export verification）**:
部署流程内自动执行的一致性检查：pt 与 onnx 各推理同一张测试图并比对框数与位置。
_Avoid_: 冒烟（特指桌面端加载后的人工终验）

### 联动域

> 跨系统协议：ALP（Active Learning Protocol，主动学习协议）v1.0 正文=vrtoolkit 仓 [alp/spec.md](https://github.com/Gyanesh5/vrtoolkit/blob/dev/alp/spec.md)（2026-11-24 定稿；本仓 [联动契约](docs/linkage-contract.md) 只留升格指针与偏差登记，见 [ADR 0020](docs/adr/0020-linkage-spec-alp-promotion.md)），描述当前在用的旧拉包 / 回写链路；其继任者 VLP（v1.0 评审草案，未冻结，不兼容 ALP、无兼容桥）正文=vrtoolkit 仓 [vlp/spec.md](https://github.com/Albert-Robotics/vrtoolkit/blob/feature/vlp-integration/vlp/spec.md)，本仓偏差登记见 [docs/vlp-deviations.md](docs/vlp-deviations.md)（[ADR 0021](docs/adr/0021-vlp-trainer-face.md)）。对端参照实现=vision-monitor（推理端首个实现），本域行文一律用角色词。

**主动学习环（Active learning loop）**:
产线样本回流、标注复训、新模型再下发的闭环：推理端按筛选规则产出样本，经导出包由训练平台拉取入库、标注复核后训练，新模型经模型发布回接产线。人工在环，各环节确认门保留。
_Avoid_: 自动闭环、无人闭环

**推理端（Producer）**:
联动环的对端角色：产线上的推理平台，只承担推理与样本采集，不训练、不标注；本仓即对偶角色「训练平台」。代码 token=producer——连接配置（`producer.base_url`）、端点（`/system/producer`、`producer-pulls`）与 meta 键（`producer_imports`）一律此名。双向皆为只读拉取面：训练平台向其拉取导出包并回写样本状态，其向训练平台拉取模型发布。
_Avoid_: 监控端、监控侧、monitor（指称对端的一切形态）、vision-monitor（仅限域首参照说明）

**预标注初稿（Pre-annotation）**:
推理端附在样本上的推理结果标注（detect=矩形 shapes，classify=顶层 label 键），未经人工判定即随导出包出库；其人工判定在训练平台侧进行，即标注复核。
_Avoid_: 自动标注、弱标注

**标注复核（Annotation review）**:
联动环的人工判定环节，定在训练平台侧：预标注初稿入库后经既有标注审查工作流（数据集域）完成确认、修正与丢弃处置，推理端侧无复核职责、出包不带审查状态键（2026-11-19 翻案定案，翻案链见 [ADR 0016](docs/adr/0016-linkage-contract-v1.md)）。大批量冷启动标注仍由 X-AnyLabeling 桌面端承担。
_Avoid_: 轻量标注（旧称，其监控侧复核语义已废）

**导出包（Export bundle）**:
推理端产出的训练输入单元：图片、同词干 LabelMe 风格 JSON、classes.txt 与 manifest（工位、模型指纹、时间窗、样本清单）；携带预标注初稿，审查状态键不得携带——复核在训练平台侧；词干为跨系统样本身份键与回写归因 join 键。契约对账中训练平台收货视角亦称导入包，平台内动作名=拉取导入（producer-pulls）；收货即落平台侧本地暂存（数据根下 `producer_pulls/`），导入失败可从暂存幂等重导——同词干同内容跳过、异内容拒收登记（拉取恢复，契约 §5.5）。
_Avoid_: 样本包、数据包

**样本状态机（Sample state machine）**:
推理端侧维护的样本四态交付账本：采集 → exported → ingested → trained 线性推进（补发允许 exported→trained 直迁），无回退边（重置为管理动作例外）。ingested=已进入训练平台数据集，trained=已进入某次成功训练的实效集；回写由训练平台发起、尽力而为，回写断链可接受。推理端侧复核三态已退役，不再作过滤或回写维度。
_Avoid_: 复核三态（confirmed/corrected，已退役）；勿与训练队列状态集（六态）混用

**模型发布（Model release）**:
把某运行的 best 权重与配套元数据（类别表、建议置信度、模型指纹、源基线指纹、样本溯源模型清单）打包进发布目录、配限时签名 URL 供推理端拉取的动作；只增不改，发布记录留档。与部署（导出 ONNX 组装进标注端）为两个动作。
_Avoid_: 部署（勿混用）、上传、推送

**源基线指纹（Baseline fingerprint）**:
模型发布携带的权重血缘声明（契约 §5.4 v1.1）：该 Run 起训权重的内容指纹（运行快照 weight 段冻结口径，sha256 前 8 位）；官方预训练权重起训或无快照 Run 为 null——null=无血缘声明（推理端作开新族候选处置），仅字段缺失（旧版平台发布）才构成拒绝理由。见 ADR 0018。
_Avoid_: 基线哈希、父模型指纹

**样本溯源模型清单（Sample-origin models）**:
模型发布携带的数据血缘声明（契约 §5.4 v1.1）：该 Run 实效集命中的各导出批次 manifest.models 并集（去重保序，同导出包 §4.4 models 形态）；取数与 trained 归因同构（实效集口径），无联动导入为空数组。见 ADR 0018。
_Avoid_: 数据来源指纹（易与导出包 manifest.models 本身混淆）

**模型指纹（Model fingerprint）**:
权重文件 sha256 前 8 位：同一文件即同一模型的确定性标识，只算字节内容、与文件名/路径/mtime 无关；样本溯源（导出包 manifest）与发布对账共用。
_Avoid_: 版本号、模型版本

**工位（Site）**:
产线上一台运行推理端的 Jetson 及其相机组的标识；导出包 manifest 携带（site），供按工位分组回归评估。
_Avoid_: 设备（指相机）、站点

> VLP（Vision Lifecycle Protocol，视觉生命周期协议）词条：协议唯一权威=vrtoolkit 仓 [vlp/spec.md](https://github.com/Albert-Robotics/vrtoolkit/blob/feature/vlp-integration/vlp/spec.md)（**v1.0 评审草案，未冻结**；本仓锁定 f104c1fa，见 [ADR 0021](docs/adr/0021-vlp-trainer-face.md)）。下列词条只收本仓实现用到的领域词，字段名与语义以契约为准；ALP 词条（导出包 / 样本状态机 / 预标注初稿等）描述的旧链路在对端 VLP 面就绪前保留，两套面互不继承。

**实例标识（Instance identity）**:
独立于网络地址与显示名的稳定标识，推理端与训练端各有一个（字段 `instance_id`）；改地址、改名、迁移后保持不变，整机克隆投用前必须显式配置新值。训练端的值在 `config.toml [vlp] instance_id`，未配置时 `/v1` 面全部 503、不伪造身份。
_Avoid_: 站点名、显示名、IP（身份与地址分离）

**来源（Source）**:
训练端视角下的一台推理端实例，以实例标识定位、与地址解耦；一个训练端可读多个来源，同一推理端任务可被多个训练端读取。映射只保存在训练端。
_Avoid_: 推理端连接（旧 ALP 单端配置 `producer.base_url` 的概念，仅一个地址、无身份）

**观测（Observation）**:
推理端一次采集得到的一组输入及其上下文（采集时间、当时的模型与类别语义、资源清单、逐拍留痕、整轮判定），是记录路径的基本单元，取代 ALP 的「样本」；标识在来源内稳定且不复用，身份由（来源实例, observation_id）承担。
_Avoid_: 样本、图片、记录（泛称）

**资源（Resource）**:
推理端留存的一个媒体对象：原图 / 原生裁剪图 / 缩略图，有形态、尺寸、格式与四态可用状态（可用 / 待就绪 / 写入失败 / 已过期）。缩略图是派生资源，不代替原图；只有长度与校验值都核对通过的原图或原生 ROI 才算「已持有」。
_Avoid_: 预览（特指缩略图）、附件

**游标（Cursor）**:
同步能力中增量读取的位置，由推理端签发、训练端原样回传，绑定来源实例、签发对象、授权范围与查询条件；编码为讨论稿，消费方当不透明串。失效时推理端以 `cursor_invalid` + 可恢复边界显式报告，训练端重建基线并向使用者提示缺口。
_Avoid_: 水位线（只按采集时间推进的做法正是 VLP 禁止的）、检查点（训练端本地保存的游标位置可称检查点）

**发布（VLP Release）**:
训练端把某模型版本的权重与运行描述（`manifest.yaml` + 权重）对外提供的行为，有稳定 `release_id`、五态（草稿 / 已发布 / 已弃用 / 已撤回 / 已归档）与修订号；权重与清单不可原位替换，仅 published / deprecated 提供下载，撤回 / 归档后仍可查账目与撤回事实。由工程师从一次导出部署创建草稿并显式声明模型族 / 模型 / 版本后人工发布。
_Avoid_: 模型发布（ALP 票 123 的签名 URL 拉包，旧链路）、部署（导出 ONNX 组装进标注端）、上传

**模型包（Model package）与清单（Manifest）**:
分发的下载单元：`manifest.yaml` + 至少一个权重文件；清单是运行信息的单一来源（模型身份与版本、任务、架构、输入输出、预后处理、运行要求、各权重路径 / 格式 / 精度 / 摘要），类别映射按实际模型 id 序内联，无类别输出不占位，不得要求包内另有类别 / 校验 / 评估文件，不得含脚本或依赖安装。
_Avoid_: bundle.zip（ALP 拉包）、labels.json、checksums.json

**目标准入（Target admission）**:
发布对工位的适用范围：明示通用（`explicit_generic`）或按工位清单（`allow_list`），另有明确禁止清单；明确禁止优先于允许。清单可见不等于可上线，推理端首次切入前重新读取当前发布策略复核。
_Avoid_: 授权范围（记录路径的概念：一次授权允许读取的任务集合）
