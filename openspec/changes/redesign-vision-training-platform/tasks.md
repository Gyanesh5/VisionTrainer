# Tasks

## 1. 项目与任务

- [x] 1.1 更新术语表和领域模型，区分视觉任务、训练请求与运行。用同一项目下两类任务验证类别表和输入约束相互隔离。
  <!-- 验收：GLOSSARY 项目域三词条入库；Project/VisionTask/Definition 模型 + b0008 入库（design.md:38/44 逐条核对：SQLite 关系表、无文件列、不动旧表、定义只追加、不指向 tasks/runs）；tests/test_projects.py::test_isolated_revisions 同项目检测/分类两类任务类别表与输入约束互不干扰；b0007→b0008→b0007 隔离副本对账 13 张存量表逐表哈希零变动（evidence/b0008-updown.log） -->
- [x] 1.2 增加项目与任务管理 API、导航和表单，更新 docs/api.md。用不连接工位的前后端用例验证创建、切换与历史查看。
  <!-- 验收：api/projects.py 7 端点入库（错误信封直挂顶层、not_found/state_conflict、乐观并发 409），docs/api.md「项目与视觉任务」节；前端 /projects 页 + 导航 + projectsApi 适配层，ProjectsPage.test 9 项（含 3 项延迟响应竞态）+ AppShell 导航用例，前端 278 passed、npm run build 通过；隔离实例实机 axtree 两项目历史互不残留（evidence/projects-page-*.axtree.txt） -->

## 2. 资产与来源

- [ ] 2.1 实现本地导入、内容校验、来源登记及失败恢复，记录受管目录规则。用同名异图、异站同图和写入中断测试核对内容与引用数。
  <!-- 进行中：布局无关规则已入库 datasets/content.py（内容身份 sha256 与来源分离、(batch,path) 幂等登记、中断重试不重复登记、同名异图/异站同图 10 项测试绿）；本地导入落盘、受管目录规则、失败恢复待存储布局裁决 -->
- [ ] 2.2 实现原图、裁剪和变换版本的追溯与引用保护。验证两个项目复用同一底图，解除其中一个引用后另一个仍可读取及还原位置。
  <!-- 进行中：引用保护规则已入库 ContentLedger（按持有者计数、解除一个不影响其他、归零才可删且不动源文件）；裁剪/变换派生追溯与还原位置待资产表与受管目录裁决 -->
## 3. 存量验证

- [ ] 3.1 实现只读迁移预览和显式确认，更新 ADR 0009 的后续决策与恢复说明。用旧托管目录副本验证重复导入、类别冲突、外部只读引用和缺失标注处理。
  <!-- 进行中：只读盘点已入库 datasets/inventory.py（托管集/外部引用/Run 引用三态：None 合法历史不报 / 切分缺失 split_not_found / 数据集缺失 dataset_not_found，六类冲突，派生缓存区不进盘点，目录指纹零变动证明，7 项测试绿）；显式确认与 ADR 0009 后续决策未动——ADR 变更需授权 -->
- [ ] 3.2 在临时数据库和文件副本上执行升级及回退，逐项比对资产字节、标注、切分和 Run 引用，记录未关联项。运行后端 pytest、前端 npm test 与 npm run build 并保留基线。
  <!-- 进行中：b0008 隔离副本升级/回退已验证并入库（方法 evidence/b0008_verify.py，证据 b0008-updown.log）；全量基线：后端 711 passed / 2 skipped，前端 278 passed，npm run build 通过。资产字节比对待 3.1 显式确认落地后一并执行 -->
