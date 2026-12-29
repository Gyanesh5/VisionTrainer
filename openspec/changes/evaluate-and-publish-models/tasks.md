# Tasks

## 1. 评估证据

- [ ] 1.1 实现五类独立评估集、版本与同源检查，更新评估说明。测试跨曝光泄漏阻断、伪标签拒绝及随机抽样范围。
- [ ] 1.2 扩展评估与错误分析界面，核对指标口径、实际覆盖和成本。以同切分异标签、缺图及总体上涨但工位退化验证可比性和目标放行条件。

## 2. VLP 分发

- [x] 2.1 锁定协议版本，隔离发布只读接口和本机配置、训练控制接口。用权限及发现用例验证无密钥泄露、无远程训练或部署副作用。
  <!-- 验收：契约锁定 vrtoolkit feature/vlp-integration @ f104c1fa（tests/vlp_contract/PIN.json 逐文件 sha256 + visiontrainer.vlp.CONTRACT_PIN 同值，test_vlp_contract_pin 69 项含与上游 EXAMPLE_CASES 同表 64 例）；/v1 为独立子应用只有四个 GET（api/vlp.py），管理 / 配置 / 训练控制路由不可达且响应不泄露路径与密钥（test_vlp_distribution::test_service_face_exposes_nothing_but_four_gets）；匿名 401、策略缺省 403（fail-closed，ADR 0021）；跨仓 HTTP 实测 test_vlp_cross_repo_http（uvicorn 真实起面，f104c1fa 的 kit.distribution 接受训练端发出的形状） -->
- [ ] 2.2 生成模型清单及权重并核对真实类别顺序，记录多权重选择和摘要规则。用最小 ONNX 包、错误摘要、缺重及自定义脚本样例验证通过或拒绝。
  <!-- 进行中：清单由导出子进程实测 ONNX 图生成（export_entry.manifest_hints → 平台零 onnx 转抄 manifest.yaml），类别映射=运行快照 format.class_map 模型 id 序；最小包通过、缺权重 / 含脚本 / 缺实测段拒绝（test_vlp_distribution::test_package_preflight_rejects_incomplete_or_tampered_exports、test_class_map_and_lineage_pure_rules）；多权重（fp16 / int8）与推理端按本机能力选择未做，每发布单权重 -->
- [ ] 2.3 实现人工发布、稳定历史下载与详情追溯，更新旧发布迁移文档。复跑 test_v16_release.py 中保留的历史行为，替换旧包断言，验证失败不覆盖历史且桌面回注独立。
  <!-- 进行中：草稿→发布→弃用 / 撤回→归档全链路、稳定 release_id 下载、修订账本与详情追溯已入库（vlp_releases / vlp_release_events，迁移 b0008_vlp_releases；test_vlp_distribution::test_full_lifecycle_contract_shaped 每个响应按 release.schema.json 校验）；旧包断言未替换、test_v16_release.py 原样通过——旧 ALP 链路按迁移计划待对端 VLP 面就绪后退役（docs/vlp-deviations.md 偏差 1） -->

- [ ] 2.4 实现血缘与按工位放行，使用跨族教师、显式通用、单站禁止和未知范围样例核对 VLP 发布详情与实际 Run。
  <!-- 进行中：血缘三值由运行快照 weight 段推出（本地文件 → sha256-<hex>、官方名 → 名、无快照 → unknown），目标准入 explicit_generic / allow_list / forbidden_site_ids 校验与准入预览（明确禁止优先）已入库；teacher_model_version_ids 恒空——本平台尚无蒸馏，跨族教师样例待 train-with-replay-and-distillation -->
- [ ] 2.5 隔离旧清理路径，补状态与修订记录、历史下载检查和归档治理。测试草稿不可见、弃用提示、撤回后旧入口失效、共享文件不被误删。
  <!-- 进行中：clear_release_dir 拒绝 release_dir/vlp（400）、release_library 不列；草稿 404、弃用 replaced_by_release_id、撤回后旧入口 410、归档仍可查账目与撤回事实已入库；每发布独立包副本，无共享权重——「共享文件不被误删」的归档清理治理待共享存储落地 -->

## 3. 跨系统验收

- [ ] 3.1 在隔离环境执行本地导入、标注、冻结、训练、评估与发布，运行后端 pytest 和前端 npm test、npm run build，保存各环节身份及结果。
- [ ] 3.2 与同版 VisionMonitor 验证旧发布定位、最小包离线解释及不兼容拒绝。引用工位侧 Jetson 构建、人工切换和回滚证据，缺失时明确保留待验收。
  <!-- 待对端：VisionMonitor 的 VLP 面（其 redesign-inference-data-platform 3.1–3.6 / 4.1–4.6）尚未开工；训练端半边已以 vrtoolkit f104c1fa 的 kit 作推理端参照做过跨仓 HTTP 实测（test_vlp_cross_repo_http）；双方交叉验证条件见 docs/vlp-deviations.md -->
