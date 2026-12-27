# Proposal

## Why

训练入口直接使用 Ultralytics，选样、预标注和评估需要共享预测与特征，同时允许后续替换计算框架。

## What Changes

- 引入按能力适配的后端和隔离执行环境，首期以 YOLO 为训练实现。
- 统一批量预测、通用及业务模型特征提取，按内容和计算条件复用。
- 延续单机队列、取消、恢复和日志能力。

## Capabilities

### New Capabilities

- `compute-backends`：多后端计算、预测和特征管理。

### Modified Capabilities

无。当前仓库尚无对应的 OpenSpec 主规格。

## Impact

涉及训练子进程、计算调度、自检和结果缓存。首期不要求引入集群或独立向量数据库。

参见[总体设计](../redesign-vision-training-platform/design.md)中的领域依赖及兼容边界。
