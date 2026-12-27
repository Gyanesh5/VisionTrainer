# Proposal

## Why

数据来源越来越多，人工复核能力有限。需要记录为何选中某张图片，并能够比较策略在相同预算下的收益。

## What Changes

- 以学习轮次组织目标、基线、批次和实验。
- 组合七类策略，支持内置与自定义模板、硬约束、去重补选和执行快照。
- 允许人工选样、无模型冷启动及脱离轮次训练。

- 将现场反馈作为可追溯的选样线索，保留执行时依据和后续更正。

## Capabilities

### New Capabilities

- `active-learning`：学习轮次、选样批次与效果反馈。

### Modified Capabilities

无。当前仓库尚无对应的 OpenSpec 主规格。

## Impact

引入主动学习工作区，复用资产、审查和计算服务。工位不分配标注预算。

参见[总体设计](../redesign-vision-training-platform/design.md)中的领域依赖及兼容边界。
