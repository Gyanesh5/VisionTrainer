# Proposal

## Why

人工标注、现场预测和伪标签的可信程度不同。将审查状态仅写在当前标注文件中，难以跨任务隔离和复现历史版本。

## What Changes

- 建立按视觉任务隔离的样本、人工标注修订和伪标签。
- 支持确认、修正、补标、跳过及排除，保留桌面工具协作。
- 区分已确认负样本、未标注和无效数据。

## Capabilities

### New Capabilities

- `sample-annotations`：样本归属、分级标注与审查历史。

### Modified Capabilities

无。当前仓库尚无对应的 OpenSpec 主规格。

## Impact

涉及 review、X-AnyLabeling 交换及前端复核。保留现有标注编辑工具。

参见[总体设计](../redesign-vision-training-platform/design.md)中的领域依赖及兼容边界。
