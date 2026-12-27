# Proposal

## Why

现有切分只冻结训练与验证名单，成员内容、标注版本和分组策略仍会影响复现。通用平台需要跨行业的同源隔离。

## What Changes

- 增加工作副本、不可变版本和训练、验证、测试三方切分。
- 支持通用元数据分组与行业预设，固定划分和同源约束可预览。
- **BREAKING** 新版训练默认只接受人工确认标注，冻结输入变化后不得静默训练。

## Capabilities

### New Capabilities

- `dataset-versions`：可追溯数据版本、切分及投影。

### Modified Capabilities

无。当前仓库尚无对应的 OpenSpec 主规格。

## Impact

扩展 split、projection、格式池、版本创建和运行表单，不重写历史 Run。

参见[总体设计](../redesign-vision-training-platform/design.md)中的领域依赖及兼容边界。
