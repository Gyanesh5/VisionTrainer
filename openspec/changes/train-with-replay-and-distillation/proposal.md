# Proposal

## Why

既有蒸馏参数不能证明训练时实际使用教师信号。首期需要既能回放历史数据，也能通过蒸馏保留既有能力或压缩模型。

## What Changes

- 独立配置初始化、数据组合、参数更新、蒸馏和监督方式。
- 首期支持输出、特征蒸馏和 LwF，明确可运行的教师学生组合。
- 保留运行快照、重试和实验对比依据。

- 分别记录学生初始化来源与教师版本，供模型库及 VLP 发布详情追溯。

## Capabilities

### New Capabilities

- `continual-training`：增量数据构建、教师约束与运行证据。

### Modified Capabilities

无。当前仓库尚无对应的 OpenSpec 主规格。

## Impact

涉及训练参数、后端适配、任务提交、运行归档及 Agent 复训。未验证的组合不得显示为可用。

参见[总体设计](../redesign-vision-training-platform/design.md)中的领域依赖及兼容边界。
