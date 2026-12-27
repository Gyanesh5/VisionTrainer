# Proposal

## Why

仅按切分标识或总体指标无法判断某工位是否退化。旧发布包依赖 best.pt 和训练端格式，限制了离线部署。

## What Changes

- 独立管理评估集及可比性，汇总历史、工位和专项回归。
- **BREAKING** 提供 VLP 发现、发布详情和最小声明式包，保留完整来源及评估信息。
- 发布由工程师确认，工位独立决定上线。

- 分离模型版本、学生基线、教师与交付产物。绑定目标适用范围、状态修订和撤回证据，限制物理清理。

## Capabilities

### New Capabilities

- `model-delivery`：评估集、版本对比与发布交付。

### Modified Capabilities

无。当前仓库尚无对应的 OpenSpec 主规格。

## Impact

涉及错误分析、模型库、导出和发布 API。保留桌面回注的独立用途。

参见[总体设计](../redesign-vision-training-platform/design.md)中的领域依赖及兼容边界。
